#include <cuda_fp8.h>
#include <cublasLt.h>
#include <map>
#include <memory>
using FP8=__nv_fp8_e4m3;
__global__ void peak_abs(const BF *x,int n,float *peak) {
    float a=0;
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        a=fmaxf(a,fabsf(float(x[i])));
    a=maximum(a);
    if(!threadIdx.x)atomicMax(reinterpret_cast<unsigned*>(peak),__float_as_uint(a));
}
__global__ void scale_factor(float *peak) {
    *peak=fmaxf(*peak/448.f,1.e-20f);
}
__global__ void normalized_scale(float *scale) {
    *scale=0.25f;
}
template<bool transpose>
__global__ void pack_fp8(const BF *x,FP8 *dest,int rows,int width,int padded,const float *scale) {
    __shared__ unsigned char tile[32][33];
    int i=blockIdx.y*32+threadIdx.y,j=blockIdx.x*32+threadIdx.x;
    float inv=1.f/(*scale);
    #pragma unroll
    for(int r=0;r<32;r+=8) {
        float v=i+r<rows?float(x[(i+r)*width+j])*inv:0.f;
        FP8 a(v);
        if(transpose)tile[threadIdx.y+r][threadIdx.x]=a.__x;
        else dest[(i+r)*width+j]=a;
    }
    if(transpose){
        __syncthreads();
        #pragma unroll
        for(int r=0;r<32;r+=8)
            dest[(blockIdx.x*32+threadIdx.y+r)*padded+blockIdx.y*32+threadIdx.x].__x=tile[threadIdx.x][threadIdx.y+r];
    }
}
struct Fp8Gemm {
    cublasLtHandle_t handle;
    Buffer<FP8> a,b;
    Buffer<float> scales;
    Buffer<unsigned char> work;
    static constexpr size_t bytes=32<<20;
    struct Plan {
        cublasLtMatmulDesc_t op=nullptr;
        cublasLtMatrixLayout_t x=nullptr,y=nullptr,z=nullptr;
        cublasLtMatmulHeuristicResult_t choice{};
        ~Plan(){
            if(op)cublasLtMatmulDescDestroy(op);
            for(auto layout:{x,y,z})if(layout)cublasLtMatrixLayoutDestroy(layout);
        }
    };
    map<pair<int,int>,Plan> cache;
    explicit Fp8Gemm(int batch):a(max(H,batch)*H),b(batch*H),scales(2),work(bytes) {
        BLAS(cublasLtCreate(&handle));
    }
    ~Fp8Gemm(){cache.clear();cublasLtDestroy(handle);}
    void pack(const BF *src,FP8 *dst,int rows,int padded,float *scale,bool transpose,bool normalized){
        if(normalized)normalized_scale<<<1,1>>>(scale);
        else {
        GPU(cudaMemsetAsync(scale,0,sizeof(float)));
        peak_abs<<<1024,BS>>>(src,rows*H,scale);
        scale_factor<<<1,1>>>(scale);
        }
        dim3 grid(H/32,padded/32),block(32,8);
        if(transpose)pack_fp8<true><<<grid,block>>>(src,dst,rows,H,padded,scale);
        else pack_fp8<false><<<grid,block>>>(src,dst,rows,H,padded,scale);
    }
    void multiply(const BF *lhs,const BF *rhs,void *out,int n,int kind) {
        int padded=(n+127)/128*128;
        int k=kind==2?padded:H,cols=kind==2?H:padded;
        pack(lhs,a,kind==2?n:H,k,scales,kind!=0,kind==2);
        pack(rhs,b,n,padded,scales.p+1,kind==2,kind==0);
        auto &plan=cache[{padded,kind==2}];
        if(!plan.op){
            BLAS(cublasLtMatmulDescCreate(&plan.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
            cublasOperation_t trans=CUBLAS_OP_T;
            BLAS(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
            float *sx=scales,*sy=scales.p+1;
            BLAS(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sx,sizeof(sx)));
            BLAS(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sy,sizeof(sy)));
            BLAS(cublasLtMatrixLayoutCreate(&plan.x,CUDA_R_8F_E4M3,k,H,k));
            BLAS(cublasLtMatrixLayoutCreate(&plan.y,CUDA_R_8F_E4M3,k,cols,k));
            BLAS(cublasLtMatrixLayoutCreate(&plan.z,kind==2?CUDA_R_32F:CUDA_R_16BF,H,cols,H));
            cublasLtMatmulPreference_t pref;
            BLAS(cublasLtMatmulPreferenceCreate(&pref));
            BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
            int count=0;
            auto result=cublasLtMatmulAlgoGetHeuristic(handle,plan.op,plan.x,plan.y,plan.z,plan.z,pref,1,&plan.choice,&count);
            cublasLtMatmulPreferenceDestroy(pref);
            BLAS(result);
            if(!count)throw runtime_error("FP8 matmul unavailable");
        }
        float alpha=1,beta=0;
        BLAS(cublasLtMatmul(handle,plan.op,&alpha,a.p,plan.x,b.p,plan.y,&beta,out,plan.z,out,plan.z,&plan.choice.algo,work.p,bytes,nullptr));
    }
};
