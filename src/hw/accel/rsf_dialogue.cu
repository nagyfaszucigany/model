#include <cuda_fp8.h>
#include <cublasLt.h>
#include <memory>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <random>
#include <cstring>

using BF = __nv_bfloat16;
using namespace std;
constexpr int H=4096, D=2*H, V=16384, L=22, E=D*V, P=H*H, M=P+H;
constexpr int N=2*E+2*L*M, BS=256;
constexpr float S=0.25f, T=0.20f;
struct Record { uint16_t ids[4],target,position,assistant,reserved; };
static_assert(sizeof(Record)==16);
#define GPU(call) do { auto status=(call); if(status!=cudaSuccess) throw runtime_error(string(#call)+" "+cudaGetErrorString(status)); } while(0)
#define BLAS(call) do { auto status=(call); if(status!=CUBLAS_STATUS_SUCCESS) throw runtime_error(string(#call)+" "+to_string(status)); } while(0)
template<class A> struct Buffer {
    A *p;
    explicit Buffer(size_t n):p(nullptr) { if(n)GPU(cudaMalloc(&p,n*sizeof(A))); }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
    operator A*() const { return p; }
};
__device__ float add(float x) {
    __shared__ float v[32];
    int l=threadIdx.x%32,w=threadIdx.x/32;
    #pragma unroll
    for(int s=16;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    __syncthreads();
    if(l==0)v[w]=x;
    __syncthreads();
    x=l<blockDim.x/32?v[l]:0;
    #pragma unroll
    for(int s=16;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    return x;
}
__device__ float maximum(float x) {
    __shared__ float v[32];
    int l=threadIdx.x%32,w=threadIdx.x/32;
    for(int s=16;s;s/=2)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,s));
    if(l==0)v[w]=x;
    __syncthreads();
    x=l<blockDim.x/32?v[l]:-INFINITY;
    for(int s=16;s;s/=2)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,s));
    return x;
}
__device__ unsigned hash32(unsigned x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU; return x^(x>>16);
}
__global__ void init(float *w,BF *half_w,float *m,float *f,unsigned seed) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=N)return;
    float a=i<E?0.35f:i<2*E?0.5f/sqrtf(D):((i-2*E)%M<P?0.70f/sqrtf(H):0.f);
    float v=(float(hash32(i^seed))*2.3283064365386963e-10f-0.5f)*3.464101615f*a;
    w[i]=v; half_w[i]=BF(v); m[i]=0; f[i]=0;
}
__global__ void castw(const float *w,BF *b,int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count)b[i]=BF(w[i]);
}
template<bool reverse>
__global__ void embed(const Record *r,const BF *table,float *x,float *dw) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/D,j=i%D,k=j/(D/4);
    int id=r[row].ids[0]*D+j, addr=r[row].ids[k]*D+j;
    if(reverse) {
        atomicAdd(dw+id,x[i]);
        if(k)atomicAdd(dw+addr,0.35f*x[i]);
    } else x[i]=float(table[id])+(k?0.35f*float(table[addr]):0.f);
}
__device__ int lag(int j,int layer) {
    int group=j/(H/8);
    if(group<3)return 0;
    if(group<5)return 1;
    if(group==5)return 2;
    if(group==6)return 4;
    return 1<<(3+(layer/2)%4);
}
template<int width,bool reverse>
__global__ void norm(const Record *r,float *x,BF *z,float *inv,const BF *dz,float *dx,int rows,int layer,BF *low=nullptr) {
    int t=blockIdx.x;
    constexpr int size=width/BS;
    float values[size],sum=0.f;
    #pragma unroll
    for(int i=0;i<size;++i) {
        int j=threadIdx.x+BS*i, a=t*width+j;
        if(reverse) {
            values[i]=float(z[a]);
            sum+=values[i]*float(dz[a]);
        } else {
            int l=width==H?lag(j,layer):0;
            float v=l<=t && l<=r[t].position?x[(t-l)*width+j]:0;
            values[i]=v; sum+=v*v;
        }
    }
    sum=add(sum)/width;
    float s=reverse?inv[t]:rsqrtf(sum+1.e-6f);
    if(!reverse && threadIdx.x==0)inv[t]=s;
    #pragma unroll
    for(int i=0;i<size;++i) {
        int j=threadIdx.x+BS*i, a=t*width+j;
        if(!reverse) {
            float v=s*values[i];
            z[a]=BF(v);
            if(low)low[a]=BF(v-float(z[a]));
        }
        else if(width==D) dx[a]=(float(dz[a])-sum*values[i])*s;
        else {
            int l=lag(j,layer);
            if(l<=t && l<=r[t].position)dx[(t-l)*H+j]+=(float(dz[a])-sum*values[i])*s;
        }
    }
}
template<class A>
__global__ void dilate(const float *x,const A *s,const BF *bias,float *u,float *gate){
    int i=blockIdx.x*blockDim.x+threadIdx.x,row=i/H,j=i%H;
    float g=tanhf(float(s[i])+float(bias[j]));
    gate[i]=g;
    u[i]=x[row*D+j]*expf(S*g);
}
__global__ void dilate_back(const float *u,const float *gate,const float *du,float *dx,BF *ds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/H,j=i%H;
    float g=gate[i];
    ds[i]=BF(du[i]*u[i]*S*(1-g*g));
    dx[row*D+j]=du[i]*expf(S*g);
}
__global__ void split(const float *x,float *b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    b[i]=x[(i/H)*D+H+i%H];
}
__global__ void join(float *x,const float *b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[(i/H)*D+H+i%H]=b[i];
}
template<bool reverse,class A>
__global__ void oftb(const float *b,float *u,const A *translation,const BF *bias,float *x,float *db,BF *dt) {
    __shared__ float data[D];
    constexpr float c=0.7071067811865475f;
    const int t=blockIdx.x, tid=threadIdx.x, base=t*D;
    if(reverse) {
        #pragma unroll
        for(int j=tid;j<D;j+=BS)data[j]=x[base+j];
    } else {
        #pragma unroll
        for(int j=tid;j<H;j+=BS){
            int i=t*H+j;
            float a=u[i], v=b[i]+(translation?T*(float(translation[i])+float(bias[j])):0.f);
            data[j]=(a-v)*c;
            data[j+H]=(a+v)*c;
        }
    }
    __syncthreads();
    float v[32];
    #pragma unroll
    for(int i=0;i<32;++i) {
        float a=data[tid+i*BS];
        #pragma unroll
        for(int k=1;k<32;k*=2) {
            float other=__shfl_xor_sync(0xffffffff,a,k);
            a=(other+((tid&k)?-a:a))*c;
        }
        v[i]=a;
    }
    #pragma unroll
    for(int k=1;k<32;k*=2){
        #pragma unroll
        for(int i=0;i<32;++i)if(!(i&k)){
            float a=v[i],b1=v[i+k];
            v[i]=(a+b1)*c; v[i+k]=(a-b1)*c;
        }
    }
    #pragma unroll
    for(int i=0;i<32;++i)data[tid+i*BS]=v[i];
    __syncthreads();
    #pragma unroll
    for(int k=32;k<256;k*=2){
        #pragma unroll
        for(int i=0;i<16;++i){
            int p=i*BS+tid, j=2*(p&~(k-1))+(p&(k-1));
            float a=data[j],b1=data[j+k];
            data[j]=(a+b1)*c;data[j+k]=(a-b1)*c;
        }
        __syncthreads();
    }
    if(reverse){
        #pragma unroll
        for(int j=tid;j<H;j+=BS) {
            int i=t*H+j;
            float a=data[j],v1=data[j+H];
            u[i]=(a+v1)*c;
            db[i]=(v1-a)*c;
            if(dt)dt[i]=BF(db[i]*T);
        }
    } else {
        #pragma unroll
        for(int j=tid;j<D;j+=BS)x[base+j]=data[j];
    }
}
__global__ void bias_grad(const BF *grad,float *dw,int n){
    int j=blockIdx.x*BS+threadIdx.x;
    float sum=0;
    for(int i=blockIdx.y;i<n;i+=32)sum+=float(grad[i*H+j]);
    atomicAdd(dw+j,sum);
}
struct Stats { float loss,answer_loss,correct,top5,answers,content; };
__global__ void objective(const Record *r,BF *logits,Stats *stats,int rows,int *pred,bool testing,float *losses) {
    int t=blockIdx.x, j=threadIdx.x, y=r[t].target;
    BF *p=logits+t*V;
    float maxv=-INFINITY;
    for(int i=j;i<V;i+=blockDim.x)if(i>=3)maxv=fmaxf(maxv,float(p[i]));
    float mx=maximum(maxv);
    float target=float(p[y]);
    float den=0;
    int higher=0;
    for(int i=j;i<V;i+=blockDim.x) if(i>=3){
        float v=float(p[i]);
        den+=expf(v-mx);
        higher+=(v>target || (v==target && i<y));
    }
    den=add(den);
    float rank=add(float(higher));
    float l=logf(den)+mx-target;
    if(j==0){
        if(losses)losses[t]=l;
        atomicAdd(&stats->loss,l);
        if(r[t].assistant){
            atomicAdd(&stats->answer_loss,l);
            atomicAdd(&stats->answers,1.f);
            if(rank==0)atomicAdd(&stats->correct,1.f);
            if(rank<5)atomicAdd(&stats->top5,1.f);
        }
    }
    if(testing){
        for(int i=j;i<V;i+=blockDim.x) if(i>=3 && float(p[i])==mx)atomicMin(pred+t,i);
    } else {
        float weight=(r[t].assistant?1.f:0.35f)/rows;
        for(int i=j;i<V;i+=blockDim.x)
            p[i]=BF(i<3?0.f:(expf(float(p[i])-mx)/den-float(i==y))*weight);
    }
}
__global__ void grad_norm(const float *g,float *total) {
    float norm=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<N;i+=blockDim.x*gridDim.x)norm+=g[i]*g[i];
    norm=add(norm);
    if(!threadIdx.x)atomicAdd(total,norm);
}
__global__ void optimize(float *w,BF *b,const float *g,float *m,float *f,float *cross,float rate,float mc,float fc,float clip){
    int i=2*(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=N)return;
    float x=g[i]*clip,y=g[i+1]*clip;
    float u=.9f*m[i]+.1f*x,v=.9f*m[i+1]+.1f*y;
    float a=.98f*f[i]+.02f*x*x,d=.98f*f[i+1]+.02f*y*y;
    float c=.98f*cross[i/2]+.02f*x*y;
    m[i]=u;m[i+1]=v;f[i]=a;f[i+1]=d;cross[i/2]=c;
    float trace=a+d;
    float damping=1.e-16f+0.05f*trace;
    float det=fmaxf(0.f,fmaf(a,d,-c*c))+damping*(trace+damping);
    float lr=(i<E?10.f:1.f)*rate;
    float factor=lr*mc*sqrtf((0.5f*trace+damping)/fc)/det;
    float da=factor*((d+damping)*u-c*v),db=factor*((a+damping)*v-c*u);
    float bound=4.f*lr;
    float ratio=bound/fmaxf(bound,fmaxf(fabsf(da),fabsf(db)));
    float decay=1.f-rate*.05f;
    float wa=w[i]*decay-ratio*da;
    float wb=w[i+1]*decay-ratio*db;
    w[i]=wa;w[i+1]=wb;b[i]=BF(wa);b[i+1]=BF(wb);
}
__global__ void undo_translation(float *b,const float *t,const BF *bias){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    b[i]-=T*(float(t[i])+float(bias[i%H]));
}
__global__ void undo_scale(float *x,const float *a,const float *b,const float *s,const BF *bias,float *gate){
    int i=blockDim.x*blockIdx.x+threadIdx.x,j=i/H*D+i%H;
    float g=tanhf(float(s[i])+float(bias[i%H]));
    gate[i]=g;x[j]=a[i]*expf(-S*g);x[j+H]=b[i];
}
__global__ void target_state(const Record *r,const BF *head,float *x){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    x[i]=float(head[r[i/D].target*D+i%D])*sqrtf(float(D));
}
__global__ void collision(float *grad,const float *left,const float *right,float *value,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float diff=left[i]-right[i];
    grad[i]=0.02f*diff/(n*D);
    float sum=add(diff*diff);
    if(!threadIdx.x)atomicAdd(value,sum/(n*D));
}
__global__ void combine(float *dx,float *other){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    dx[i]+=other[i];other[i]=-other[i];
}
__global__ void inverse_scale_adj(const float *x,const float *gate,const float *dx,float *du,float *db,BF *ds){
    int i=blockDim.x*blockIdx.x+threadIdx.x,j=i/H*D+i%H;
    float g=gate[i];
    du[i]=dx[j]*expf(-S*g);
    db[i]=dx[j+H];
    ds[i]=BF(-dx[j]*x[j]*S*(1-g*g));
}
__global__ void inverse_shift_adj(const float *db,BF *dt){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    dt[i]=BF(-T*db[i]);
}
__global__ void reconstruction_error(const float *a,const float *b,float *total,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float diff=a[i]-b[i];
    float sum=add(diff*diff);
    if(!threadIdx.x)atomicAdd(total,sum/(n*D));
}
using FP8=__nv_fp8_e4m3;
__global__ void peak(const BF *p,int count,float *out){
    float a=0;
    for(int i=blockIdx.x*BS+threadIdx.x;i<count;i+=gridDim.x*BS)a=fmaxf(a,fabsf(float(p[i])));
    a=maximum(a);
    if(!threadIdx.x)atomicMax(reinterpret_cast<unsigned*>(out),__float_as_uint(a));
}
__global__ void scales_from_peak(float *scale){
    int i=threadIdx.x;
    scale[i]=fmaxf(scale[i]/448.f,1.e-30f);
}
__global__ void pack_transpose(const BF *p,int rows,int cols,int padded,const float *scale,FP8 *transposed,FP8 *direct){
    __shared__ unsigned char tile[32][33];
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*32+threadIdx.y;
    float inv=1.f/(*scale);
    for(int j=0;j<32;j+=8){
        int i=(y+j)*cols+x;
        FP8 a((y+j<rows?float(p[i]):0.f)*inv);
        tile[threadIdx.y+j][threadIdx.x]=a.__x;
        if(direct)direct[i]=a;
    }
    __syncthreads();
    for(int j=0;j<32;j+=8)
        transposed[(blockIdx.x*32+threadIdx.y+j)*padded+blockIdx.y*32+threadIdx.x].__x=tile[threadIdx.x][threadIdx.y+j];
}
struct Fp8Adjoint {
    cublasLtHandle_t handle;
    Buffer<FP8> a,b,dt,direct;
    Buffer<float> scales;
    Buffer<char> workspace;
    static constexpr size_t bytes=32<<20;
    explicit Fp8Adjoint(int cap):a(cap*H),b(P),dt(cap*H),direct(cap*H),scales(3),workspace(bytes){
        BLAS(cublasLtCreate(&handle));
    }
    ~Fp8Adjoint(){cublasLtDestroy(handle);}
    void product(int k,int cols,FP8 *lhs,FP8 *rhs,float *scale,void *out,cudaDataType_t dtype,float beta){
        cublasLtMatmulDesc_t op;
        cublasLtMatrixLayout_t x,y,z;
        BLAS(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t trans=CUBLAS_OP_T;
        float *dy_scale=scales.p+2;
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&scale,sizeof(scale)));
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&dy_scale,sizeof(dy_scale)));
        BLAS(cublasLtMatrixLayoutCreate(&x,CUDA_R_8F_E4M3,k,H,k));
        BLAS(cublasLtMatrixLayoutCreate(&y,CUDA_R_8F_E4M3,k,cols,k));
        BLAS(cublasLtMatrixLayoutCreate(&z,dtype,H,cols,H));
        float one=1;
        BLAS(cublasLtMatmul(handle,op,&one,lhs,x,rhs,y,&beta,out,z,out,z,nullptr,workspace.p,bytes,nullptr));
        cublasLtMatrixLayoutDestroy(x);
        cublasLtMatrixLayoutDestroy(y);
        cublasLtMatrixLayoutDestroy(z);
        cublasLtMatmulDescDestroy(op);
    }
    void apply(BF *input,BF *weights,BF *dy,int n,BF *dx,float *dw,bool accumulate){
        int padded=(n+31)&~31;
        GPU(cudaMemsetAsync(scales.p,0,3*sizeof(float)));
        peak<<<4096,BS>>>(input,n*H,scales);
        peak<<<4096,BS>>>(weights,P,scales.p+1);
        peak<<<4096,BS>>>(dy,n*H,scales.p+2);
        scales_from_peak<<<1,3>>>(scales);
        dim3 threads(32,8),grid(H/32,padded/32);
        pack_transpose<<<grid,threads>>>(input,n,H,padded,scales,a,nullptr);
        pack_transpose<<<dim3(H/32,H/32),threads>>>(weights,H,H,H,scales.p+1,b,nullptr);
        pack_transpose<<<grid,threads>>>(dy,n,H,padded,scales.p+2,dt,direct);
        product(H,padded,b,direct,scales.p+1,dx,CUDA_R_16BF,0);
        product(padded,H,a,dt,scales,dw,CUDA_R_32F,accumulate?1.f:0.f);
    }
};
struct Model {
    unique_ptr<Fp8Adjoint> fp8;
    int cap;
    bool training;
    bool midpoint;
    Buffer<float> cross,other,midgrad;
    bool compensated=getenv("JAIDE_COMPENSATED")!=nullptr;
    Buffer<BF> low;
    Buffer<float> projected;
    float midpoint_mse=0;
    cublasHandle_t handle;
    Buffer<float> w,g,m,f,x,u,gate,inv,dx,du,b,db,total;
    Buffer<BF> weights,z,dz,aux,output,final_z;
    Buffer<Stats> stats;
    Buffer<Record> records;
    Buffer<int> best;
    Model(int batch,bool train):cap(batch),training(train),midpoint(train && !getenv("JAIDE_CE_ONLY")),
        cross(train?N/2:0),other(midpoint?batch*D:0),midgrad(midpoint?batch*D:0),
        low(train?batch*H:0),projected(train?batch*H:0),
        w(train?N:0),g(train?N:0),m(train?N:0),f(train?N:0),
        x(size_t(batch)*D),u(size_t(batch)*H),
        gate(size_t(batch)*H),inv(batch*3),
        dx(train?batch*D:0),du(train?batch*H:0),b(batch*H),db(train?batch*H:0),total(train?3:0),weights(N),
        z(size_t(batch)*H*2),dz(train?batch*D:0),aux(batch*H),output(batch*V),
        final_z(batch*D),stats(1),records(batch),best(batch) {
        if(train && getenv("JAIDE_FP8_ADJOINT")){
            if(batch%32)throw runtime_error("FP8 capacity must be divisible by 32");
            fp8=make_unique<Fp8Adjoint>(batch);
        }
        if(train)GPU(cudaMemset(cross.p,0,N/2*sizeof(float)));
        BLAS(cublasCreate(&handle));
    }
    ~Model(){cublasDestroy(handle);}
    void start(){
        init<<<(N+BS-1)/BS,BS>>>(w,weights,m,f,42);
        GPU(cudaDeviceSynchronize());
    }
    void linear(BF *input,BF *matrix,BF *out,int n,int k,int o) {
        float a=1,beta=0;
        BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,o,n,k,&a,matrix,CUDA_R_16BF,k,
            input,CUDA_R_16BF,k,&beta,out,CUDA_R_16BF,o,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void project(BF *input,BF *matrix,int n){
        float a=1,beta=0;
        for(BF *part:{input,low.p}){
            BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,H,n,H,&a,matrix,CUDA_R_16BF,H,
                part,CUDA_R_16BF,H,&beta,projected.p,CUDA_R_32F,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            int projection=(matrix-weights.p-2*E)/M;
            if(!compensated && (projection%2==0 || projection<L))break;
            beta=1;
        }
    }
    void backward(BF *input,BF *dy,int offset,int n,int k,int o,bool accumulate=false) {
        if(fp8 && k==H && o==H){
            fp8->apply(input,weights.p+offset,dy,n,dz,g.p+offset,accumulate);
        } else {
            float a=1,beta=0;
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,k,n,o,&a,weights.p+offset,CUDA_R_16BF,k,
                dy,CUDA_R_16BF,o,&beta,dz.p,CUDA_R_16BF,k,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if(accumulate)beta=1;
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,k,o,n,&a,input,CUDA_R_16BF,k,
                dy,CUDA_R_16BF,o,&beta,g.p+offset,CUDA_R_32F,k,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if(o==H) {
            if(!accumulate)GPU(cudaMemsetAsync(g.p+offset+P,0,H*sizeof(float)));
            bias_grad<<<dim3(H/BS,32),BS>>>(dy,g.p+offset+P,n);
        }
    }
    void invert(float *state,int l,int n){
        int h=n*H,blocks=h/BS,off=2*E+2*l*M;
        oftb<true,BF><<<n,BS>>>(nullptr,u,nullptr,nullptr,state,b,nullptr);
        norm<H,false><<<n,BS>>>(records,u,z.p+h,inv.p+n,nullptr,nullptr,n,l,low.p);
        project(z.p+h,weights.p+off+M,n);
        undo_translation<<<blocks,BS>>>(b,projected.p,weights.p+off+M+P);
        norm<H,false><<<n,BS>>>(records,b,z,inv,nullptr,nullptr,n,l,low.p);
        project(z,weights.p+off,n);
        undo_scale<<<blocks,BS>>>(state,u,b,projected.p,weights.p+off+P,gate);
    }
    float roundtrip_rmse=0;
    void check_reconstruction(int n){
        if(midpoint){
            target_state<<<n*D/BS,BS>>>(records,weights.p+E,dx);
            reconstruction_error<<<n*D/BS,BS>>>(other,dx,total,n);
        }
        embed<false><<<n*D/BS,BS>>>(records,weights,dx,nullptr);
        reconstruction_error<<<n*D/BS,BS>>>(x,dx,total,n);
    }
    void collide(int n){
        size_t h=size_t(n)*H;
        target_state<<<2*h/BS,BS>>>(records,weights.p+E,other);
        for(int l=L-1;l>=L/2;--l)
            invert(other,l,n);
        collision<<<2*h/BS,BS>>>(midgrad,x,other,total.p+1,n);
    }
    void backward_target(int n){
        size_t h=size_t(n)*H;
        int blocks=int(h)/BS;
        for(int l=L/2;l<L;l++){
            int off=2*E+2*l*M;
            split<<<blocks,BS>>>(other,b);
            norm<H,false><<<n,BS>>>(records,b,z,inv,nullptr,nullptr,n,l,low.p);
            project(z,weights.p+off,n);
            dilate<<<blocks,BS>>>(other,projected.p,weights.p+off+P,u,gate);
            norm<H,false><<<n,BS>>>(records,u,z.p+h,inv.p+n,nullptr,nullptr,n,l,low.p);
            inverse_scale_adj<<<blocks,BS>>>(other,gate,midgrad,du,db,aux);
            backward(z,aux,off,n,H,H,true);
            norm<H,true><<<n,BS>>>(records,nullptr,z,inv,dz,db,n,l);
            inverse_shift_adj<<<blocks,BS>>>(db,aux);
            backward(z.p+h,aux,off+M,n,H,H,true);
            norm<H,true><<<n,BS>>>(records,nullptr,z.p+h,inv.p+n,dz,du,n,l);
            oftb<false,BF><<<n,BS>>>(db,du,nullptr,nullptr,midgrad,nullptr,nullptr);
            project(z.p+h,weights.p+off+M,n);
            oftb<false><<<n,BS>>>(b,u,projected.p,weights.p+off+M+P,other,nullptr,nullptr);
        }
    }
    void forward(const Record *src, int n) {
        if(n<1 || n>cap)throw runtime_error("invalid batch length");
        GPU(cudaMemcpyAsync(records.p,src,n*sizeof(Record),cudaMemcpyHostToDevice));
        embed<false><<<n*D/BS,BS>>>(records,weights,x,nullptr);
        size_t h=size_t(n)*H;
        int blocks=int(h)/BS;
        for(int l=0;l<L;l++) {
            int offset=2*E+2*l*M;
            split<<<blocks,BS>>>(x,b);
            norm<H,false><<<n,BS>>>(records,b,z,inv,nullptr,nullptr,n,l,low.p);
            if(training){
                project(z,weights.p+offset,n);
                dilate<<<blocks,BS>>>(x,projected.p,weights.p+offset+P,u,gate);
            } else {
                linear(z,weights.p+offset,aux,n,H,H);
                dilate<<<blocks,BS>>>(x,aux.p,weights.p+offset+P,u,gate);
            }
            norm<H,false><<<n,BS>>>(records,u,z,inv,nullptr,nullptr,n,l,low.p);
            if(training){
                project(z,weights.p+offset+M,n);
                oftb<false><<<n,BS>>>(b,u,projected.p,weights.p+offset+M+P,x,nullptr,nullptr);
            } else {
                linear(z,weights.p+offset+M,aux,n,H,H);
                oftb<false><<<n,BS>>>(b,u,aux.p,weights.p+offset+M+P,x,nullptr,nullptr);
            }
            if(midpoint && l+1==L/2)collide(n);
        }
        norm<D,false><<<n,BS>>>(records,x,final_z,inv.p+2*n,nullptr,nullptr,n,0);
        linear(final_z,weights.p+E,output,n,D,V);
        GPU(cudaGetLastError());
    }
    Stats batch(const Record *src,int n,int step,float lr,int *pred=nullptr,float *losses=nullptr) {
        if(!training && !pred)throw runtime_error("training buffers unavailable");
        if(training)GPU(cudaMemsetAsync(total.p,0,3*sizeof(float)));
        forward(src,n);
        GPU(cudaMemsetAsync(stats.p,0,sizeof(Stats)));
        if(pred) GPU(cudaMemsetAsync(best.p,0x7f,n*sizeof(int)));
        objective<<<n,512>>>(records,output,stats,n,best,pred!=nullptr,losses);
        if(!pred) {
            const size_t h=size_t(n)*H;
            const int blocks=int(h)/BS;
            backward(final_z,output,E,n,D,V);
            norm<D,true><<<n,BS>>>(records,nullptr,final_z,inv.p+2*n,dz,dx,n,0);
            for(int l=L-1;l>=0;l--) {
                int offset=2*E+2*l*M;
                if(midpoint && l+1==L/2)combine<<<2*blocks,BS>>>(dx,midgrad);
                invert(x,l,n);
                float *iv=inv.p;
                BF *key=z.p;
                oftb<true,BF><<<n,BS>>>(nullptr,du,nullptr,nullptr,dx,db,aux);
                backward(key+h,aux,offset+M,n,H,H);
                norm<H,true><<<n,BS>>>(records,nullptr,key+h,iv+n,dz,du,n,l);
                dilate_back<<<blocks,BS>>>(u,gate,du,dx,aux);
                backward(key,aux,offset,n,H,H);
                norm<H,true><<<n,BS>>>(records,nullptr,key,iv,dz,db,n,l);
                join<<<blocks,BS>>>(dx,db);
            }
            if(midpoint)backward_target(n);
            GPU(cudaMemsetAsync(g.p,0,E*sizeof(float)));
            embed<true><<<n*D/BS,BS>>>(records,nullptr,dx,g);
            check_reconstruction(n);
            grad_norm<<<8192,BS>>>(g,total.p+2);
            float metrics[3];
            GPU(cudaMemcpy(metrics,total.p,sizeof(metrics),cudaMemcpyDeviceToHost));
            roundtrip_rmse=sqrtf(metrics[0]);
            midpoint_mse=metrics[1];
            if(!compensated && isfinite(roundtrip_rmse) && roundtrip_rmse>0.001f){
                compensated=true;
                cout<<"retry_full_precision_residual="<<roundtrip_rmse<<endl;
                return batch(src,n,step,lr,nullptr,losses);
            }
            if(!isfinite(roundtrip_rmse) || roundtrip_rmse>0.001f)throw runtime_error("reconstruction drift "+to_string(roundtrip_rmse));
            if(!isfinite(midpoint_mse))throw runtime_error("invalid collision");
            float norm2=metrics[2];
            if(!isfinite(norm2) || norm2<=0) throw runtime_error("invalid gradient norm");
            last_norm=sqrtf(norm2);
            optimize<<<N/2/BS,BS>>>(w,weights,g,m,f,cross,lr,1.f/(1.f-powf(.9f,step)),1.f/(1.f-powf(.98f,step)),min(1.f,1.f/last_norm));
        } else GPU(cudaMemcpy(pred,best.p,n*sizeof(int),cudaMemcpyDeviceToHost));
        Stats result;
        GPU(cudaMemcpy(&result,stats.p,sizeof(result),cudaMemcpyDeviceToHost));
        if(!isfinite(result.loss))throw runtime_error("nonfinite cross entropy");
        return result;
    }
    float last_norm=0;
    struct Header {
        char magic[8]={'J','A','I','D','E','D','0','1'};
        uint32_t width=D,layers=L,vocab=V,parameters=N;
        uint64_t step=0,position=0,tokens=0;
    };
    static_assert(sizeof(Header)==48);
    void load_inference(const string &path,Header &header,const string &out_path="") {
        if(training)throw runtime_error("inference weights cannot resume training");
        ifstream input(path,ios::binary);
        input.exceptions(ios::badbit|ios::failbit);
        input.read((char*)&header,sizeof(Header));
        bool packed=memcmp(header.magic,"JAIDEB01",8)==0;
        bool block=memcmp(header.magic,"JAIDED02",8)==0;
        size_t bytes=sizeof(Header)+size_t(N)*(packed?sizeof(BF):block?14:12);
        if((!packed && !block && memcmp(header.magic,"JAIDED01",8)!=0) || header.width!=D ||
           header.layers!=L || header.vocab!=V || header.parameters!=N || filesystem::file_size(path)!=bytes)
            throw runtime_error("invalid inference weights");
        ofstream out;
        if(!out_path.empty()){
            if(packed || out_path==path)throw runtime_error("expected full checkpoint and distinct export path");
            out.exceptions(ios::badbit|ios::failbit);
            out.open(out_path+".tmp",ios::binary);
            memcpy(header.magic,"JAIDEB01",8);
            out.write((char*)&header,sizeof(Header));
        }
        constexpr int chunk=1<<23;
        Buffer<float> staging(packed?0:chunk);
        vector<float> master(packed?0:chunk);
        vector<BF> host(chunk);
        for(int i=0;i<N;i+=chunk){
            int count=min(chunk,N-i);
            size_t size=count*sizeof(BF);
            if(packed){
                input.read((char*)host.data(),size);
                GPU(cudaMemcpy(weights.p+i,host.data(),size,cudaMemcpyHostToDevice));
            } else {
                input.read((char*)master.data(),count*sizeof(float));
                GPU(cudaMemcpy(staging.p,master.data(),count*sizeof(float),cudaMemcpyHostToDevice));
                castw<<<(count+BS-1)/BS,BS>>>(staging,weights.p+i,count);
                GPU(cudaGetLastError());
                if(out.is_open()){
                    GPU(cudaMemcpy(host.data(),weights.p+i,size,cudaMemcpyDeviceToHost));
                    out.write((char*)host.data(),size);
                }
            }
        }
        if(out.is_open()){
            out.close();
            filesystem::rename(out_path+".tmp",out_path);
        }
    }
    void checkpoint(const string &path,Header &header,bool save) {
        if(!training)throw runtime_error("optimizer state unavailable");
        string temp=save?path+".tmp":path;
        fstream file;
        file.exceptions(ios::badbit|ios::failbit);
        file.open(temp,ios::binary|(save?ios::out|ios::trunc:ios::in));
        bool block=save;
        if(save){
            memcpy(header.magic,"JAIDED02",8);
            file.write((char*)&header,sizeof(Header));
        }
        else {
            file.read((char*)&header,sizeof(Header));
            block=memcmp(header.magic,"JAIDED02",8)==0;
            if((!block && memcmp(header.magic,"JAIDED01",8)!=0) || header.width!=D || header.layers!=L || header.vocab!=V ||
               header.parameters!=N || filesystem::file_size(path)!=sizeof(Header)+size_t(N)*(block?14:12))
                throw runtime_error("incompatible dense checkpoint");
        }
        vector<float> host(1<<24);
        for(float *param:{w.p,m.p,f.p,cross.p})for(size_t i=0;i<(param==cross.p?N/2:N);i+=host.size()) {
            if(param==cross.p && !block)break;
            size_t bytes=min(size_t(param==cross.p?N/2:N)-i,host.size())*sizeof(float);
            if(save){
                GPU(cudaMemcpy(host.data(),param+i,bytes,cudaMemcpyDeviceToHost));
                file.write((char*)host.data(),bytes);
            } else {
                file.read((char*)host.data(),bytes);
                GPU(cudaMemcpy(param+i,host.data(),bytes,cudaMemcpyHostToDevice));
            }
        }
        file.close();
        if(save)filesystem::rename(temp,path);
        else castw<<<(N+BS-1)/BS,BS>>>(w,weights,N);
    }
};
vector<Record> dataset(const string &name){
    auto bytes=filesystem::file_size(name);
    if(bytes%sizeof(Record) || bytes==0)throw runtime_error("invalid corpus size");
    vector<Record> data(bytes/sizeof(Record));
    ifstream f(name,ios::binary);
    if(!f.read((char*)data.data(),bytes))throw runtime_error("incomplete corpus");
    size_t answers=0,docs=0;
    for(size_t i=0;i<data.size();i++){
        auto &r=data[i];
        if(r.ids[0]>=V || r.ids[1]>=V || r.ids[2]>=V || r.ids[3]>=V || r.target>=V || r.target==0 ||
           r.assistant>1 || (r.position==0 ? (r.ids[0]!=2 || (i && data[i-1].target!=3)) :
            (!i || data[i-1].position+1!=r.position || data[i-1].target!=r.ids[0])))throw runtime_error("bad record at "+to_string(i));
        answers+=r.assistant; docs+=r.position==0;
    }
    if(!answers || data.back().target!=3)throw runtime_error("incomplete final answer");
    cout<<"data="<<name<<" pairs="<<docs<<" tokens="<<data.size()<<" answer_tokens="<<answers<<endl;
    return data;
}
int batch_size(const vector<Record> &data,size_t pos,int cap){
    size_t end=min(data.size(),pos+cap);
    while(end<data.size() && end>pos && data[end].position)end--;
    if(end==pos)throw runtime_error("dialogue exceeds batch");
    return end-pos;
}
void evaluate(Model &model,const vector<Record>&data,const string &path,bool details=false){
    Buffer<float> losses(details?model.cap:1);
    vector<float> nll(details?data.size():0);
    vector<int> pred(data.size());
    double ce=0,acc=0,five=0,n=0;
    for(size_t i=0;i<data.size();){
        int count=batch_size(data,i,model.cap);
        Stats s=model.batch(&data[i],count,0,0,pred.data()+i,details?losses.p:nullptr);
        if(details) GPU(cudaMemcpy(nll.data()+i,losses.p,count*sizeof(float),cudaMemcpyDeviceToHost));
        ce+=s.answer_loss;acc+=s.correct;five+=s.top5;n+=s.answers;
        i+=count;
    }
    cout<<"evaluation="<<path<<" answers="<<long(n)<<" nll="<<ce/n<<" top1="<<acc/n<<" top5="<<five/n<<endl;
    ofstream out(path,ios::binary);
    out.exceptions(ios::badbit|ios::failbit);
    out.write((char*)pred.data(),pred.size()*sizeof(int));
    out.close();
    if(details){
        ofstream scores(path+".nll",ios::binary);
        scores.exceptions(ios::badbit|ios::failbit);
        scores.write((char*)nll.data(),nll.size()*sizeof(float));
        scores.close();
    }
}
using Clock=chrono::steady_clock;
double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
void interact(Model& model){
    uint32_t count;
    vector<Record> prompt(model.cap);
    vector<BF> logits(V);
    while(cin.read((char*)&count,sizeof(count))) {
        if(count==0 || count>unsigned(model.cap) || !cin.read((char*)prompt.data(),size_t(count)*sizeof(Record)))throw runtime_error("invalid prompt length");
        for(unsigned i=0;i<count;i++){
            if(prompt[i].position!=i)throw runtime_error("bad prompt position");
            for(auto id:prompt[i].ids)if(id>=V)throw runtime_error("bad prompt token");
        }
        model.forward(prompt.data(),count);
        GPU(cudaMemcpy(logits.data(),model.output.p+(count-1)*V,V*sizeof(BF),cudaMemcpyDeviceToHost));
        cout.write((char*)logits.data(),V*sizeof(BF)).flush();
    }
}
int main(int argc,char **argv)try {
    if(argc<4)throw runtime_error("expected mode, capacity, checkpoint");
    string mode=argv[1],path=argv[3];
    int batch=stoi(argv[2]);
    if(batch<1 || batch>32768)throw runtime_error("invalid batch");
    const bool bench=mode=="bench";
    const bool adapt=mode=="adapt";
    Model net(batch,mode=="train" || mode=="resume" || adapt || bench);
    Model::Header h;
    if(bench){
        if(argc!=6)throw runtime_error("bench needs corpus and steps");
        net.checkpoint(path,h,false);
        auto corpus=dataset(argv[4]);
        size_t pos=0, measured=0,free_bytes,all_bytes;
        int steps=stoi(argv[5]);
        if(steps<1)throw runtime_error("invalid steps");
        GPU(cudaMemGetInfo(&free_bytes,&all_bytes));
        cout<<"used_mib="<<((all_bytes-free_bytes)>>20)<<" fp8_adjoint="<<bool(net.fp8)<<" compensated="<<net.compensated<<" midpoint="<<net.midpoint<<endl;
        auto start=Clock::now();
        float worst=0;
        for(int i=0;i<steps+2;i++){
            if(pos>=corpus.size())throw runtime_error("insufficient data");
            int count=batch_size(corpus,pos,batch);
            auto result=net.batch(corpus.data()+pos,count,++h.step,1.e-5f);
            worst=max(worst,net.roundtrip_rmse);
            pos+=count;
            if(i==1)start=Clock::now();
            if(i>=2)measured+=count;
            if(i==0 || i==steps+1)cout<<"step="<<i<<" loss="<<result.loss/count<<" midpoint_mse="<<net.midpoint_mse<<" roundtrip_rmse="<<net.roundtrip_rmse<<" grad_norm="<<net.last_norm<<endl;
        }
        GPU(cudaDeviceSynchronize());
        cout<<"measured="<<measured<<" tok_s="<<long(measured/elapsed(start))<<" max_rmse="<<worst<<" compensated_end="<<net.compensated<<endl;
        if(net.midpoint && getenv("JAIDE_BENCH_RELOAD")){
            auto scratch=path+".benchmark";
            if(filesystem::exists(scratch))throw runtime_error("benchmark output exists");
            h.position=pos;h.tokens=corpus.size();
            net.checkpoint(scratch,h,true);
            Model::Header restored;
            net.checkpoint(scratch,restored,false);
            if(restored.step!=h.step || restored.position!=pos)throw runtime_error("cursor mismatch");
            filesystem::remove(scratch);
            cout<<"D02_reload_step="<<restored.step<<endl;
        }
        return 0;
    }
    if(mode=="export"){
        if(argc!=5)throw runtime_error("export requires output file");
        net.load_inference(path,h,argv[4]);
        return 0;
    }
    if(mode=="serve" || mode=="eval" || mode=="score"){
        net.load_inference(path,h);
        if(mode=="score") {
            if(argc<6 || argc%2)throw runtime_error("score requires dataset/output pairs");
            for(int i=4;i<argc;i+=2)evaluate(net,dataset(argv[i]),argv[i+1],true);
        } else if(mode=="serve")interact(net);
        else {
            if(argc!=6)throw runtime_error("eval requires data and output");
            evaluate(net,dataset(argv[4]),argv[5]);
        }
        return 0;
    }
    if(argc!=(adapt?8:7) || (!adapt && mode!="train" && mode!="resume"))throw runtime_error("train requires corpus, test set, snapshot frequency");
    int interval=stoi(argv[6]);
    auto data=dataset(argv[4]);
    if(adapt){
        if(path==argv[7] || interval!=0)throw runtime_error("adapt requires separate output and final-only save");
        net.checkpoint(argv[7],h,false);
        if(h.position!=h.tokens)throw runtime_error("incomplete parent checkpoint");
        cout<<"parent_steps="<<h.step<<" parent_tokens="<<h.tokens<<endl;
        h.position=0;
        h.tokens=data.size();
    } else if(mode=="resume") {
        net.checkpoint(path,h,false);
        if(h.tokens!=data.size() || h.position>=h.tokens || data[h.position].position!=0)throw runtime_error("resume cursor mismatch");
    } else {
        net.start();
        h.tokens=data.size();
    }
    cout<<"JAIDE dense_affine parameters="<<N<<" RSF="<<2*L*M<<" vocab="<<V<<" width="<<D<<" layers="<<L<<" batch_cap="<<batch<<endl;
    auto start=Clock::now(),last=start;
    double sum=0,hits=0,answers=0,nll=0;
    size_t tokens=0;
    while(h.position<data.size()){
        int n=batch_size(data,h.position,batch);
        double fraction=double(h.position)/h.tokens;
        float lr=(adapt?0.000035f:0.00015f)*min(1.0,double(h.step+1)/200.0)*(0.12+0.88*(0.5+0.5*cos(3.141592653589793*fraction)));
        auto s=net.batch(&data[h.position],n,h.step+1,lr);
        h.step++;h.position+=n;
        sum+=s.loss;hits+=s.correct;answers+=s.answers;nll+=s.answer_loss;tokens+=n;
        if(h.step<=5 || h.step%50==0 || h.position==data.size()){
            double dt=elapsed(last);
            cout<<"step="<<h.step<<" tokens="<<h.position<<" fraction="<<double(h.position)/h.tokens<<" loss="<<sum/tokens<<" answer_nll="<<nll/max(1.,answers)<<" answer_top1="<<hits/max(1.,answers)<<" midpoint_mse="<<net.midpoint_mse<<" roundtrip_rmse="<<net.roundtrip_rmse<<" grad_norm="<<net.last_norm<<" lr="<<lr<<" tok_s="<<long(tokens/dt)<<" seconds="<<elapsed(start)<<endl;
            tokens=0;sum=hits=answers=nll=0;last=Clock::now();
        }
        if((interval>0 && h.step%interval==0) || h.position==h.tokens){
            net.checkpoint(path,h,true);
            cout<<"saved="<<h.step<<" position="<<h.position<<endl;
            last=Clock::now();
        }
    }
    cout<<"completed steps="<<h.step<<" seconds="<<elapsed(start)<<endl;
    return 0;
} catch(const exception &err) {
    cerr<<err.what()<<endl;
    return 1;
}
