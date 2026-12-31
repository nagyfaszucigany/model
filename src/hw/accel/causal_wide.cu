#include "main_gpu.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>

namespace {
constexpr int D = 32768, H = D/2, N = 512, W = 32;
constexpr double K = 0.7071067811865475244;
using Result = futhark_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32;

__device__ inline float checked(double x, int *bad) {
    float z = float(x);
    if (!isfinite(z)) atomicExch(bad, 1);
    return z;
}

__device__ inline float plus(float a, float b) {
    return float((double(a) + b) * K);
}

template<bool high, bool inverse>
__global__ void diffuse(const float *__restrict__ in, float *__restrict__ out) {
    const int base = high ? (blockIdx.x/4)*D + (blockIdx.x%4)*256 + threadIdx.x : (blockIdx.x*8 + threadIdx.x/32)*1024 + threadIdx.x%32;
    constexpr int stride = high ? 1024 : 32;
    float v[32];
    #pragma unroll
    for (int i=0; i<32; ++i) {
        float a = in[base+i*stride];
        if (!high) {
            #pragma unroll
            for (int mask=1; mask<=16; mask*=2) {
                float peer = __shfl_xor_sync(0xffffffff,a,mask);
                a = plus(peer,(threadIdx.x & mask) ? -a : a);
            }
        }
        v[i]=a;
    }
    #pragma unroll
    for (int mask=1; mask<=16; mask*=2) {
        #pragma unroll
        for (int i=0; i<32; ++i) {
            if (!(i&mask)) {
                float a=v[i], b=v[i+mask];
                v[i]=plus(a,b);
                v[i+mask]=plus(a,-b);
            }
        }
    }
    if (high && inverse) {
        #pragma unroll
        for (int i=0; i<16; ++i) {
            float a=v[i], b=v[i+16];
            v[i]=plus(a,b);
            v[i+16]=plus(b,-a);
        }
    }
    #pragma unroll
    for (int i=0; i<32; ++i) out[base+i*stride]=v[i];
}

template<bool inverse>
void transform(float *x, float *tmp, int rows) {
    diffuse<false,false><<<rows*4,256>>>(x,tmp);
    diffuse<true,inverse><<<rows*4,256>>>(tmp,x);
}

__device__ inline double sum_block(double v) {
    __shared__ double sums[32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    #pragma unroll
    for(int s=16;s;s/=2) v+=__shfl_down_sync(0xffffffff,v,s);
    __syncthreads();
    if(lane==0) sums[warp]=v;
    __syncthreads();
    v=lane<blockDim.x/32?sums[lane]:0;
    #pragma unroll
    for(int s=16;s;s/=2) v+=__shfl_xor_sync(0xffffffff,v,s);
    return v;
}

__device__ inline double prefix(double v) {
    __shared__ double partial[16][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    partial[warp][lane]=v;
    __syncthreads();
    double r=0;
    #pragma unroll
    for(int k=0;k<16;++k) if (k<warp) r+=partial[k][lane];
    return r;
}

__device__ inline double affine(half2 w, float a) {
    float2 c=__half22float2(w);
    return double(c.x)*a+c.y;
}

template<class T>
__global__ void forward(const T *x, float *y, const half2 *ws, const half2 *wt, int shift,
                        float lo, float hi, double *ld, int *bad) {
    const int lane=threadIdx.x%32, t0=(threadIdx.x/32)*W;
    const int j=(blockIdx.x*32+lane)%H, batch=blockIdx.x/(H/32);
    const int row=(batch*N+t0)*D;
    const int aidx=row+((j+shift)&(D-1)), bidx=row+((j+H+shift)&(D-1));
    float b[W];
    double acc=0;
    #pragma unroll
    for (int k=0;k<W;++k) {
        b[k]=float(x[bidx+k*D]);
        acc+=b[k];
    }
    acc=prefix(acc);
    const half2 srow=ws[j], trow=wt[j];
    double vol=0;
    #pragma unroll 4
    for(int k=0;k<W;++k) {
        float key=float(acc)/sqrtf(float(max(1,t0+k)));
        acc+=b[k];
        float s=float(fmin(double(hi),fmax(double(lo),affine(srow,key))));
        float a=float(x[aidx+k*D]);
        float u=checked(double(a)*exp(double(s)),bad);
        if (a!=0 && u==0) atomicExch(bad,1);
        float v=checked(double(b[k])+affine(trow,u),bad);
        y[row+k*D+j]=plus(u,-v);
        y[row+k*D+j+H]=plus(u,v);
        vol+=s;
    }
    double v=sum_block(vol);
    if(threadIdx.x==0) atomicAdd(ld,v);
}

__device__ inline double huber(double e) {
    return fabs(e)<=100 ? e*e : 200*fabs(e)-10000;
}

__global__ void objective(const float *y, const half *targets, float *grad, int rows,
                          float scale, double *loss, int *bad) {
    int r=blockIdx.x*D, n=(blockIdx.x+1)%rows*D;
    double xx=0,tt=0,nn=0,xt=0,xn=0,err=0;
    bool different=false;
    for(int j=threadIdx.x;j<D;j+=blockDim.x) {
        double x=y[r+j], t=__half2float(targets[r+j]), z=__half2float(targets[n+j]);
        xx+=x*x;
        tt+=t*t;
        nn+=z*z;
        xt+=x*t;
        xn+=x*z;
        err+=huber(x-t);
        different|=t!=z;
    }
    bool distinct=__syncthreads_or(different);
    xx=sum_block(xx)+1e-12;
    tt=sum_block(tt);
    nn=sum_block(nn);
    double tx=sqrt(xx*(1e-12+tt)), nx=sqrt(xx*(1e-12+nn));
    double pos=sum_block(xt)/tx, other=sum_block(xn)/nx;
    double gap=tt>0 && distinct ? fmax(0.,0.2+other-pos) : 0.;
    double e=sum_block(err);
    if(threadIdx.x==0) atomicAdd(loss,((tt>0 ? 1-pos+gap*gap/2 : 0)+e/D)*scale/rows);
    for(int j=threadIdx.x;j<D;j+=blockDim.x) {
        double x=y[r+j], t=__half2float(targets[r+j]), z=__half2float(targets[n+j]);
        double dp=t/tx-pos*x/xx, dn=z/nx-other*x/xx;
        float angular=tt>0 ? checked((gap*(dn-dp)-dp)*scale/rows,bad) : 0;
        float radial=checked(2*fmax(-100.,fmin(100.,x-t))*scale/(rows*double(D)),bad);
        grad[r+j]=angular+radial;
    }
}

__global__ void adjoint(const float *y, const float *g, float *previous, float *dx,
                        const half2 *ws, const half2 *wt, int shift, float lo, float hi,
                        float *dk, double4 *terms, int *bad) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, t0=warp*W;
    const int j=(blockIdx.x*32+lane)%H, batch=blockIdx.x/(H/32);
    const int row=(batch*N+t0)*D;
    const int aidx=row+((j+shift)&(D-1)), bidx=row+((j+H+shift)&(D-1));
    const half2 srow=ws[j], trow=wt[j];
    float b[W];
    double acc=0;
    #pragma unroll
    for(int k=0;k<W;++k) {
        int idx=row+k*D+j;
        b[k]=checked(double(y[idx+H])-affine(trow,y[idx]),bad);
        previous[bidx+k*D]=b[k];
        acc+=b[k];
    }
    acc=prefix(acc);
    double4 m=make_double4(0,0,0,0);
    #pragma unroll 4
    for(int k=0;k<W;++k) {
        int idx=row+k*D+j;
        float key=float(acc)/sqrtf(float(max(1,t0+k)));
        acc+=b[k];
        double pre=affine(srow,key);
        float s=float(fmin(double(hi),fmax(double(lo),pre)));
        float u=y[idx];
        float a=checked(double(u)*exp(-double(s)),bad);
        if(u!=0 && a==0) atomicExch(bad,1);
        previous[aidx+k*D]=a;
        double db=g[idx+H];
        double mixed=double(g[idx])+double(__low2float(trow))*db;
        double ds=(pre>lo && pre<hi) ? mixed*u : 0;
        dk[(batch*N+t0+k)*H+j]=checked(ds*double(__low2float(srow))/sqrt(double(max(1,t0+k))),bad);
        dx[aidx+k*D]=checked(mixed*exp(double(s)),bad);
        m.x+=ds*key;
        m.y+=ds;
        m.z+=db*u;
        m.w+=db;
    }
    terms[(batch*16+warp)*H+j]=m;
}

__global__ void reverse_keys(const float *g, float *dx, const float *dk, int shift, int *bad) {
    int lane=threadIdx.x%32, t0=N-1-(threadIdx.x/32)*W;
    int j=(blockIdx.x*32+lane)%H, batch=blockIdx.x/(H/32);
    int row=(batch*N+t0)*D;
    float keys[W];
    double acc=0;
    #pragma unroll
    for(int k=0;k<W;++k) {
        keys[k]=dk[(batch*N+t0-k)*H+j];
        acc+=keys[k];
    }
    acc=prefix(acc);
    #pragma unroll
    for(int k=0;k<W;++k) {
        dx[row-k*D+((j+H+shift)&(D-1))]=checked(double(g[row-k*D+j+H]+float(acc)),bad);
        acc+=keys[k];
    }
}

__global__ void moments(const double4 *terms, int batch, float *gs, float *gt, float factor, int *bad) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    double s[5]={}, t[5]={};
    for(int b=0;b<batch;++b) {
        double4 v=make_double4(0,0,0,0);
        #pragma unroll
        for(int w=0;w<16;++w) {
            double4 m=terms[(b*16+w)*H+j];
            v.x+=m.x;
            v.y+=m.y;
            v.z+=m.z;
            v.w+=m.w;
        }
        s[0]+=v.x; s[1]+=v.y; s[2]+=v.x*v.x*batch; s[3]+=v.x*v.y*batch; s[4]+=v.y*v.y*batch;
        t[0]+=v.z; t[1]+=v.w; t[2]+=v.z*v.z*batch; t[3]+=v.z*v.w*batch; t[4]+=v.w*v.w*batch;
    }
    for(int k=0;k<5;++k) {
        gs[j*5+k]=checked(s[k]*factor,bad);
        gt[j*5+k]=checked(t[k]*factor,bad);
    }
}

__global__ void reconstruction(const float *x, const half *input, int rows, double *drift) {
    double sum=0;
    for(int i=blockIdx.x*D+threadIdx.x;i<(blockIdx.x+1)*D;i+=blockDim.x)
        sum+=huber(double(x[i])-__half2float(input[i]));
    double e=sum_block(sum);
    if(threadIdx.x==0) atomicAdd(drift,e/(rows*double(D)));
}

struct Context {
    CUcontext ctx=nullptr;
    void *memory=nullptr;
    bool active=false;
    ~Context() {
        if(memory) cudaFreeAsync(memory,0);
        if(active) cuCtxPopCurrent(&ctx);
    }
};

struct Array {
    futhark_context *ctx;
    futhark_f32_3d *value=nullptr;
    ~Array() {
        if(value) futhark_free_f32_3d(ctx,value);
    }
    float *raw() const {
        return reinterpret_cast<float*>(futhark_values_raw_f32_3d(ctx,value));
    }
};

#define CHECK_GPU(op) do { cudaError_t e=(op); if(e!=cudaSuccess) { fprintf(stderr,"causal_wide line %d %s\n",__LINE__,cudaGetErrorString(e)); return 1; } } while(0)
}

extern "C" int jaide_train_causal_wide(futhark_context *ctx, Result **out, futhark_f16_3d *targets,
    futhark_f16_3d *inputs, futhark_i64_1d *lengths, futhark_f16_3d *s, futhark_f16_3d *t,
    bool mean, float factor, float lo, float hi, float inverse, float scale, float volume,
    bool diffusion, int64_t radix, int64_t block, int64_t stages) {
    auto xshape=futhark_shape_f16_3d(ctx,inputs);
    auto tshape=futhark_shape_f16_3d(ctx,targets);
    auto sshape=futhark_shape_f16_3d(ctx,s);
    auto wshape=futhark_shape_f16_3d(ctx,t);
    if(!mean || !diffusion || inverse!=0 || volume!=0 || radix!=1 || block!=D || stages!=15 ||
       lo < -20 || hi>20 || lo>hi || scale<0 || xshape[0]<1 || xshape[0]>64 ||
       xshape[1]!=N || xshape[2]!=D || sshape[0]<1 || sshape[0]>1024 ||
       sshape[1]!=H || sshape[2]!=2 || futhark_shape_i64_1d(ctx,lengths)[0]!=xshape[0]) return 1;
    for(int k=0;k<3;++k) if(xshape[k]!=tshape[k] || sshape[k]!=wshape[k]) return 1;
    const int batch=xshape[0], layers=sshape[0], rows=batch*N;
    const int grid=batch*(H/32);
    Array ds{ctx},dt{ctx},dx{ctx};
    if(futhark_entry_zeros_tensor_f32(ctx,&ds.value,layers,H,5) ||
       futhark_entry_zeros_tensor_f32(ctx,&dt.value,layers,H,5) ||
       futhark_entry_zeros_tensor_f32(ctx,&dx.value,batch,N,D) || futhark_context_sync(ctx)) return 1;
    auto raw=futhark_values_raw_f16_3d(ctx,inputs);
    auto input=reinterpret_cast<const half*>(raw);
    auto target=reinterpret_cast<const half*>(futhark_values_raw_f16_3d(ctx,targets));
    auto ws=reinterpret_cast<const half2*>(futhark_values_raw_f16_3d(ctx,s));
    auto wt=reinterpret_cast<const half2*>(futhark_values_raw_f16_3d(ctx,t));
    float *gs=ds.raw(), *gt=dt.raw(), *delta=dx.raw();
    if(!input || !target || !ws || !wt || !gs || !gt || !delta) return 1;
    Context device;
    if(cuPointerGetAttribute(&device.ctx,CU_POINTER_ATTRIBUTE_CONTEXT,raw)!=CUDA_SUCCESS ||
       cuCtxPushCurrent(device.ctx)!=CUDA_SUCCESS) return 1;
    device.active=true;
    const size_t count=size_t(rows)*D;
    const size_t bytes=count*sizeof(float);
    const size_t partial=size_t(batch)*16*H*sizeof(double4);
    CHECK_GPU(cudaMallocAsync(&device.memory,4*bytes+bytes/2+partial+64,0));
    float *x=static_cast<float*>(device.memory), *y=x+count, *tmp=y+count, *alt=tmp+count, *dk=alt+count;
    auto terms=reinterpret_cast<double4*>(dk+count/2);
    auto metrics=reinterpret_cast<double*>(reinterpret_cast<char*>(terms)+partial);
    auto bad=reinterpret_cast<int*>(metrics+3);
    CHECK_GPU(cudaMemsetAsync(metrics,0,64));
    for(int l=0;l<layers;++l) {
        if(l==0) forward<<<grid,512>>>(input,y,ws+l*H,wt+l*H,l+1,lo,hi,metrics+2,bad);
        else forward<<<grid,512>>>(x,y,ws+l*H,wt+l*H,l+1,lo,hi,metrics+2,bad);
        transform<false>(y,tmp,rows);
        float *swap=x; x=y; y=swap;
    }
    float *grad=layers%2?alt:delta, *next=layers%2?delta:alt;
    objective<<<rows,256>>>(x,target,grad,rows,scale,metrics,bad);
    for(int l=layers-1;l>=0;--l) {
        transform<true>(x,tmp,rows);
        transform<true>(grad,tmp,rows);
        adjoint<<<grid,512>>>(x,grad,y,next,ws+l*H,wt+l*H,l+1,lo,hi,dk,terms,bad);
        reverse_keys<<<grid,512>>>(grad,next,dk,l+1,bad);
        moments<<<H/128,128>>>(terms,batch,gs+l*H*5,gt+l*H*5,factor,bad);
        float *swap=x; x=y; y=swap;
        swap=grad; grad=next; next=swap;
    }
    reconstruction<<<rows,256>>>(x,input,rows,metrics+1);
    CHECK_GPU(cudaGetLastError());
    struct { double loss,drift,ld; int error; } result;
    CHECK_GPU(cudaMemcpy(&result,metrics,sizeof(result),cudaMemcpyDeviceToHost));
    CHECK_GPU(cudaFreeAsync(device.memory,0));
    device.memory=nullptr;
    CHECK_GPU(cudaStreamSynchronize(0));
    if(result.error || !std::isfinite(float(result.loss)) || !std::isfinite(float(result.drift)) ||
       !std::isfinite(float(result.ld/rows))) return 1;
    return futhark_new_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32(ctx,out,ds.value,dt.value,dx.value,
        float(result.loss),float(result.drift),float(result.ld/rows));
}
#include "triple_wide.cuh"
