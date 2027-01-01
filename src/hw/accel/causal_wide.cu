#include "main_gpu.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <new>
#include <cstdlib>

namespace {
constexpr int D = 32768, H = D/2, N = 512;
constexpr int causal_threads = 1024;
constexpr int causal_warps = causal_threads / 32;
constexpr int W = N / causal_warps;
using Result = futhark_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32;

__device__ inline float checked(double x, int *bad) {
    float z = float(x);
    if (!isfinite(z)) atomicExch(bad, 1);
    return z;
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
    __syncthreads();
    #pragma unroll
    for(int s=16;s;s/=2) v+=__shfl_xor_sync(0xffffffff,v,s);
    return v;
}

__device__ inline double prefix(double v) {
    __shared__ double partial[causal_warps][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    partial[warp][lane]=v;
    __syncthreads();
    double r=0;
    #pragma unroll
    for(int k=0;k<causal_warps;++k) if (k<warp) r+=partial[k][lane];
    return r;
}

__device__ inline double affine(half2 w, float a) {
    float2 c=__half22float2(w);
    return double(c.x)*a+c.y;
}

template<class T>
__global__ __launch_bounds__(causal_threads) void forward(const T *x, float *y, const half2 *ws, const half2 *wt, int shift,
                        float lo, float hi, const int64_t *lengths, double *ld, int *bad) {
    const int lane=threadIdx.x%32, t0=(threadIdx.x/32)*W;
    const int j=(blockIdx.x*32+lane)%H, batch=blockIdx.x/(H/32);
    const size_t row=(size_t(batch)*N+t0)*D;
    const size_t aidx=row+((j+shift)&(D-1)), bidx=row+((j+H+shift)&(D-1));
    float b[W];
    double acc=0;
    #pragma unroll
    for (int k=0;k<W;++k) {
        b[k]=t0+k<lengths[batch]?float(x[bidx+k*D]):0.0f;
        acc+=b[k];
    }
    acc=prefix(acc);
    const half2 srow=ws[j], trow=wt[j];
    double vol=0;
    #pragma unroll 4
    for(int k=0;k<W;++k) {
        if(t0+k>=lengths[batch]) break;
        float key=float(acc)/sqrtf(float(max(1,t0+k)));
        acc+=b[k];
        float s=float(fmin(double(hi),fmax(double(lo),affine(srow,key))));
        float a=float(x[aidx+k*D]);
        float u=checked(a*__expf(s),bad);
        if (a!=0 && u==0) atomicExch(bad,1);
        float v=checked(double(b[k])+affine(trow,u),bad);
        y[row+k*D+j]=u;
        y[row+k*D+j+H]=v;
        vol+=s;
    }
    double v=sum_block(vol);
    if(threadIdx.x==0) atomicAdd(ld,v);
}

__device__ inline double huber(double e) {
    return fabs(e)<=100 ? e*e : 200*fabs(e)-10000;
}

struct TargetRows {
    const half *weights;
    const uint32_t *ids;

    __device__ const half *row(size_t position) const {
        return weights + (ids ? size_t(ids[position]) : position) * D;
    }
};

__global__ void objective(const float *y, TargetRows targets, float *grad, int rows,
                          float scale, double *loss, int *bad, const int *active, bool compact) {
    const size_t row=blockIdx.x, next=(row+1)%rows;
    const size_t r=size_t(compact?row:active[row])*D;
    const half *positive=targets.row(active[row]);
    const half *negative=targets.row(active[next]);
    double xx=0,tt=0,nn=0,xt=0,xn=0,err=0;
    bool different=false;
    for(int j=threadIdx.x;j<D;j+=blockDim.x) {
        double x=y[r+j], t=__half2float(positive[j]), z=__half2float(negative[j]);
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
        double x=y[r+j], t=__half2float(positive[j]), z=__half2float(negative[j]);
        double dp=t/tx-pos*x/xx, dn=z/nx-other*x/xx;
        float angular=tt>0 ? checked((gap*(dn-dp)-dp)*scale/rows,bad) : 0;
        float radial=checked(2*fmax(-100.,fmin(100.,x-t))*scale/(rows*double(D)),bad);
        grad[r+j]=angular+radial;
    }
}

__global__ __launch_bounds__(causal_threads) void adjoint(const float *y, const float *g, float *previous, float *dx,
                        const half2 *ws, const half2 *wt, int shift, float lo, float hi,
                        const int64_t *lengths, double4 *terms, int *bad) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, t0=warp*W;
    const int j=(blockIdx.x*32+lane)%H, batch=blockIdx.x/(H/32);
    const size_t row=(size_t(batch)*N+t0)*D;
    const size_t aidx=row+((j+shift)&(D-1)), bidx=row+((j+H+shift)&(D-1));
    const half2 srow=ws[j], trow=wt[j];
    __shared__ double reverse_partial[causal_warps][32];
    __shared__ double4 channel_moments[causal_warps][32];
    float b[W], key_delta[W];
    double acc=0;
    #pragma unroll
    for(int k=0;k<W;++k) {
        size_t idx=row+k*D+j;
        if(t0+k>=lengths[batch]){
            b[k]=0.0f;
            continue;
        }
        b[k]=checked(double(y[idx+H])-affine(trow,y[idx]),bad);
        previous[bidx+k*D]=b[k];
        acc+=b[k];
    }
    acc=prefix(acc);
    double4 m=make_double4(0,0,0,0);
    double running=0;
    #pragma unroll 4
    for(int k=0;k<W;++k) {
        if(t0+k>=lengths[batch]) break;
        size_t idx=row+k*D+j;
        float key=float(acc)/sqrtf(float(max(1,t0+k)));
        acc+=b[k];
        double pre=affine(srow,key);
        float s=float(fmin(double(hi),fmax(double(lo),pre)));
        float u=y[idx];
        const float e=__expf(s);
        float a=checked(u*__frcp_rn(e),bad);
        if(u!=0 && a==0) atomicExch(bad,1);
        previous[aidx+k*D]=a;
        const double db=g[idx+H];
        const double mixed=double(g[idx])+double(__low2float(trow))*db;
        double ds=(pre>lo && pre<hi) ? mixed*u : 0;
        key_delta[k]=checked(ds*double(__low2float(srow))/sqrt(double(max(1,t0+k))),bad);
        running+=key_delta[k];
        dx[aidx+k*D]=checked(mixed*e,bad);
        m.x+=ds*key;
        m.y+=ds;
        m.z+=db*u;
        m.w+=db;
    }
    reverse_partial[warp][lane]=running;
    channel_moments[warp][lane]=m;
    __syncthreads();
    running=0;
    for(int w=causal_warps-1;w>warp;--w) running+=reverse_partial[w][lane];
    #pragma unroll
    for(int k=W-1;k>=0;--k){
        if(t0+k>=lengths[batch]) continue;
        dx[bidx+size_t(k)*D]=checked(g[row+size_t(k)*D+j+H]+float(running),bad);
        running+=key_delta[k];
    }
    if(warp==0){
        double4 total=make_double4(0,0,0,0);
        #pragma unroll
        for(int w=0;w<causal_warps;w++){
            const double4 v=channel_moments[w][lane];
            total.x+=v.x;total.y+=v.y;total.z+=v.z;total.w+=v.w;
        }
        terms[size_t(batch)*H+j]=total;
    }
}

__global__ void moments(const double4 *terms, int batch, const int64_t *lengths, int active, float *gs, float *gt, float factor, int *bad) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    double s[5]={}, t[5]={};
    for(int b=0;b<batch;++b) {
        const double4 v=terms[size_t(b)*H+j];
        const double weight=lengths[b]?double(active)/lengths[b]:0;
        s[0]+=v.x; s[1]+=v.y; s[2]+=v.x*v.x*weight; s[3]+=v.x*v.y*weight; s[4]+=v.y*v.y*weight;
        t[0]+=v.z; t[1]+=v.w; t[2]+=v.z*v.z*weight; t[3]+=v.z*v.w*weight; t[4]+=v.w*v.w*weight;
    }
    for(int k=0;k<5;++k) {
        gs[j*5+k]=checked(s[k]*factor,bad);
        gt[j*5+k]=checked(t[k]*factor,bad);
    }
}

__global__ void reconstruction(const float *x, const half *input, int rows, const int *active, double *drift) {
    double sum=0;
    const size_t row=active[blockIdx.x];
    for(size_t i=row*D+threadIdx.x;i<(row+1)*D;i+=blockDim.x)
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

extern "C" CUstream jaide_futhark_stream(futhark_context *ctx);
extern "C" futhark_f32_3d *jaide_alloc_f32_3d(futhark_context *, int64_t, int64_t, int64_t);
#include "triple_wide.cuh"

namespace {
__global__ void diffuse_causal(float *rows, const int *active) {
    extern __shared__ float scratch[];
    const bool second=(blockIdx.x&1)!=0;
    const size_t offset=size_t(active[blockIdx.x/2])*D+(second?H:0);
    triple::Vec values;
    #pragma unroll
    for(int i=0;i<triple::R;i++) values.x[i]=rows[offset+threadIdx.x+i*triple::T];
    if(second)triple::hadamard<true>(values,scratch);
    else triple::hadamard<false>(values,scratch);
    #pragma unroll
    for(int i=0;i<triple::R;i++)
        rows[offset+triple::trans(threadIdx.x+i*triple::T)]=values.x[i];
}

int diffuse_rows(float *rows,int count,const int *active,cudaStream_t stream) {
    if(count==0)return 0;
    diffuse_causal<<<count*2,triple::T,H*sizeof(float),stream>>>(rows,active);
    CHECK_GPU(cudaGetLastError());
    return 0;
}
}

extern "C" int jaide_train_causal_wide_ex(futhark_context *ctx,Result **out,
    futhark_f16_3d *targets,futhark_f16_2d *target_weights,const uint32_t *target_ids,
    futhark_f16_3d *inputs,const int64_t *lengths,
    futhark_f16_3d *scales,futhark_f16_3d *translations,float factor,float lo,float hi,float scale,
    triple::Workspace *workspace) {
    const auto shape=futhark_shape_f16_3d(ctx,inputs);
    const int batch=shape[0], layers=futhark_shape_f16_3d(ctx,scales)[0], rows=batch*N;
    const auto raw=futhark_values_raw_f16_3d(ctx,inputs);
    Array ds{ctx},dt{ctx},dx{ctx};
    ds.value=jaide_alloc_f32_3d(ctx,layers,H,5);
    dt.value=jaide_alloc_f32_3d(ctx,layers,H,5);
    dx.value=jaide_alloc_f32_3d(ctx,batch,N,D);
    if(!ds.value||!dt.value||!dx.value)return 1;
    Context device;
    if(cuPointerGetAttribute(&device.ctx,CU_POINTER_ATTRIBUTE_CONTEXT,raw)!=CUDA_SUCCESS||
       cuCtxPushCurrent(device.ctx)!=CUDA_SUCCESS)return 1;
    device.active=true;
    const auto stream=jaide_futhark_stream(ctx);
    const size_t elements=size_t(rows)*D;
    const size_t state_bytes=3*elements*sizeof(float);
    const size_t bytes=state_bytes+size_t(batch)*H*sizeof(double4);
    if(triple::reserve(*workspace,device.ctx,stream,bytes))return 1;
    CHECK_GPU(cudaFuncSetAttribute(diffuse_causal,cudaFuncAttributeMaxDynamicSharedMemorySize,H*sizeof(float)));
    auto x=static_cast<float *>(workspace->memory), y=x+elements, alternate=y+elements;
    auto terms=reinterpret_cast<double4 *>(alternate+elements);
    auto metadata=static_cast<char *>(workspace->metadata);
    auto metrics=reinterpret_cast<double *>(metadata);
    auto bad=reinterpret_cast<int *>(metrics+3);
    auto ids_device=reinterpret_cast<int *>(metadata+64);
    auto lengths_device=reinterpret_cast<int64_t *>(ids_device+triple::max_rows);
    auto ids=static_cast<int *>(workspace->indices_host);
    int active=0;
    for(int b=0;b<batch;b++)for(int t=0;t<lengths[b];t++)ids[active++]=b*N+t;
    CHECK_GPU(cudaMemsetAsync(metrics,0,64,stream));
    CHECK_GPU(cudaMemcpyAsync(lengths_device,lengths,batch*sizeof(int64_t),cudaMemcpyHostToDevice,stream));
    if(active) CHECK_GPU(cudaMemcpyAsync(ids_device,ids,active*sizeof(int),cudaMemcpyHostToDevice,stream));
    const auto input=reinterpret_cast<const half *>(raw);
    TargetRows target{};
    if(triple::prepare_targets(ctx,*workspace,targets,target_weights,target_ids,rows,target))return 1;
    const auto ws=reinterpret_cast<const half2 *>(futhark_values_raw_f16_3d(ctx,scales));
    const auto wt=reinterpret_cast<const half2 *>(futhark_values_raw_f16_3d(ctx,translations));
    auto gs=ds.raw(),gt=dt.raw(),delta=dx.raw();
    const int grid=batch*(H/32);
    for(int l=0;l<layers;l++){
        if(l==0) forward<<<grid,causal_threads,0,stream>>>(input,y,ws+l*H,wt+l*H,l+1,lo,hi,lengths_device,metrics+2,bad);
        else forward<<<grid,causal_threads,0,stream>>>(x,y,ws+l*H,wt+l*H,l+1,lo,hi,lengths_device,metrics+2,bad);
        if(diffuse_rows(y,active,ids_device,stream))return 1;
        auto swap=x;x=y;y=swap;
    }
    auto grad=layers%2?alternate:delta, next=layers%2?delta:alternate;
    for(int b=0;b<batch;b++){
        if(lengths[b]<N) CHECK_GPU(cudaMemsetAsync(delta+(size_t(b)*N+lengths[b])*D,0,
            size_t(N-lengths[b])*D*sizeof(float),stream));
    }
    if(active)objective<<<active,256,0,stream>>>(x,target,grad,active,scale,metrics,bad,ids_device,false);
    for(int l=layers-1;l>=0;l--){
        if(diffuse_rows(x,active,ids_device,stream)||diffuse_rows(grad,active,ids_device,stream))return 1;
        adjoint<<<grid,causal_threads,0,stream>>>(x,grad,y,next,ws+l*H,wt+l*H,l+1,lo,hi,lengths_device,terms,bad);
        moments<<<H/128,128,0,stream>>>(terms,batch,lengths_device,active,gs+size_t(l)*H*5,gt+size_t(l)*H*5,factor,bad);
        auto swap=x;x=y;y=swap;
        swap=grad;grad=next;next=swap;
    }
    if(active)reconstruction<<<active,256,0,stream>>>(x,input,active,ids_device,metrics+1);
    CHECK_GPU(cudaGetLastError());
    auto result=static_cast<triple::Metrics *>(workspace->metrics_host);
    CHECK_GPU(cudaMemcpyAsync(result,metrics,sizeof(*result),cudaMemcpyDeviceToHost,stream));
    if(futhark_context_sync(ctx))return 1;
    const double ld=result->logdet/(active?active:1);
    if(result->error || !std::isfinite(float(result->forward)) || !std::isfinite(float(result->reverse)) ||
       !std::isfinite(float(ld)))return 1;
    return futhark_new_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32(ctx,out,ds.value,dt.value,dx.value,
        float(result->forward),float(result->reverse),float(ld));
}



namespace {
__global__ void scatter_embedding_delta(const int64_t *ids, const int64_t *lengths,
                                        const float *delta, float *weight_gradient,
                                        size_t sequence, size_t width, size_t rows,
                                        size_t banks) {
    const size_t occurrence = blockIdx.x;
    const size_t token = occurrence / banks;
    if (token % sequence >= static_cast<size_t>(lengths[token / sequence])) return;
    const int64_t row = ids[occurrence];
    if (row < 0 || static_cast<size_t>(row) >= rows) return;
    const size_t column = size_t(blockIdx.y) * blockDim.x + threadIdx.x;
    if (column < width) {
        const float value = delta[occurrence * width + column];
        if (value != 0.0f) atomicAdd(weight_gradient + size_t(row) * width + column, value);
    }
}

constexpr size_t scatter_tokens=8;
constexpr size_t scatter_threads=256;
constexpr size_t scatter_columns=scatter_threads*4;

__global__ void scatter_embedding_vectors(const int64_t *ids,const int64_t *lengths,const float4 *delta,
    float4 *gradient,size_t sequence,size_t width,size_t rows,size_t banks) {
    const size_t batch=blockIdx.z;
    const size_t bank=blockIdx.x%banks;
    const size_t first=(blockIdx.x/banks)*scatter_tokens;
    const size_t limit=min(first+scatter_tokens,size_t(lengths[batch]));
    const size_t column=size_t(blockIdx.y)*blockDim.x+threadIdx.x;
    if(column>=width)return;
    for(size_t token=first;token<limit;token++){
        const size_t occurrence=(batch*sequence+token)*banks+bank;
        const int64_t row=ids[occurrence];
        if(row<0||size_t(row)>=rows)continue;
        const float4 value=delta[occurrence*width+column];
        float4 *destination=gradient+size_t(row)*width+column;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if(value.x!=0.0f && value.y!=0.0f && value.z!=0.0f && value.w!=0.0f){
            atomicAdd(destination,value);
            continue;
        }
#endif
        float *components=reinterpret_cast<float *>(destination);
        if(value.x!=0.0f)atomicAdd(components,value.x);
        if(value.y!=0.0f)atomicAdd(components+1,value.y);
        if(value.z!=0.0f)atomicAdd(components+2,value.z);
        if(value.w!=0.0f)atomicAdd(components+3,value.w);
    }
}

}

extern "C" int jaide_embedding_backward(futhark_context *ctx, futhark_i64_1d *tokens,
                                         futhark_i64_1d *lengths, futhark_f32_3d *delta,
                                         futhark_f32_2d *weight_gradient, bool contextual) {
    const auto shape = futhark_shape_f32_3d(ctx, delta);
    const auto weights = futhark_shape_f32_2d(ctx, weight_gradient);
    const size_t banks = contextual ? 4 : 1;
    const size_t sequence = shape[1];
    const size_t count = size_t(shape[0]) * sequence * banks;
    const size_t width = size_t(weights[1]) / banks;
    if (shape[2] != weights[1] || !count || !width || size_t(weights[1]) % banks ||
        count > 2147483647 || (width + 255) / 256 > 65535 ||
        futhark_shape_i64_1d(ctx, tokens)[0] != int64_t(count) ||
        futhark_shape_i64_1d(ctx, lengths)[0] != shape[0]) return 1;
    const CUdeviceptr raw = futhark_values_raw_f32_2d(ctx, weight_gradient);
    Context device;
    if (cuPointerGetAttribute(&device.ctx, CU_POINTER_ATTRIBUTE_CONTEXT, raw) != CUDA_SUCCESS ||
        cuCtxPushCurrent(device.ctx) != CUDA_SUCCESS) return 1;
    device.active = true;
    const auto stream = jaide_futhark_stream(ctx);
    const auto ids=reinterpret_cast<const int64_t *>(futhark_values_raw_i64_1d(ctx,tokens));
    const auto valid=reinterpret_cast<const int64_t *>(futhark_values_raw_i64_1d(ctx,lengths));
    const auto delta_raw=futhark_values_raw_f32_3d(ctx,delta);
    if(shape[0]<=65535 && width%4==0 && raw%alignof(float4)==0 && delta_raw%alignof(float4)==0){
        const dim3 grid(((sequence+scatter_tokens-1)/scatter_tokens)*banks,
                        (width+scatter_columns-1)/scatter_columns,shape[0]);
        scatter_embedding_vectors<<<grid,scatter_threads,0,stream>>>(ids,valid,
            reinterpret_cast<const float4 *>(delta_raw),reinterpret_cast<float4 *>(raw),
            sequence,width/4,size_t(weights[0])*banks,banks);
    }else{
        scatter_embedding_delta<<<dim3(count,(width+255)/256),256,0,stream>>>(ids,valid,
            reinterpret_cast<const float *>(delta_raw),reinterpret_cast<float *>(raw),
            sequence,width,size_t(weights[0])*banks,banks);
    }
    CHECK_GPU(cudaGetLastError());
    return 0;
}

extern "C" futhark_f16_3d *jaide_alloc_f16_3d(futhark_context *, int64_t, int64_t, int64_t);

namespace {
__global__ void gather_embeddings(const int64_t *ids, const int64_t *lengths, const half *weights,
                                  half *output, size_t sequence, size_t rows, size_t width,
                                  size_t banks) {
    const size_t occurrence = blockIdx.x;
    const size_t token = occurrence / banks;
    const int64_t row = ids[occurrence];
    const bool active = token % sequence < size_t(lengths[token / sequence]) &&
                        row >= 0 && size_t(row) < rows;
    constexpr size_t tile = 2048;
    const size_t first = size_t(blockIdx.y) * tile + threadIdx.x;
    const size_t end = min(width, (size_t(blockIdx.y) + 1) * tile);
    for (size_t column = first; column < end; column += blockDim.x) {
        output[occurrence * width + column] = active ? weights[size_t(row) * width + column] : __float2half(0.0f);
    }
}
}

extern "C" int jaide_embedding_forward(futhark_context *ctx, futhark_f16_3d **out,
                                        futhark_i64_1d *tokens, futhark_i64_1d *lengths,
                                        futhark_f16_2d *weights, int64_t sequence, bool contextual) {
    const int64_t batch = futhark_shape_i64_1d(ctx, lengths)[0];
    const auto shape = futhark_shape_f16_2d(ctx, weights);
    const int64_t banks = contextual ? 4 : 1;
    if (batch <= 0 || sequence <= 0 || batch > 2147483647 / sequence / banks ||
        shape[1] <= 0 || shape[1] % banks || (shape[1] / banks + 2047) / 2048 > 65535 ||
        futhark_shape_i64_1d(ctx, tokens)[0] != batch * sequence * banks) return 1;
    const CUdeviceptr raw = futhark_values_raw_f16_2d(ctx, weights);
    Context device;
    if (cuPointerGetAttribute(&device.ctx, CU_POINTER_ATTRIBUTE_CONTEXT, raw) != CUDA_SUCCESS ||
        cuCtxPushCurrent(device.ctx) != CUDA_SUCCESS) return 1;
    device.active = true;
    *out = jaide_alloc_f16_3d(ctx, batch, sequence, shape[1]);
    if (!*out) return 1;
    const size_t width = shape[1] / banks;
    gather_embeddings<<<dim3(batch * sequence * banks, (width + 2047) / 2048), 256, 0,
                        jaide_futhark_stream(ctx)>>>(
        reinterpret_cast<const int64_t *>(futhark_values_raw_i64_1d(ctx, tokens)),
        reinterpret_cast<const int64_t *>(futhark_values_raw_i64_1d(ctx, lengths)),
        reinterpret_cast<const half *>(raw), reinterpret_cast<half *>(futhark_values_raw_f16_3d(ctx, *out)),
        sequence, size_t(shape[0]) * banks, width, banks);
    CHECK_GPU(cudaGetLastError());
    return 0;
}

extern "C" int jaide_clear_embedding_gradient(futhark_context *ctx, futhark_f32_2d *gradient) {
    const auto shape = futhark_shape_f32_2d(ctx, gradient);
    const auto raw = futhark_values_raw_f32_2d(ctx, gradient);
    Context device;
    if (cuPointerGetAttribute(&device.ctx, CU_POINTER_ATTRIBUTE_CONTEXT, raw) != CUDA_SUCCESS ||
        cuCtxPushCurrent(device.ctx) != CUDA_SUCCESS) return 1;
    device.active = true;
    CHECK_GPU(cudaMemsetAsync(reinterpret_cast<void *>(raw), 0,
        size_t(shape[0]) * size_t(shape[1]) * sizeof(float), jaide_futhark_stream(ctx)));
    return 0;
}
