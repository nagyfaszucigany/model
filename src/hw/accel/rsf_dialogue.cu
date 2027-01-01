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
template<int width,bool reverse,bool interleaved=false>
__global__ void norm(const Record *r,float *x,BF *z,float *inv,const BF *dz,float *dx,int rows,int layer) {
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
            float v=l<=t && l<=r[t].position?x[(t-l)*(interleaved?D:width)+j]:0;
            values[i]=v; sum+=v*v;
        }
    }
    sum=add(sum)/width;
    float s=reverse?inv[t]:rsqrtf(sum+1.e-6f);
    if(!reverse && threadIdx.x==0)inv[t]=s;
    #pragma unroll
    for(int i=0;i<size;++i) {
        int j=threadIdx.x+BS*i, a=t*width+j;
        if(!reverse) z[a]=BF(s*values[i]);
        else if(width==D) dx[a]=(float(dz[a])-sum*values[i])*s;
        else {
            int l=lag(j,layer);
            if(l<=t && l<=r[t].position)dx[(t-l)*(interleaved?D:H)+j]+=(float(dz[a])-sum*values[i])*s;
        }
    }
}
__global__ void dilate(const float *x,const BF *s,const BF *bias,float *u,float *gate){
    int i=blockIdx.x*blockDim.x+threadIdx.x,row=i/H,j=i%H;
    float g=tanhf(float(s[i])+float(bias[j]));
    if(gate)gate[i]=g;
    u[i]=x[row*D+j]*expf(S*g);
}
__global__ void dilate_back(const float *u,const float *gate,const float *du,float *dx,BF *ds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/H,j=i%H;
    float g=gate[i];
    ds[i]=BF(du[i]*u[i]*S*(1-g*g));
    dx[row*D+j]=du[i]*expf(S*g);
}
__global__ void undo_translation(float *b,const BF *translation,const BF *bias) {
    int i=blockIdx.x*BS+threadIdx.x;
    b[i]-=T*(float(translation[i])+float(bias[i%H]));
}
__global__ void undo_scale(float *x,const float *u,const float *b,const BF *scale,const BF *bias,float *gate){
    int i=blockIdx.x*BS+threadIdx.x,j=i%H,t=i/H;
    float g=tanhf(float(scale[i])+float(bias[j]));
    gate[i]=g;
    x[t*D+j]=u[i]*expf(-S*g);
    x[t*D+H+j]=b[i];
}
template<bool reverse,bool interleaved=false>
__global__ void oftb(const float *b,float *u,const BF *translation,const BF *bias,float *x,float *db,BF *dt) {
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
            float a=u[i], v=b[interleaved?t*D+j:i]+T*(float(translation[i])+float(bias[j]));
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
            float grad=(v1-a)*c;
            db[interleaved?t*D+j:i]=grad;
            if(dt)dt[i]=BF(grad*T);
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
__global__ void inverse_error(const Record *r,const BF *table,const float *recovered,float *error,int count){
    float sum=0.f,energy=0.f;
    for(int i=blockIdx.x*BS+threadIdx.x;i<count;i+=gridDim.x*BS){
        int row=i/D,j=i%D,k=j/(D/4);
        float expected=float(table[r[row].ids[0]*D+j]);
        if(k)expected+=0.35f*float(table[r[row].ids[k]*D+j]);
        float delta=expected-recovered[i];
        sum+=delta*delta;
        energy+=expected*expected;
    }
    sum=add(sum);
    energy=add(energy);
    if(!threadIdx.x){
        atomicAdd(error,sum);
        atomicAdd(error+1,energy);
    }
}
__global__ void grad_norm(const float *g,float *total) {
    float norm=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<N;i+=blockDim.x*gridDim.x)norm+=g[i]*g[i];
    norm=add(norm);
#ifdef JAIDE_GRADIENT_CHECK
    if(!threadIdx.x)atomicAdd(total,norm);
#else
    if(!threadIdx.x)total[blockIdx.x]=sqrtf(norm);
#endif
}
constexpr int cross_count=(N-2*E)/2;
constexpr int partial_count=8192;
#ifdef JAIDE_GRADIENT_CHECK
__global__ void optimize(float *w,BF *b,const float *g,float *m,float *f,float rate,float mc,float fc,float clip){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    float v=g[i]*clip;
    float mom=0.9f*m[i]+0.1f*v;
    float fisher=0.98f*f[i]+0.02f*v*v;
    m[i]=mom;f[i]=fisher;
    float lr=i<E?rate*10.f:rate;
    float step=(mom*mc)/(sqrtf(fisher*fc)+1.e-8f);
    float a=w[i]*(1.f-rate*0.05f)-lr*step;
    w[i]=a; b[i]=BF(a);
}
#include "../../tests/dense_fp8.cuh"
#else
#include "dense_sfd.cuh"
#endif
struct Model {
    int cap;
    bool training;
#ifdef JAIDE_GRADIENT_CHECK
    unique_ptr<Fp8Gemm> fp8;
    bool reference=false;
    int slots() const { return reference?L:1; }
#else
    unique_ptr<SfdEngine> sfd;
    static constexpr int slots() { return 1; }
#endif
    int states() const { return slots()==1?1:L+1; }
    cublasHandle_t handle;
    Buffer<float> w,g,m,f,x,u,gate,inv,dx,du,b,total;
    Buffer<BF> weights,z,dz,aux,output,final_z;
    Buffer<Stats> stats;
    Buffer<Record> records;
    Buffer<int> best;
    Model(int batch,bool train
#ifdef JAIDE_GRADIENT_CHECK
          ,bool baseline=false
#endif
    ):cap(batch),training(train),
#ifdef JAIDE_GRADIENT_CHECK
        reference(baseline),
#endif
        w(train?N:0),g(train?N:0),m(train?N:0),f(train?N:0),
        x(size_t(batch)*D*states()),u(size_t(batch)*H*slots()),
        gate(train?size_t(batch)*H*slots():0),inv(batch*(2*slots()+1)),
        dx(train?batch*D:0),du(train?batch*H:0),b(train?batch*H:0),total(train?partial_count+2:0),weights(N),
        z(size_t(batch)*H*2*slots()),dz(train?max(batch*D,((batch+127)/128*128)*H):0),aux(((batch+127)/128*128)*H),output(batch*V),
        final_z(batch*D),stats(1),records(batch),best(batch) {
#ifndef JAIDE_GRADIENT_CHECK
        if(train)sfd=make_unique<SfdEngine>();
#endif
        BLAS(cublasCreate(&handle));
    }
#ifdef JAIDE_GRADIENT_CHECK
    void enable_fp8(){fp8=make_unique<Fp8Gemm>((cap+127)/128*128);}
#endif
    ~Model(){cublasDestroy(handle);}
    void start(){
        init<<<(N+BS-1)/BS,BS>>>(w,weights,m,f,42);
        GPU(cudaDeviceSynchronize());
    }
    void linear(BF *input,BF *matrix,BF *out,int n,int k,int o) {
#ifdef JAIDE_GRADIENT_CHECK
        if(fp8 && o==H && k==H){fp8->multiply(matrix,input,out,n,0);return;}
#endif
        float a=1,beta=0;
        BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,o,n,k,&a,matrix,CUDA_R_16BF,k,
            input,CUDA_R_16BF,k,&beta,out,CUDA_R_16BF,o,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void backward(BF *input,BF *dy,int offset,int n,int k,int o) {
        float a=1,beta=0;
#ifdef JAIDE_GRADIENT_CHECK
        if(fp8 && o==H && k==H){
            fp8->multiply(weights.p+offset,dy,dz.p,n,1);
            fp8->multiply(input,dy,g.p+offset,n,2);
        } else
#endif
        {
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,k,n,o,&a,weights.p+offset,CUDA_R_16BF,k,
                dy,CUDA_R_16BF,o,&beta,dz.p,CUDA_R_16BF,k,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,k,o,n,&a,input,CUDA_R_16BF,k,
                dy,CUDA_R_16BF,o,&beta,g.p+offset,CUDA_R_32F,k,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if(o==H) {
            GPU(cudaMemsetAsync(g.p+offset+P,0,H*sizeof(float)));
            bias_grad<<<dim3(H/BS,32),BS>>>(dy,g.p+offset+P,n);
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
            int slot=l%slots();
            float *cur=x.p+2*(l%states())*h,*next=x.p+2*((l+1)%states())*h;
            float *a=u.p+slot*h,*iv=inv.p+2*slot*n;
            BF *key=z.p+2*slot*h;
            norm<H,false,true><<<n,BS>>>(records,cur+H,key,iv,nullptr,nullptr,n,l);
            linear(key,weights.p+offset,aux,n,H,H);
            dilate<<<blocks,BS>>>(cur,aux,weights.p+offset+P,a,slots()>1?gate.p+slot*h:nullptr);
            norm<H,false><<<n,BS>>>(records,a,key+h,iv+n,nullptr,nullptr,n,l);
            linear(key+h,weights.p+offset+M,aux,n,H,H);
            oftb<false,true><<<n,BS>>>(cur+H,a,aux,weights.p+offset+M+P,next,nullptr,nullptr);
        }
        norm<D,false><<<n,BS>>>(records,x.p+2*(L%states())*h,final_z,inv.p+2*slots()*n,nullptr,nullptr,n,0);
        linear(final_z,weights.p+E,output,n,D,V);
        GPU(cudaGetLastError());
    }
    void reconstruct(int n,int l,float *state,float *previous) {
        size_t h=size_t(n)*H;
        int offset=2*E+2*l*M;
        oftb<true><<<n,BS>>>(nullptr,u,nullptr,nullptr,state,b,nullptr);
        norm<H,false><<<n,BS>>>(records,u,z.p+h,inv.p+n,nullptr,nullptr,n,l);
        linear(z.p+h,weights.p+offset+M,aux,n,H,H);
        undo_translation<<<h/BS,BS>>>(b,aux,weights.p+offset+M+P);
        norm<H,false><<<n,BS>>>(records,b,z,inv,nullptr,nullptr,n,l);
        linear(z,weights.p+offset,aux,n,H,H);
        undo_scale<<<h/BS,BS>>>(previous,u,b,aux,weights.p+offset+P,gate);
    }
    Stats batch(const Record *src,int n,int step,float lr,int *pred=nullptr,float *losses=nullptr) {
        if(!training && !pred)throw runtime_error("training buffers unavailable");
        forward(src,n);
        GPU(cudaMemsetAsync(stats.p,0,sizeof(Stats)));
        if(pred) GPU(cudaMemsetAsync(best.p,0x7f,n*sizeof(int)));
        objective<<<n,512>>>(records,output,stats,n,best,pred!=nullptr,losses);
        if(!pred) {
            const size_t h=size_t(n)*H;
            const int blocks=int(h)/BS;
            backward(final_z,output,E,n,D,V);
            norm<D,true><<<n,BS>>>(records,nullptr,final_z,inv.p+2*slots()*n,dz,dx,n,0);
            for(int l=L-1;l>=0;l--) {
                int offset=2*E+2*l*M;
                const int slot=l%slots();
                if(slots()==1)reconstruct(n,l,x.p,x.p);
                float *iv=inv.p+2*slot*n;
                BF *key=z.p+2*slot*h;
                oftb<true,true><<<n,BS>>>(nullptr,du,nullptr,nullptr,dx,dx.p+H,aux);
                backward(key+h,aux,offset+M,n,H,H);
                norm<H,true><<<n,BS>>>(records,nullptr,key+h,iv+n,dz,du,n,l);
                dilate_back<<<blocks,BS>>>(u.p+slot*h,gate.p+slot*h,du,dx,aux);
                backward(key,aux,offset,n,H,H);
                norm<H,true,true><<<n,BS>>>(records,nullptr,key,iv,dz,dx.p+H,n,l);
            }
            GPU(cudaMemsetAsync(g.p,0,E*sizeof(float)));
            embed<true><<<n*D/BS,BS>>>(records,nullptr,dx,g);
            bool inspect=step<=5 || step%50==0 || last_error==0;
            if(inspect){
                GPU(cudaMemsetAsync(total.p+partial_count,0,2*sizeof(float)));
                inverse_error<<<partial_count,BS>>>(records,weights,x,total.p+partial_count,n*D);
                float metrics[2];
                GPU(cudaMemcpy(metrics,total.p+partial_count,sizeof(metrics),cudaMemcpyDeviceToHost));
                last_error=sqrtf(metrics[0]/metrics[1]);
                if(!isfinite(last_error))throw runtime_error("invalid reconstruction");
            }
#ifdef JAIDE_GRADIENT_CHECK
            GPU(cudaMemsetAsync(total.p,0,sizeof(float)));
            grad_norm<<<partial_count,BS>>>(g,total);
            float norm2;
            GPU(cudaMemcpy(&norm2,total.p,sizeof(float),cudaMemcpyDeviceToHost));
            if(!isfinite(norm2) || norm2<=0) throw runtime_error("invalid gradient norm");
            last_norm=sqrtf(norm2);
            if(lr>0)optimize<<<(N+BS-1)/BS,BS>>>(w,weights,g,m,f,lr,1.f/(1.f-powf(.9f,step)),1.f/(1.f-powf(.98f,step)),min(1.f,1.f/last_norm));
#else
            grad_norm<<<partial_count,BS>>>(g,total);
            last_norm=sfd->step(total,w,g,m,f,weights,lr,step);
#endif
        } else GPU(cudaMemcpy(pred,best.p,n*sizeof(int),cudaMemcpyDeviceToHost));
        Stats result;
        GPU(cudaMemcpy(&result,stats.p,sizeof(result),cudaMemcpyDeviceToHost));
        if(!isfinite(result.loss))throw runtime_error("nonfinite cross entropy");
        return result;
    }
    float last_norm=0,last_error=0;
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
        size_t bytes=sizeof(Header)+size_t(N)*(packed?sizeof(BF):3*sizeof(float));
        bool block=memcmp(header.magic,"JAIDES01",8)==0;
        if(block)bytes+=size_t(cross_count)*sizeof(float);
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
        if(save){
#ifndef JAIDE_GRADIENT_CHECK
            memcpy(header.magic,"JAIDES01",8);
#endif
            file.write((char*)&header,sizeof(Header));
        }else file.read((char*)&header,sizeof(Header));
        bool block=memcmp(header.magic,"JAIDES01",8)==0;
        if(!save){
            size_t bytes=sizeof(Header)+(3ull*N+(block?cross_count:0))*sizeof(float);
            if((!block && memcmp(header.magic,"JAIDED01",8)!=0) || header.width!=D ||
               header.layers!=L || header.vocab!=V || header.parameters!=N || filesystem::file_size(path)!=bytes)
                throw runtime_error("incompatible dense checkpoint");
        }
        vector<float> host(1<<24);
        auto transfer=[&](float *param,size_t count){
            for(size_t i=0;i<count;i+=host.size()){
                size_t bytes=min(count-i,host.size())*sizeof(float);
                if(save){
                    GPU(cudaMemcpy(host.data(),param+i,bytes,cudaMemcpyDeviceToHost));
                    file.write((char*)host.data(),bytes);
                } else {
                    file.read((char*)host.data(),bytes);
                    GPU(cudaMemcpy(param+i,host.data(),bytes,cudaMemcpyHostToDevice));
                }
            }
        };
        for(float *param:{w.p,m.p,f.p})transfer(param,N);
#ifndef JAIDE_GRADIENT_CHECK
        if(block)transfer(sfd->cross,cross_count);
        else GPU(cudaMemset(sfd->cross.p,0,size_t(cross_count)*sizeof(float)));
#endif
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
    if(batch<1 || batch>65536)throw runtime_error("invalid batch");
    const bool adapt=mode=="adapt";
    Model net(batch,mode=="train" || mode=="resume" || adapt);
    Model::Header h;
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
    auto data=dataset(argv[4]), test=dataset(argv[5]);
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
#ifndef JAIDE_GRADIENT_CHECK
    cout<<"optimizer=SFD block_pairs="<<cross_count<<" gradient_norm=Zig.Tensor backend=Futhark.CUDA activation_slots=1"<<endl;
#endif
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
            cout<<"step="<<h.step<<" tokens="<<h.position<<" fraction="<<double(h.position)/h.tokens<<" loss="<<sum/tokens<<" answer_nll="<<nll/max(1.,answers)<<" answer_top1="<<hits/max(1.,answers)<<" grad_norm="<<net.last_norm<<" last_input_rel_l2="<<net.last_error<<" lr="<<lr<<" tok_s="<<long(tokens/dt)<<" seconds="<<elapsed(start)<<endl;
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
