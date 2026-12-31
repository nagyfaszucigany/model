namespace triple {
constexpr int T=1024, R=H/T;
struct Vec { float x[R]; };
__device__ __forceinline__ int trans(int j) {
    return (j&0x21f)|((j&480)<<5)|((j&15360)>>5);
}
template<int size>
__device__ __forceinline__ void local(Vec &v) {
    #pragma unroll
    for(int mask=1;mask<size;mask*=2){
        #pragma unroll
        for(int i=0;i<R;i++)if(!(i&mask)){
            float a=v.x[i], b=v.x[i+mask];
            v.x[i]=a+b; v.x[i+mask]=a-b;
        }
    }
}
template<bool second>
__device__ __forceinline__ void hadamard(Vec &v,float *tmp) {
    local<16>(v);
    #pragma unroll
    for(int m=1;m<=16;m*=2) {
        #pragma unroll
        for(int i=0;i<R;i++){
            float a=v.x[i], b=__shfl_xor_sync(0xffffffff,a,m);
            v.x[i]=fmaf(((threadIdx.x&m)?-1.f:1.f),a,b);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<R;i++)tmp[threadIdx.x+i*T]=v.x[i];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<R;i++){
        int j=trans(threadIdx.x+i*T);
        float a=tmp[j], b=tmp[j^512];
        v.x[i]=b+((j&512)?-a:a);
    }
    local<16>(v);
    #pragma unroll
    for(int i=0;i<R;i++)v.x[i]*=second?-1.f/128:1.f/128;
}
__device__ __forceinline__ float exponent(float2 w,float x,float lo,float hi,float &pre) {
    pre=fmaf(w.x,x,w.y);
    return __expf(fminf(hi,fmaxf(lo,pre)));
}
template<bool inv>
__global__ __launch_bounds__(T) void flow(const half *start,const int *index,float *end,
                      const half2 *ws,const half2 *wt,int layers,float lo,float hi,double *total) {
    extern __shared__ float tmp[];
    Vec a,b;
    int base=index[blockIdx.x]*D;
    #pragma unroll
    for(int i=0;i<R;i++){
        int j=threadIdx.x+i*T;
        a.x[i]=__half2float(start[base+j]);
        b.x[i]=__half2float(start[base+j+H]);
    }
    double ld=0;
    for(int k=0;k<layers;++k){
        int l=inv?layers-1-k:k;
        if(inv){hadamard<false>(a,tmp);hadamard<true>(b,tmp);}
        #pragma unroll
        for(int i=0;i<R;++i) {
            int j=threadIdx.x+i*T;
            int ix=l*H+((l&1)?trans(j):j);
            float2 s=__half22float2(ws[ix]), t=__half22float2(wt[ix]);
            float pre;
            if(inv)b.x[i]-=fmaf(t.x,a.x[i],t.y);
            float e=exponent(s,b.x[i],lo,hi,pre);
            if(inv)a.x[i]*=__expf(-fminf(hi,fmaxf(lo,pre)));
            else{
                a.x[i]*=e;
                b.x[i]+=fmaf(t.x,a.x[i],t.y);
                ld+=fminf(hi,fmaxf(lo,pre));
            }
        }
        if(!inv){hadamard<false>(a,tmp);hadamard<true>(b,tmp);}
    }
    #pragma unroll
    for(int i=0;i<R;i++){
        int j=threadIdx.x+i*T;
        end[blockIdx.x*D+j]=a.x[i];
        end[blockIdx.x*D+j+H]=b.x[i];
    }
    if(!inv){
        double v=sum_block(ld);
        if(!threadIdx.x)atomicAdd(total,v);
    }
}
__global__ void reverse_loss(float *state,const half *x,const half *target,const int *index,
                   half *compact,float *dr,float *direct,int rows,float alpha,double *loss) {
    double sum=0;
    int r=blockIdx.x*D, base=index[blockIdx.x]*D;
    for(int j=threadIdx.x;j<D;j+=blockDim.x){
        double diff=double(state[r+j])-__half2float(x[base+j]);
        sum+=huber(diff);
        float g=float(2*double(alpha)*fmin(100.,fmax(-100.,diff))/(double(rows)*D));
        dr[r+j]=g;
        direct[base+j]=g;
        compact[r+j]=target[base+j];
    }
    sum=sum_block(sum);
    if(!threadIdx.x)atomicAdd(loss,sum/(double(rows)*D));
}
template<bool inv>
__global__ __launch_bounds__(T) void backward(const float *state,const float *grad,const int *index,
                    const half *orig,const half2 *ws,const half2 *wt,int layers,float lo,float hi,
                    float *gs,float *gt,float *dx,float vol,const double *total,int rows,int *bad){
    extern __shared__ float tmp[];
    float *sa=tmp+H,*sb=sa+H;
    int base=blockIdx.x*D;
    Vec c,d;
    #pragma unroll
    for(int i=0;i<R;i++){
        int j=threadIdx.x+i*T;
        sa[j]=state[base+j];sb[j]=state[base+j+H];
        c.x[i]=grad[base+j];d.x[i]=grad[base+j+H];
    }
    float shift=inv?0.f:float(-2.*vol*(*total)/(double(rows)*rows*layers*layers*H*H));
    for(int k=0;k<layers;k++){
        int l=inv?k:layers-1-k;
        if(!inv){hadamard<false>(c,tmp);hadamard<true>(d,tmp);}
        if(!inv && l!=0){
            Vec a;
            #pragma unroll
            for(int i=0;i<R;i++)a.x[i]=sa[threadIdx.x+i*T];
            hadamard<false>(a,tmp);
            #pragma unroll
            for(int i=0;i<R;i++)sa[threadIdx.x+i*T]=a.x[i];
            #pragma unroll
            for(int i=0;i<R;i++)a.x[i]=sb[threadIdx.x+i*T];
            hadamard<true>(a,tmp);
            #pragma unroll
            for(int i=0;i<R;i++)sb[threadIdx.x+i*T]=a.x[i];
        }
        #pragma unroll
        for(int i=0;i<R;i++){
            int j=threadIdx.x+i*T;
            int ix=l*H+((l&1)?trans(j):j);
            float2 s=__half22float2(ws[ix]),t=__half22float2(wt[ix]);
            float u=sa[j],x2=sb[j],pre;
            if(!inv && l==0){
                int r=index[blockIdx.x]*D+j;
                u=__half2float(orig[r]);x2=__half2float(orig[r+H]);
            }else if(!inv)x2-=fmaf(t.x,u,t.y);
            float e=exponent(s,x2,lo,hi,pre);
            float inverse=__expf(-fminf(hi,fmaxf(lo,pre)));
            float x1=inv||l==0?u:u*inverse;
            if(inv||l==0)u*=e;
            sa[j]=inv?u:x1;
            sb[j]=inv?x2+fmaf(t.x,u,t.y):x2;
            float a=c.x[i],b=d.x[i];
            float du=inv?a:fmaf(t.x,b,a);
            float ds=pre>lo&&pre<hi?(inv?-a*x1:du*u-shift):0;
            float dx2=fmaf(ds,s.x,b),dt=inv?-dx2:b;
            c.x[i]=inv?fmaf(-t.x,dx2,a*inverse):du*e;
            d.x[i]=dx2;
            atomicAdd(gs+2*ix,ds*x2);
            atomicAdd(gs+2*ix+1,ds);
            atomicAdd(gt+2*ix,dt*u);
            atomicAdd(gt+2*ix+1,dt);
        }
        if(inv && k+1<layers){
            hadamard<false>(c,tmp);hadamard<true>(d,tmp);
            Vec a;
            #pragma unroll
            for(int i=0;i<R;i++)a.x[i]=sa[threadIdx.x+i*T];
            hadamard<false>(a,tmp);
            #pragma unroll
            for(int i=0;i<R;i++)sa[threadIdx.x+i*T]=a.x[i];
            #pragma unroll
            for(int i=0;i<R;i++)a.x[i]=sb[threadIdx.x+i*T];
            hadamard<true>(a,tmp);
            #pragma unroll
            for(int i=0;i<R;i++)sb[threadIdx.x+i*T]=a.x[i];
        }
    }
    if(!inv){
        #pragma unroll
        for(int i=0;i<R;i++){
            int j=index[blockIdx.x]*D+threadIdx.x+i*T;
            dx[j]=checked(c.x[i]-dx[j],bad);
            dx[j+H]=checked(d.x[i]-dx[j+H],bad);
        }
    }
}
}
namespace triple {
__global__ void finish(float *s,float *t,int count,float factor,int *bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        s[i]=checked(s[i]*factor,bad);
        t[i]=checked(t[i]*factor,bad);
    }
}
int execute(const half *x,const half *y,const half2 *s,const half2 *t,const int *index,int rows,
            int layers,float lo,float hi,float alpha,float scale,float volume,float factor,
            float *gs,float *gt,float *dx,float *memory,double *metrics,int *bad) {
    size_t n=size_t(D)*rows;
    float *grad=memory+n;
    half *compact=reinterpret_cast<half*>(grad+n);
    CHECK_GPU(cudaMemsetAsync(metrics,0,64));
    CHECK_GPU(cudaFuncSetAttribute(flow<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*4));
    CHECK_GPU(cudaFuncSetAttribute(flow<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*4));
    CHECK_GPU(cudaFuncSetAttribute(backward<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*12));
    CHECK_GPU(cudaFuncSetAttribute(backward<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*12));
    flow<true><<<rows,T,H*4>>>(y,index,memory,s,t,layers,lo,hi,metrics+2);
    reverse_loss<<<rows,512>>>(memory,x,y,index,compact,grad,dx,rows,alpha,metrics+1);
    backward<true><<<rows,T,H*12>>>(memory,grad,index,y,s,t,layers,lo,hi,gs,gt,dx,volume,metrics+2,rows,bad);
    flow<false><<<rows,T,H*4>>>(x,index,memory,s,t,layers,lo,hi,metrics+2);
    objective<<<rows,512>>>(memory,compact,grad,rows,scale,metrics,bad);
    backward<false><<<rows,T,H*12>>>(memory,grad,index,x,s,t,layers,lo,hi,gs,gt,dx,volume,metrics+2,rows,bad);
    finish<<<layers*D/256,256>>>(gs,gt,layers*D,factor,bad);
    CHECK_GPU(cudaGetLastError());
    return 0;
}
}
extern "C" int jaide_triple_wide(futhark_context *ctx,Result **out,futhark_f16_3d *targets,
    futhark_f16_3d *inputs,futhark_i64_1d *lengths,futhark_f16_3d *s,futhark_f16_3d *t,
    bool mean,float factor,float lo,float hi,float alpha,float scale,float volume,
    bool diffusion,int64_t radix,int64_t block,int64_t stages){
    auto shape=futhark_shape_f16_3d(ctx,inputs);
    auto weights=futhark_shape_f16_3d(ctx,s);
    const int batch=shape[0],seq=shape[1],layers=weights[0];
    if(!mean||!diffusion||radix!=1||block!=D||stages!=15||shape[2]!=D||batch<=0||seq<=0||
       batch>128||seq>8192||batch*seq>65536||layers<2||layers%2||layers>1024||
       weights[1]!=H||weights[2]!=2||futhark_shape_i64_1d(ctx,lengths)[0]!=batch)return 1;
    for(int k=0;k<3;k++)if(shape[k]!=futhark_shape_f16_3d(ctx,targets)[k]||
        weights[k]!=futhark_shape_f16_3d(ctx,t)[k])return 1;
    int64_t lens[128];
    int ids[65536],rows=0;
    Array ds{ctx},dt{ctx},dx{ctx};
    if(futhark_values_i64_1d(ctx,lengths,lens)||
       futhark_entry_zeros_tensor_f32(ctx,&ds.value,layers,H,2)||
       futhark_entry_zeros_tensor_f32(ctx,&dt.value,layers,H,2)||
       futhark_entry_zeros_tensor_f32(ctx,&dx.value,batch,seq,D)||futhark_context_sync(ctx))return 1;
    for(int b=0;b<batch;b++){
        if(lens[b]<0||lens[b]>seq)return 1;
        for(int i=0;i<lens[b];i++)ids[rows++]=b*seq+i;
    }
    if(!rows)return 1;
    auto raw=futhark_values_raw_f16_3d(ctx,inputs);
    auto x=reinterpret_cast<const half*>(raw);
    auto y=reinterpret_cast<const half*>(futhark_values_raw_f16_3d(ctx,targets));
    auto ws=reinterpret_cast<const half2*>(futhark_values_raw_f16_3d(ctx,s));
    auto wt=reinterpret_cast<const half2*>(futhark_values_raw_f16_3d(ctx,t));
    float *gs=ds.raw(),*gt=dt.raw(),*delta=dx.raw();
    if(!x||!y||!ws||!wt||!gs||!gt||!delta)return 1;
    Context device;
    if(cuPointerGetAttribute(&device.ctx,CU_POINTER_ATTRIBUTE_CONTEXT,raw)!=CUDA_SUCCESS||
       cuCtxPushCurrent(device.ctx)!=CUDA_SUCCESS)return 1;
    device.active=true;
    size_t bytes=size_t(D)*rows*10;
    CHECK_GPU(cudaMallocAsync(&device.memory,bytes+64+rows*sizeof(int),0));
    auto metrics=reinterpret_cast<double*>(static_cast<char*>(device.memory)+bytes);
    auto bad=reinterpret_cast<int*>(metrics+3);
    auto index=reinterpret_cast<int*>(metrics+8);
    CHECK_GPU(cudaMemcpyAsync(index,ids,rows*sizeof(int),cudaMemcpyHostToDevice));
    if(triple::execute(x,y,ws,wt,index,rows,layers,lo,hi,alpha,scale,volume,factor,
        gs,gt,delta,static_cast<float*>(device.memory),metrics,bad))return 1;
    struct {double forward,reverse,ld;int error;} result;
    CHECK_GPU(cudaMemcpy(&result,metrics,sizeof(result),cudaMemcpyDeviceToHost));
    CHECK_GPU(cudaFreeAsync(device.memory,0));
    device.memory=nullptr;
    CHECK_GPU(cudaStreamSynchronize(0));
    double ld=result.ld/rows;
    double norm=ld/(layers*H);
    double loss=result.forward+alpha*result.reverse+volume*norm*norm;
    if(result.error||!std::isfinite(float(loss))||!std::isfinite(float(ld)))return 1;
    return futhark_new_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32(ctx,out,ds.value,dt.value,dx.value,
        float(loss),float(result.reverse),float(ld));
}
