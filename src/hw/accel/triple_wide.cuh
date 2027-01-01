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
__global__ __launch_bounds__(T) void flow(TargetRows start,const int *index,float *end,
                      const half2 *ws,const half2 *wt,int layers,float lo,float hi,double *total) {
    extern __shared__ float tmp[];
    Vec a,b;
    const half *input=start.row(index[blockIdx.x]);
    #pragma unroll
    for(int i=0;i<R;i++){
        int j=threadIdx.x+i*T;
        a.x[i]=__half2float(input[j]);
        b.x[i]=__half2float(input[j+H]);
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
__global__ void reverse_loss(float *state,const half *x,const int *index,
                   float *dr,float *direct,int rows,float alpha,double *loss) {
    double sum=0;
    int r=blockIdx.x*D, base=index[blockIdx.x]*D;
    for(int j=threadIdx.x;j<D;j+=blockDim.x){
        double diff=double(state[r+j])-__half2float(x[base+j]);
        sum+=huber(diff);
        float g=float(2*double(alpha)*fmin(100.,fmax(-100.,diff))/(double(rows)*D));
        dr[r+j]=g;
        direct[base+j]=g;
    }
    sum=sum_block(sum);
    if(!threadIdx.x)atomicAdd(loss,sum/(double(rows)*D));
}
template<bool inv>
__global__ __launch_bounds__(T) void backward(const float *state,const float *grad,const int *index,
                    TargetRows orig,const half2 *ws,const half2 *wt,int layers,float lo,float hi,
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
                const half *row=orig.row(index[blockIdx.x]);
                u=__half2float(row[j]);x2=__half2float(row[j+H]);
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
int execute(const half *x,TargetRows y,const half2 *s,const half2 *t,const int *index,int rows,
            int layers,float lo,float hi,float alpha,float scale,float volume,float factor,
            float *gs,float *gt,float *dx,float *memory,double *metrics,int *bad,cudaStream_t stream = nullptr) {
    size_t n=size_t(D)*rows;
    float *grad=memory+n;
    CHECK_GPU(cudaMemsetAsync(metrics,0,64,stream));
    flow<true><<<rows,T,H*4,stream>>>(y,index,memory,s,t,layers,lo,hi,metrics+2);
    reverse_loss<<<rows,512,0,stream>>>(memory,x,index,grad,dx,rows,alpha,metrics+1);
    backward<true><<<rows,T,H*12,stream>>>(memory,grad,index,y,s,t,layers,lo,hi,gs,gt,dx,volume,metrics+2,rows,bad);
    flow<false><<<rows,T,H*4,stream>>>({x,nullptr},index,memory,s,t,layers,lo,hi,metrics+2);
    objective<<<rows,512,0,stream>>>(memory,y,grad,rows,scale,metrics,bad,index,true);
    backward<false><<<rows,T,H*12,stream>>>(memory,grad,index,{x,nullptr},s,t,layers,lo,hi,gs,gt,dx,volume,metrics+2,rows,bad);
    finish<<<layers*D/256,256,0,stream>>>(gs,gt,layers*D,factor,bad);
    CHECK_GPU(cudaGetLastError());
    return 0;
}
}
namespace triple {
struct Metrics {
    double forward;
    double reverse;
    double logdet;
    int error;
};

constexpr size_t max_rows = 256 * 512;

struct Workspace {
    CUcontext context = nullptr;
    cudaStream_t stream = nullptr;
    void *memory = nullptr;
    void *metadata = nullptr;
    void *indices_host = nullptr;
    void *metrics_host = nullptr;
    size_t capacity = 0;
    bool configured = false;
};

int reserve(Workspace &workspace, CUcontext context, cudaStream_t stream, size_t bytes) {
    if (workspace.context && workspace.context != context) return 1;
    workspace.context = context;
    workspace.stream = stream;
    if (!workspace.configured) {
        CHECK_GPU(cudaFuncSetAttribute(flow<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*4));
        CHECK_GPU(cudaFuncSetAttribute(flow<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*4));
        CHECK_GPU(cudaFuncSetAttribute(backward<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*12));
        CHECK_GPU(cudaFuncSetAttribute(backward<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,H*12));
        workspace.configured = true;
    }
    if (!workspace.metadata) CHECK_GPU(cudaMalloc(&workspace.metadata, 64 + max_rows * (sizeof(int) + sizeof(uint32_t)) + 256 * sizeof(int64_t)));
    if (!workspace.indices_host) CHECK_GPU(cudaHostAlloc(&workspace.indices_host, max_rows * sizeof(int), cudaHostAllocDefault));
    if (!workspace.metrics_host) CHECK_GPU(cudaHostAlloc(&workspace.metrics_host, sizeof(Metrics), cudaHostAllocDefault));
    if (workspace.capacity < bytes) {
        if (workspace.memory) {
            CHECK_GPU(cudaFree(workspace.memory));
            workspace.memory = nullptr;
            workspace.capacity = 0;
        }
        CHECK_GPU(cudaMalloc(&workspace.memory, bytes));
        workspace.capacity = bytes;
    }
    return 0;
}

int prepare_targets(futhark_context *ctx,Workspace &workspace,futhark_f16_3d *materialized,
    futhark_f16_2d *weights,const uint32_t *ids,size_t count,TargetRows &target) {
    if(!weights) {
        target={reinterpret_cast<const half *>(futhark_values_raw_f16_3d(ctx,materialized)),nullptr};
        return 0;
    }
    auto target_ids=reinterpret_cast<uint32_t *>(static_cast<char *>(workspace.metadata)+64+
        max_rows*sizeof(int)+256*sizeof(int64_t));
    CHECK_GPU(cudaMemcpyAsync(target_ids,ids,count*sizeof(uint32_t),cudaMemcpyHostToDevice,workspace.stream));
    target={reinterpret_cast<const half *>(futhark_values_raw_f16_2d(ctx,weights)),target_ids};
    return 0;
}

}

extern "C" triple::Workspace *jaide_workspace_create() {
    void *storage=std::malloc(sizeof(triple::Workspace));
    return storage?new (storage) triple::Workspace:nullptr;
}

extern "C" void jaide_workspace_destroy(triple::Workspace *workspace) {
    if (!workspace) return;
    if (workspace->context && cuCtxPushCurrent(workspace->context) == CUDA_SUCCESS) {
        cudaStreamSynchronize(workspace->stream);
        if (workspace->memory) cudaFree(workspace->memory);
        if (workspace->metadata) cudaFree(workspace->metadata);
        CUcontext context;
        cuCtxPopCurrent(&context);
    }
    if (workspace->indices_host) cudaFreeHost(workspace->indices_host);
    if (workspace->metrics_host) cudaFreeHost(workspace->metrics_host);
    std::free(workspace);
}

extern "C" int jaide_triple_wide_ex(futhark_context *ctx,Result **out,futhark_f16_3d *targets,
    futhark_f16_2d *target_weights,const uint32_t *target_ids,
    futhark_f16_3d *inputs,const int64_t *lengths,futhark_f16_3d *s,futhark_f16_3d *t,
    float factor,float lo,float hi,float alpha,float scale,float volume,triple::Workspace *workspace) {
    auto shape=futhark_shape_f16_3d(ctx,inputs);
    auto weights=futhark_shape_f16_3d(ctx,s);
    const int batch=shape[0],seq=shape[1],layers=weights[0];
    const auto raw=futhark_values_raw_f16_3d(ctx,inputs);
    size_t rows=0;
    for(int b=0;b<batch;b++) rows+=lengths[b];
    if(!rows) return 1;
    Array ds{ctx},dt{ctx},dx{ctx};
    ds.value=jaide_alloc_f32_3d(ctx,layers,H,2);
    dt.value=jaide_alloc_f32_3d(ctx,layers,H,2);
    dx.value=jaide_alloc_f32_3d(ctx,batch,seq,D);
    if(!ds.value || !dt.value || !dx.value) return 1;
    auto stream=jaide_futhark_stream(ctx);
    Context device;
    if(cuPointerGetAttribute(&device.ctx,CU_POINTER_ATTRIBUTE_CONTEXT,raw)!=CUDA_SUCCESS||
       cuCtxPushCurrent(device.ctx)!=CUDA_SUCCESS)return 1;
    device.active=true;
    if(triple::reserve(*workspace,device.ctx,stream,rows*D*2*sizeof(float)))return 1;
    auto metadata=static_cast<char *>(workspace->metadata);
    auto metrics=reinterpret_cast<double *>(metadata);
    auto bad=reinterpret_cast<int *>(metrics+3);
    auto index=reinterpret_cast<int *>(metadata+64);
    auto ids=static_cast<int *>(workspace->indices_host);
    size_t i=0;
    for(int b=0;b<batch;b++)
        for(int p=0;p<lengths[b];p++)ids[i++]=b*seq+p;
    auto gs=ds.raw(),gt=dt.raw(),delta=dx.raw();
    const size_t gradient_bytes=size_t(layers)*D*sizeof(float);
    CHECK_GPU(cudaMemsetAsync(gs,0,gradient_bytes,stream));
    CHECK_GPU(cudaMemsetAsync(gt,0,gradient_bytes,stream));
    if(rows!=size_t(batch)*seq) {
        for(int b=0;b<batch;b++) {
            const size_t first=size_t(b)*seq+lengths[b];
            CHECK_GPU(cudaMemsetAsync(delta+first*D,0,size_t(seq-lengths[b])*D*sizeof(float),stream));
        }
    }
    CHECK_GPU(cudaMemcpyAsync(index,ids,rows*sizeof(int),cudaMemcpyHostToDevice,stream));
    TargetRows target{};
    if(triple::prepare_targets(ctx,*workspace,targets,target_weights,target_ids,size_t(batch)*seq,target))return 1;
    if(triple::execute(reinterpret_cast<const half *>(raw),target,
        reinterpret_cast<const half2 *>(futhark_values_raw_f16_3d(ctx,s)),
        reinterpret_cast<const half2 *>(futhark_values_raw_f16_3d(ctx,t)),index,rows,layers,
        lo,hi,alpha,scale,volume,factor,gs,gt,delta,static_cast<float *>(workspace->memory),
        metrics,bad,stream))return 1;
    auto result=static_cast<triple::Metrics *>(workspace->metrics_host);
    CHECK_GPU(cudaMemcpyAsync(result,metrics,sizeof(*result),cudaMemcpyDeviceToHost,stream));
    if(futhark_context_sync(ctx))return 1;
    const double ld=result->logdet/rows;
    const double norm=ld/(layers*H);
    const double loss=result->forward+alpha*result->reverse+volume*norm*norm;
    if(result->error || !std::isfinite(float(loss)) || !std::isfinite(float(ld)))return 1;
    return futhark_new_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32(ctx,out,ds.value,dt.value,dx.value,
        float(loss),float(result->reverse),float(ld));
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
    if(futhark_values_i64_1d(ctx,lengths,lens))return 1;
    for(int b=0;b<batch;b++)if(lens[b]<0||lens[b]>seq)return 1;
    auto workspace=jaide_workspace_create();
    if(!workspace)return 1;
    int status=jaide_triple_wide_ex(ctx,out,targets,nullptr,nullptr,inputs,lens,s,t,factor,lo,hi,alpha,scale,volume,workspace);
    jaide_workspace_destroy(workspace);
    return status;
}
