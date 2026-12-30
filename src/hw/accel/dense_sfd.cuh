#pragma once
#include "sfd.h"
#include <memory>

struct SfdControl {
    float norm,scale,beta,gamma,damping,epsilon,trust,floor;
};
extern "C" {
    void *dense_tensor_create(size_t);
    float *dense_tensor_data(void *);
    int dense_sfd_control(const void *,SfdControl *);
    void dense_tensor_destroy(void *);
}
struct SfdEngine {
    using Array=futhark_f32_1d;
    using Triple=futhark_opaque_tup3_arr1d_f32_arr1d_f32_arr1d_f32;
    using Quad=futhark_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32;
    unique_ptr<void,decltype(&dense_tensor_destroy)> partials{dense_tensor_create(partial_count),dense_tensor_destroy};
    unique_ptr<futhark_context_config,decltype(&futhark_context_config_free)> cfg{futhark_context_config_new(),futhark_context_config_free};
    unique_ptr<futhark_context,decltype(&futhark_context_free)> context{nullptr,futhark_context_free};
    Buffer<float> cross{cross_count};
    SfdEngine(){
        if(!cfg || !partials)throw bad_alloc();
        futhark_context_config_set_use_primary_context(cfg.get(),1);
        context.reset(futhark_context_new(cfg.get()));
        if(!context)throw runtime_error("Futhark context creation failed");
        check(futhark_context_sync(context.get()));
        GPU(cudaMemset(cross.p,0,cross_count*sizeof(float)));
    }
    void check(int status){
        if(!status)return;
        char *message=futhark_context_get_error(context.get());
        string error=message?message:"Futhark SFD update failed";
        free(message);
        throw runtime_error(error);
    }
    void update(float *w,float *grad,float *mom,float *diag,float *off,int count,
                float rate,int step,const SfdControl &p){
        auto ctx=context.get();
        struct Arrays {
            futhark_context *ctx;
            Array *values[9]{};
            Triple *diagonal=nullptr;
            Quad *blocks=nullptr;
            ~Arrays(){
                for(auto v:values)if(v)futhark_free_f32_1d(ctx,v);
                if(diagonal)futhark_free_opaque_tup3_arr1d_f32_arr1d_f32_arr1d_f32(ctx,diagonal);
                if(blocks)futhark_free_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32(ctx,blocks);
            }
        } arrays{ctx};
        auto v=arrays.values;
        float *input[]={w,grad,mom,diag,off};
        for(int i=0;i<(off?5:4);i++){
            v[i]=futhark_new_raw_f32_1d(ctx,reinterpret_cast<CUdeviceptr>(input[i]),i==4?count/2:count);
            if(!v[i])throw bad_alloc();
        }
        if(off){
            check(futhark_entry_dense_blocks(ctx,&arrays.blocks,v[0],v[1],v[2],v[3],v[4],
                rate,p.beta,p.gamma,step,p.damping,p.trust,p.floor,p.scale));
            check(futhark_project_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_0(ctx,&v[5],arrays.blocks));
            check(futhark_project_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_1(ctx,&v[6],arrays.blocks));
            check(futhark_project_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_2(ctx,&v[7],arrays.blocks));
            check(futhark_project_opaque_tup4_arr1d_f32_arr1d_f32_arr1d_f32_arr1d_f32_3(ctx,&v[8],arrays.blocks));
        }else{
            check(futhark_entry_dense_diagonal(ctx,&arrays.diagonal,v[0],v[1],v[2],v[3],
                rate,p.beta,p.gamma,step,p.epsilon,p.trust,p.floor,p.scale));
            check(futhark_project_opaque_tup3_arr1d_f32_arr1d_f32_arr1d_f32_0(ctx,&v[5],arrays.diagonal));
            check(futhark_project_opaque_tup3_arr1d_f32_arr1d_f32_arr1d_f32_1(ctx,&v[6],arrays.diagonal));
            check(futhark_project_opaque_tup3_arr1d_f32_arr1d_f32_arr1d_f32_2(ctx,&v[7],arrays.diagonal));
        }
        check(futhark_context_sync(ctx));
        float *output[]={w,mom,diag,off};
        for(int i=0;i<(off?4:3);i++){
            size_t length=i==3?count/2:count;
            if(size_t(futhark_shape_f32_1d(ctx,v[5+i])[0])!=length)throw runtime_error("SFD shape mismatch");
            auto ptr=reinterpret_cast<float*>(futhark_values_raw_f32_1d(ctx,v[5+i]));
            GPU(cudaMemcpyAsync(output[i],ptr,length*sizeof(float),cudaMemcpyDeviceToDevice));
        }
        GPU(cudaStreamSynchronize(nullptr));
    }
    float step(float *partial,float *w,float *g,float *mom,float *diag,BF *weights,float rate,int index){
        GPU(cudaMemcpy(dense_tensor_data(partials.get()),partial,partial_count*sizeof(float),cudaMemcpyDeviceToHost));
        SfdControl p{};
        if(dense_sfd_control(partials.get(),&p))throw runtime_error("invalid Zig Tensor gradient norm");
        if(rate>0){
            update(w,g,mom,diag,nullptr,E,rate*10,index,p);
            update(w+E,g+E,mom+E,diag+E,nullptr,E,rate,index,p);
            for(int i=2*E;i<N;i+=8*M){
                update(w+i,g+i,mom+i,diag+i,cross.p+(i-2*E)/2,min(8*M,N-i),rate*8.f*sqrtf(p.damping),index,p);
            }
            castw<<<(N+BS-1)/BS,BS>>>(w,weights,N);
            GPU(cudaGetLastError());
        }
        return p.norm;
    }
};
