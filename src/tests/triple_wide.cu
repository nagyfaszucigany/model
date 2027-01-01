#include "../hw/accel/causal_wide.cu"
#include <vector>
#include <random>
#include <chrono>
#include <cstdlib>
using namespace std;
#define REQUIRE(x) do {if(!(x)){fprintf(stderr,"failed at %d\n",__LINE__);return 1;}}while(0)
#define PROJECT(k) futhark_project_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32_##k
int main(int argc,char **argv){
    auto cfg=futhark_context_config_new();
    REQUIRE(cfg);
    if(argc>1)futhark_context_config_set_cache_file(cfg,argv[1]);
    auto ctx=futhark_context_new(cfg);
    REQUIRE(ctx && !futhark_context_sync(ctx));
    mt19937 rng(481);
    normal_distribution<float> dist;
    auto create=[&](int a,int b,int c,float stddev){
        vector<half> v(size_t(a)*b*c);
        for(auto &x:v)x=__float2half(dist(rng)*stddev);
        return futhark_new_f16_3d(ctx,reinterpret_cast<uint16_t*>(v.data()),a,b,c);
    };
    constexpr int L=24;
    auto s=create(L,H,2,.003),t=create(L,H,2,.003);
    for(int batch:{2,4,16}){
        int seq=batch==2?32:512;
        auto x=create(batch,seq,D,.00577),y=create(batch,seq,D,.00577);
        vector<int64_t> lens(batch,seq);
        lens[0]-=13;
        auto lengths=futhark_new_i64_1d(ctx,lens.data(),batch);
        vector<float> ref[3];
        float metrics[3]={};
        for(int iter=batch==2?-1:0;iter<4;iter++){
            Result *out=nullptr;
            auto fn=iter<0?futhark_entry_rsf_train_prediction:reinterpret_cast<decltype(&futhark_entry_rsf_train_prediction)>(jaide_triple_wide);
            auto start=chrono::steady_clock::now();
            REQUIRE(!fn(ctx,&out,y,x,lengths,s,t,true,.75f,-5.f,5.f,.3f,.7f,.01f,true,1,D,15));
            REQUIRE(!futhark_context_sync(ctx));
            double sec=chrono::duration<double>(chrono::steady_clock::now()-start).count();
            printf("batch=%d iteration=%d seconds=%g kernel_tokens_s=%g\n",batch,iter,sec,(batch*seq-13)/sec);
            fflush(stdout);
            if(batch==2 && iter<=0){
                futhark_f32_3d *v[3];
                float values[3];
                REQUIRE(!PROJECT(0)(ctx,v,out)&&!PROJECT(1)(ctx,v+1,out)&&!PROJECT(2)(ctx,v+2,out));
                REQUIRE(!PROJECT(3)(ctx,values,out)&&!PROJECT(4)(ctx,values+1,out)&&!PROJECT(5)(ctx,values+2,out));
                for(int i=0;i<3;i++){
                    vector<float> a((i==2?batch*seq:L)*D);
                    REQUIRE(!futhark_values_f32_3d(ctx,v[i],a.data())&&!futhark_context_sync(ctx));
                    if(iter<0){ref[i]=a;metrics[i]=values[i];}
                    else{
                        double err=0,norm=0;
                        for(size_t j=0;j<a.size();j++){
                            double d=double(a[j])-ref[i][j];
                            err+=d*d;
                            norm+=double(ref[i][j])*ref[i][j];
                        }
                        printf("output=%d relative_grad=%g reference=%g measured=%g\n",i,sqrt(err/norm),metrics[i],values[i]);
                        fflush(stdout);
                        REQUIRE(sqrt(err/norm)<0.001 && fabs(values[i]-metrics[i])<1.e-5*(1+fabs(metrics[i])));
                    }
                    futhark_free_f32_3d(ctx,v[i]);
                }
            }
            futhark_free_opaque_tup6_arr3d_f32_arr3d_f32_arr3d_f32_f32_f32_f32(ctx,out);
        }
        futhark_free_i64_1d(ctx,lengths);
        futhark_free_f16_3d(ctx,x);
        futhark_free_f16_3d(ctx,y);
    }
    futhark_free_f16_3d(ctx,s);
    futhark_free_f16_3d(ctx,t);
    futhark_context_free(ctx);
    futhark_context_config_free(cfg);
}
