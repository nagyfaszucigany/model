#define JAIDE_GRADIENT_CHECK
#define main trainer_main
#include "../hw/accel/rsf_dialogue.cu"
#undef main

__global__ void compare_vectors(const float *a,const float *b,int n,float *result){
    float aa=0,bb=0,ab=0,err=0;
    for(int i=blockIdx.x*BS+threadIdx.x;i<n;i+=gridDim.x*BS){
        float x=a[i],y=b[i];
        aa+=x*x;
        bb+=y*y;
        ab+=x*y;
        err+=(x-y)*(x-y);
    }
    float sums[]={add(aa),add(bb),add(ab),add(err)};
    if(!threadIdx.x)for(int i=0;i<4;i++)atomicAdd(result+i,sums[i]);
}
double compare(const char *label,const float *a,const float *b,int n){
    Buffer<float> output(4);
    GPU(cudaMemset(output.p,0,4*sizeof(float)));
    compare_vectors<<<8192,BS>>>(a,b,n,output);
    float h[4];
    GPU(cudaMemcpy(h,output.p,sizeof(h),cudaMemcpyDeviceToHost));
    double rel=sqrt(double(h[3])/h[0]);
    double cosine=h[2]/sqrt(double(h[0])*h[1]);
    cout<<label<<" relative_l2="<<rel<<" cosine="<<cosine<<endl;
    if(!isfinite(rel)||!isfinite(cosine))throw runtime_error("invalid comparison");
    return rel;
}
size_t free_bytes(){
    size_t available,capacity;
    GPU(cudaMemGetInfo(&available,&capacity));
    return available;
}
int main(int argc,char **argv)try{
    if(argc!=3)throw runtime_error("expected checkpoint and dataset");
    auto data=dataset(argv[2]);
    Model::Header header;
    cout.precision(9);
    GPU(cudaFree(nullptr));
    for(bool use_fp8:{false,true}){
        cout<<"fp8="<<use_fp8<<endl;
        int n;
        size_t initial=free_bytes();
        Model old(16384,true,true);
        size_t baseline=free_bytes();
        Model current(16384,true);
        if(use_fp8)current.enable_fp8();
        size_t final_bytes=free_bytes();
        if(final_bytes>=baseline || baseline-final_bytes>=initial-baseline)throw runtime_error("activation memory regression");
        cout<<"reference_bytes="<<initial-baseline<<" reversible_bytes="<<baseline-final_bytes<<endl;
        old.checkpoint(argv[1],header,false);
        GPU(cudaMemcpy(current.weights.p,old.weights.p,size_t(N)*sizeof(BF),cudaMemcpyDeviceToDevice));
        GPU(cudaMemcpy(current.w.p,old.w.p,size_t(N)*sizeof(float),cudaMemcpyDeviceToDevice));
        size_t pos=0;
        for(int batch=0;batch<3;batch++){
            n=batch_size(data,pos,16384);
            auto ref=old.batch(data.data()+pos,n,header.step+1,0);
            auto rev=current.batch(data.data()+pos,n,header.step+1,0);
            cout<<"positions="<<n<<" reference_loss="<<ref.loss/n<<" reversible_loss="<<rev.loss/n<<endl;
            double input=compare("input",old.x,current.x,n*D);
            double grad=compare("gradient",old.g,current.g,N);
            double emb=compare("embedding",old.g,current.g,E);
            double rsf=compare("rsf",old.g.p+2*E,current.g.p+2*E,N-2*E);
            if(!use_fp8 && (abs(ref.loss-rev.loss)/n>1.e-4 || input>0.025 || grad>0.01 || emb>0.01 || rsf>0.02))
                throw runtime_error("BF16 reversible regression");
            pos+=n;
        }
    }
    for(bool use_fp8:{true,false})for(int cap:{16384,32768,65536}){
        cout<<"fp8="<<use_fp8<<endl;
        auto start_memory=free_bytes();
        Model net(cap,true);
        if(use_fp8)net.enable_fp8();
        auto used=start_memory-free_bytes();
        net.checkpoint(argv[1],header,false);
        size_t pos=0;
        for(int i=0;i<2;++i){
            int n=batch_size(data,pos,cap);
            net.batch(data.data()+pos,n,++header.step,1.8e-5f);
            pos+=n;
        }
        GPU(cudaDeviceSynchronize());
        auto start=Clock::now();
        size_t tokens=0;
        for(int i=0;i<12;i++){
            int n=batch_size(data,pos,cap);
            net.batch(data.data()+pos,n,++header.step,1.8e-5f);
            pos+=n;
            tokens+=n;
            if(data.size()-pos<size_t(cap))pos=0;
        }
        GPU(cudaDeviceSynchronize());
        double dt=elapsed(start);
        cout<<"capacity="<<cap<<" model_bytes="<<used<<" tokens="<<tokens<<" seconds="<<dt<<" tokens_s="<<tokens/dt<<endl;
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
