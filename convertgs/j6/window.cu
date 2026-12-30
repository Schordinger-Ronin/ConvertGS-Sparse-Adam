// Contrast-weighted, separable RGB window from the J6 calibration pass.
#include <cuda_runtime.h>

// Zero-padded normalized 11 x 11 Gaussian. No image gradients or per-hit lists are saved.
__device__ __constant__ float cwG[11]={0.001028380084f,0.007598758135f,0.036000772128f,0.109360689510f,0.213005537711f,0.266011724862f,0.213005537711f,0.109360689510f,0.036000772128f,0.007598758135f,0.001028380084f};

__global__ void horizontalMoments(int W, int H, const float* img,const float* target, float4* tmp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, n=W*H;
    if(i>=n)return;
    float p[3]={}, q[3]={}, sq=0.f;
    int x=i%W;
    #pragma unroll
    for(int k=0;k<11;++k) {
        if(unsigned(x+k-5)>=unsigned(W))continue;
        const int j=i+k-5;
        const float w=cwG[k];
        #pragma unroll
        for(int c=0;c<3;++c) {
            float a=img[c*n+j], b=target[c*n+j];
            p[c]+=w*a; q[c]+=w*b;
            sq+=w*(a*a+b*b);
        }
    }
    tmp[i]=make_float4(p[0],p[1],p[2],sq);
    tmp[i+n]=make_float4(q[0],q[1],q[2],0.f);
}

__global__ void verticalMoments(int W,int H,const float4* tmp,float4* trans,float weight,bool local) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, n=W*H;
    if(i>=n)return;
    float p[3]={},q[3]={},sq=0.f;
    int y=i/W;
    #pragma unroll
    for(int k=0;k<11;++k) {
        if(unsigned(y+k-5)>=unsigned(H))continue;
        const int j=i+(k-5)*W;
        float4 a=tmp[j], b=tmp[n+j];
        float w=cwG[k];
        p[0]+=w*a.x;p[1]+=w*a.y;p[2]+=w*a.z;sq+=w*a.w;
        q[0]+=w*b.x;q[1]+=w*b.y;q[2]+=w*b.z;
    }
    #pragma unroll
    for(int c=0;c<3;++c)sq-=p[c]*p[c]+q[c]*q[c];
    // The positive contrast floor is wider than in SSIM to limit the influence of quiet regions.
    float mass=weight*(.0096f/(.0096f+fmaxf(0.f,sq/3.f)));
    float mult=local?mass:0.f;
    trans[i]=make_float4(mult*(q[0]-p[0]),mult*(q[1]-p[1]),mult*(q[2]-p[2]),mass);
}

// Exact adjoint of the two zero-padded window reductions for frozen weights.
template<bool Vertical>
__global__ void scatterMean(int W,int H,const float4* src,float4* dst,const float* img,
                            const float* target,float* curv,float robust) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, n=W*H;
    if(i>=n)return;
    int x=Vertical?i/W:i%W;
    float u=0.f,v=0.f,t=0.f,s=0.f;
    #pragma unroll
    for(int k=0;k<11;++k) {
        if(unsigned(x+k-5)>=unsigned(Vertical?H:W))continue;
        const int j=i+(k-5)*(Vertical?W:1);
        float4 a=src[j];
        float w=cwG[k];
        u+=w*a.x;v+=w*a.y;t+=w*a.z;s+=w*a.w;
    }
    if(Vertical)dst[i]=make_float4(u,v,t,s);
    else {
        float a=target[i]-img[i],b=target[i+n]-img[i+n],c=target[i+2*n]-img[i+2*n];
        float norm2=a*a+b*b+c*c;
        float common=(1.f-robust)+robust*fmaxf(.10f,.06f*rsqrtf(.0009f+norm2/3.f));
        curv[i]=s;
        dst[i]=make_float4((common+s)*a-u,(common+s)*b-v,(common+s)*c-t,common);
    }
}


extern "C" int lift(cudaStream_t stream, int W, int H, const float* im, const float* gt,
                    float alpha, float robust, int local, float4* a, float4* b, float* curv) {
    int blocks = (H * W + 255) / 256;
    horizontalMoments<<<blocks,256,0,stream>>>(W,H,im,gt,a);
    verticalMoments<<<blocks,256,0,stream>>>(W,H,a,b,alpha,local != 0);
    scatterMean<true><<<blocks,256,0,stream>>>(W,H,b,a,nullptr,nullptr,nullptr,0.f);
    scatterMean<false><<<blocks,256,0,stream>>>(W,H,a,b,im,gt,curv,robust);
    return int(cudaGetLastError());
}
