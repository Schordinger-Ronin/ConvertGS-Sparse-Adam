// Differentiable response statistics for normalized, sort-free 3D Gaussian models.
// Deliberately independent from the official rasterizer used for test evaluation.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "geom.h"
struct Params{float sigma,wb,edge,robust,curve,expo;};
struct Item{
 Pj p;
 V3 u,v,col,dir;
 float vi;
 int left,top,width,len;
};
static_assert(sizeof(Item)<=128);
constexpr int pixelsPerJob=512;
__device__ inline int idx1(){return blockIdx.x*blockDim.x+threadIdx.x;}
__global__ void scatter(int n,Cam c, Params prm,const Loc* geom,const float4* sh,Item* items,int2* jobs,int* count,int cap){
 int i=idx1();
 if(i>=n)return;
 Loc g=geom[i];
 Item e;
 if(!project(c,g,e.p,e.u,e.v,prm.sigma))return;
 V3 d=unit(g.x-read3(c.center));e.dir=d;
 float h[16];
 basis(d,h);
 V3 col={.5f,.5f,.5f};float vi=0.f;
 #pragma unroll
 for(int k=0;k<16;++k){
  float4 a=sh[16*i+k];
  col=col+V3{a.x,a.y,a.z}*h[k];
  vi+=a.w*h[k];
 }
 e.vi=vi;e.col=positive(col);
 e.vi=vi*(1.f-e.p.z/prm.sigma); if(!(e.vi>0.f))return;
 if(!(e.p.amp>=1.f/255.f))return;
 const float x=e.p.x,y=e.p.y,r=e.p.radius;
 float k=2.f*logf(255.f*e.p.amp)+.0002f;
 float rx=sqrtf(k*(d3(e.u,e.u)+.30f))+.012f;
 float ry=sqrtf(k*(d3(e.v,e.v)+.30f))+.012f;
 int nx=(c.w+15)/16,ny=(c.h+15)/16;
 int left=max(bmin(x,r,nx)*16,int(ceilf(x-rx))),top=max(bmin(y,r,ny)*16,int(ceilf(y-ry)));
 int right=min(min(bmax(x,r,nx)*16,c.w),int(floorf(x+rx))+1),bottom=min(min(bmax(y,r,ny)*16,c.h),int(floorf(y+ry))+1);
 if(right<=left||bottom<=top)return;
 e.left=left;e.top=top;e.width=right-left;e.len=(right-left)*(bottom-top);
 int m=(e.len+pixelsPerJob-1)/pixelsPerJob;
 int off=atomicAdd(count,m);
 if(off<0||off+m>cap){atomicExch(count+1,1);return;}
 items[i]=e;
 for(int j=0;j<m;j++)jobs[off+j]=make_int2(i,j*pixelsPerJob);
}
__device__ inline float sumWarp(float x){
 #pragma unroll
 for(int m=16;m>0;m/=2)x+=__shfl_down_sync(0xffffffffu,x,m);
 return x;
}
__device__ inline V3 un(float4 x){return {x.x,x.y,x.z};}
// Support matches the official WSR: cutoff applied to o * G, then depth and direction.
// 0: splat numerator & sum q, 1: mass only, 2: isolated deletion and optional teacher error,
// 3: mass and three residuals, 4: mass + projective statistics.
template<int M> __global__ void eval_native(Cam c,const Item* items,const int2* jobs,const int* count,float4* image,const half* target,float* dst,float bg){
 if(count[1])return;
 int idx=idx1(),lane=idx&31;
 constexpr int N=M==4?14:M==2?3:M==3?4:1;
 for(int job=idx/32;job<count[0];job+=gridDim.x*(blockDim.x/32)){
  const int2 key=jobs[job];
  const Item e=items[key.x];
  const int end=min(key.y+pixelsPerJob,e.len);
  float s[N]={};
  for(int k=key.y+lane;k<end;k+=32){
   const int b=k/e.width,x=e.left+(k-b*e.width),y=e.top+b;
   float alpha=qpixel(e.p,x-e.p.x,y-e.p.y);
   if(alpha<1.f/255.f)continue;
   const float q=alpha*e.vi;
   int a=y*c.w+x;
   if constexpr(M==0){
    atomicAdd(&image[a].x,e.col.x*q);
    atomicAdd(&image[a].y,e.col.y*q);
    atomicAdd(&image[a].z,e.col.z*q);
    atomicAdd(&image[a].w,q);
   }else{
    float4 u=image[a];float D=bg+u.w;
    float p=q/D;
    if constexpr(M==1){s[0]+=p;}
    else{
     int pix=c.w*c.h;
     V3 ref={0.f,0.f,0.f};
     if(target)ref={__half2float(target[a]),__half2float(target[a+pix]),__half2float(target[a+pix*2])};
     V3 rgb=un(u)*(1.f/D),z=e.col-rgb,r=ref-rgb;
     if constexpr(M==2){
      float h=q/fmaxf(bg,D-q);
      float energy=h*h*d3(z,z);
      s[0]+=-2.f*h*d3(z,r)-energy;
      s[1]+=energy;
      s[2]+=p;
     }else{
      s[0]+=p;s[1]+=p*r.x;s[2]+=p*r.y;s[3]+=p*r.z;
      if constexpr(M==4){
       float w=p*p;
       s[4]+=p*z.x;s[5]+=p*z.y;s[6]+=p*z.z;
       s[7]+=p*d3(r,z);s[8]+=p*d3(z,z);
       s[9]+=w;s[10]+=w*z.x;s[11]+=w*z.y;s[12]+=w*z.z;s[13]+=w*d3(z,z);
      }
     }
    }
   }
  }
  if constexpr(M!=0){
   #pragma unroll
   for(int j=0;j<N;j++){
    float a=sumWarp(s[j]);
    if(lane==0)atomicAdd(dst+key.x*N+j,a);
   }
  }
 }
}
extern "C" int measure(cudaStream_t st,int mode,int n,Cam c,Params p,Loc* gs,float4* sh,Item* items,int2*jobs,int*count,int cap,float4* img,half*target,float*dst){
 int pix=c.w*c.h;
 cudaMemsetAsync(count,0,4,st);
 cudaMemsetAsync(img,0,pix*16,st);
 scatter<<<(n+255)/256,256,0,st>>>(n,c,p,gs,sh,items,jobs,count,cap);
 #define RUNMODE(MODE) eval_native<MODE><<<12288,128,0,st>>>(c,items,jobs,count,img,target,dst,p.wb)
 RUNMODE(0);
 if(mode==1){RUNMODE(1);}
 else if(mode==2){RUNMODE(2);}
 else if(mode==3){RUNMODE(3);}
 else if(mode==4){RUNMODE(4);}
 else if(mode!=0)return -1;
 return (int)cudaGetLastError();
}
