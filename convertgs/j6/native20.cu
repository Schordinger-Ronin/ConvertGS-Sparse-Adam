// Reuse the first numerator/denominator pass, with the exact same raw opacity cutoff.
#include "measure.cu"
__global__ void accumulate20(Cam c,const Item* items,const int2* jobs,const int* count,
 const float4* image,const float4* error,const float* curvature,const float* axes,
 float bg,float mix,float* mass,float* out){
 if(count[1])return;
 int idx=idx1(),lane=idx&31;
 for(int job=idx/32;job<count[0];job+=gridDim.x*(blockDim.x/32)){
  const int2 key=jobs[job];const int id=key.x;
  const Item e=items[id];
  const int end=min(key.y+pixelsPerJob,e.len);
  float guard=(1.f+2.25f*e.p.a)*(1.f+2.25f*e.p.c)-(2.25f*e.p.b)*(2.25f*e.p.b);
  float mult=1.f-.85f*rsqrtf(fmaxf(1.f,guard));
  float U[3],V[3];
  float u=(e.p.x-.5f*(c.w-1)),v=(e.p.y-.5f*(c.h-1));
  #pragma unroll
  for(int j=0;j<3;j++){
   float a=0,b=0;
   #pragma unroll
   for(int k=0;k<3;k++){
    float axis=axes[id*9+k*3+j];
    a+=(c.fx*c.R[k]-u*c.R[k+8])*axis;
    b+=(c.fy*c.R[k+4]-v*c.R[k+8])*axis;
   }
   U[j]=a/e.p.z;V[j]=b/e.p.z;
  }
  float sum=0.f,s[39]={};
  for(int k=key.y+lane;k<end;k+=32){
   const int row=k/e.width,x=e.left+k-row*e.width,y=e.top+row;
   float dx=x-e.p.x,dy=y-e.p.y;
   float alpha=qpixel(e.p,dx,dy);
   if(alpha<1.f/255.f)continue;
   int a=y*c.w+x;
   float4 im=image[a],er=error[a];
   float inv=1.f/(im.w+bg);
   float p=alpha*e.vi*inv;
   float w=p*(1.f+mix*(p-1.f))*(er.w+mult*curvature[a]);
   V3 z=e.col-un(im)*inv;
   float sx=e.p.a*dx+e.p.b*dy,sy=e.p.b*dx+e.p.c*dy;
   float d[5]={1.f,fmaxf(0.f,dx*sx+dy*sy-.30f*(sx*sx+sy*sy)),0.f,0.f,0.f};
   #pragma unroll
   for(int j=0;j<3;j++)d[j+2]=sx*U[j]+sy*V[j];
   sum+=p;s[0]+=w;
   s[1]+=p*er.x;s[2]+=p*er.y;s[3]+=p*er.z;
   float cross=p*d3(z,un(er)),zz=w*d3(z,z);
   #pragma unroll
   for(int j=0;j<5;j++){
    s[4+3*j]+=w*z.x*d[j];s[5+3*j]+=w*z.y*d[j];s[6+3*j]+=w*z.z*d[j];
    s[19+j]+=cross*d[j];
    #pragma unroll
    for(int k0=0;k0<=j;k0++)s[24+j*(j+1)/2+k0]+=zz*d[j]*d[k0];
   }
  }
  float tot=sumWarp(sum);
  if(lane==0)atomicAdd(mass+id,tot);
  #pragma unroll
  for(int j=0;j<39;j++){
   float a=sumWarp(s[j]);
   if(lane==0)atomicAdd(out+id*39+j,a);
  }
 }
}
extern "C" int collect20(cudaStream_t st,Cam c,Item* items,int2*jobs,int*count,
 float4*img,float4*err,float*curvature,float*axes,float wb,float mix,float*mass,float*dst){
 accumulate20<<<12288,128,0,st>>>(c,items,jobs,count,img,err,curvature,axes,wb,mix,mass,dst);
 return int(cudaGetLastError());
}
