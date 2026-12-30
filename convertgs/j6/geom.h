#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define FN __host__ __device__ __forceinline__
#else
#define FN inline __attribute__((always_inline))
#endif
struct V3{float x,y,z;};
struct Cam{float R[12],center[3],fx,fy; int w,h;};
struct Loc{V3 x,U,V,W;float opacity;};
struct Pj{float x,y,z,a,b,c,amp,radius;};
FN float d3(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
FN V3 operator*(V3 a,float b){return {a.x*b,a.y*b,a.z*b};}
FN V3 operator+(V3 a,V3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
FN V3 operator-(V3 a,V3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
FN float sat(float x,float a,float b){return fminf(b,fmaxf(a,x));}
FN V3 positive(V3 a){return {fmaxf(0,a.x),fmaxf(0,a.y),fmaxf(0,a.z)};}
FN V3 cliprgb(V3 a){return {sat(a.x,0,1),sat(a.y,0,1),sat(a.z,0,1)};}
FN V3 unit(V3 v){return v*(1.f/sqrtf(fmaxf(d3(v,v),1.e-20f)));}
FN V3 read3(const float* x){return {x[0],x[1],x[2]};}
FN void write3(float* x,V3 v){x[0]=v.x;x[1]=v.y;x[2]=v.z;}
FN Loc getloc(const float* row,bool wsr){
 const float* q=row+(wsr?71:55);
 float r=q[3],x=q[4],y=q[5],z=q[6];
 float f=1.f/sqrtf(fmaxf(r*r+x*x+y*y+z*z,1.e-30f));
 r*=f;x*=f;y*=f;z*=f;
 V3 a={1-2*(y*y+z*z),2*(x*y+r*z),2*(x*z-r*y)};
 V3 b={2*(x*y-r*z),1-2*(x*x+z*z),2*(y*z+r*x)};
 V3 c={2*(x*z+r*y),2*(y*z-r*x),1-2*(x*x+y*y)};
 return {read3(row),a*expf(q[0]),b*expf(q[1]),c*expf(q[2]),1.f/(1.f+expf(-row[54]))};
}
FN V3 tolocal(const Loc &l,V3 v){return {d3(l.U,v),d3(l.V,v),d3(l.W,v)};}
FN V3 unlocal(const Loc &l,V3 v){return l.U*v.x+l.V*v.y+l.W*v.z;}
FN void basis(V3 v,float*h){
 float x=v.x,y=v.y,z=v.z,X=x*x,Y=y*y,Z=z*z;
 h[0]=.28209479177387814f; h[1]=-.48860251190292f*y; h[2]=.48860251190292f*z;h[3]=-.48860251190292f*x;
 h[4]=1.0925484305920792f*x*y;h[5]=-1.0925484305920792f*y*z;h[6]=.31539156525252f*(2*Z-X-Y);h[7]=-1.0925484305920792f*x*z;h[8]=.54627421529604f*(X-Y);
 h[9]=-.59004358992664f*y*(3*X-Y);h[10]=2.890611442640554f*x*y*z;h[11]=-.457045799464466f*y*(4*Z-X-Y);h[12]=.3731763325901154f*z*(2*Z-3*X-3*Y);
 h[13]=-.457045799464466f*x*(4*Z-X-Y);h[14]=1.445305721320277f*z*(X-Y);h[15]=-.59004358992664f*x*(X-3*Y);
}
FN V3 shade(const float* raw,const float* h){
 V3 c=read3(raw+6)*h[0]+V3{.5f,.5f,.5f};
 #pragma unroll
 for(int j=0;j<15;++j)c=c+V3{raw[9+j],raw[24+j],raw[39+j]}*h[j+1];
 return positive(c);
}
FN float amplitude(const float* raw,const float*h){float w=0;
 #pragma unroll
 for(int j=0;j<16;++j) w+=raw[55+j]*h[j];
 return w;}
FN bool project(const Cam &c,const Loc &l,Pj &p,V3&u,V3&v,float sigma=1e30f){
 const float *R=c.R;
 V3 Z=read3(R+8), X=read3(R),Y=read3(R+4);
 float z=d3(Z,l.x)+R[11];if(z<=.2f||z>=sigma)return false;
 float iz=1.f/z;
 float rx=(d3(X,l.x)+R[3])*iz,ry=(d3(Y,l.x)+R[7])*iz;
 p.x=rx*c.fx+.5f*(c.w-1);p.y=ry*c.fy+.5f*(c.h-1);p.z=z;
 float ax=.65f*c.w/c.fx,ay=.65f*c.h/c.fy;
 u=tolocal(l,(X-Z*sat(rx,-ax,ax))*(c.fx*iz));
 v=tolocal(l,(Y-Z*sat(ry,-ay,ay))*(c.fy*iz));
 float a=d3(u,u)+.3f,b=d3(u,v),d=d3(v,v)+.3f;
 float det=a*d-b*b;if(det<=0.f)return false;
 float m=(a+d)*.5f,n=ceilf(3.f*sqrtf(m+sqrtf(fmaxf(m*m-det,.1f))));
 p.radius=n;p.a=d/det;p.b=-b/det;p.c=a/det;p.amp=l.opacity;
 return p.x+n>=0.99f&&p.y+n>=0.99f&&p.x-n<((c.w+15)/16)*16&&p.y-n<((c.h+15)/16)*16;
}
FN float power2(const Pj&p,float dx,float dy){return .5f*(p.a*dx*dx+p.c*dy*dy)+p.b*dx*dy;}
FN float qpixel(const Pj&p,float dx,float dy){float u=power2(p,dx,dy);return u<0.f?0.f:p.amp*expf(-u);}
FN int clampi(int x,int lo,int hi){return x<lo?lo:(x>hi?hi:x);}
FN int bmin(float x,float r,int limit){return clampi(int((x-r)/16.f),0,limit);}
FN int bmax(float x,float r,int limit){return clampi(int((x+r+15.f)/16.f),0,limit);}
