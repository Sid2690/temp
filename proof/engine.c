// Proof-guarded inference vs ordinary dense inference. One input at a time, one core, no BLAS inside.
// Build:  -DF64 for double precision, default float32.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef F64
typedef double T; typedef __m512d V; typedef __mmask8 M; typedef __m256i IX;
#define VL 8
#define LD _mm512_loadu_pd
#define ST _mm512_storeu_pd
#define S1 _mm512_set1_pd
#define FMA _mm512_fmadd_pd
#define ADD _mm512_add_pd
#define SUM _mm512_reduce_add_pd
#define GT(a,b) _mm512_cmp_pd_mask(a,b,_CMP_GT_OQ)
#define GATHER(ix,p) _mm512_i32gather_pd(ix,p,8)
#define LDI(p) _mm256_loadu_si256((const __m256i*)(p))
#define MAXV _mm512_max_pd
#define MLD _mm512_maskz_loadu_pd
#else
typedef float T; typedef __m512 V; typedef __mmask16 M; typedef __m512i IX;
#define VL 16
#define LD _mm512_loadu_ps
#define ST _mm512_storeu_ps
#define S1 _mm512_set1_ps
#define FMA _mm512_fmadd_ps
#define ADD _mm512_add_ps
#define SUM _mm512_reduce_add_ps
#define GT(a,b) _mm512_cmp_ps_mask(a,b,_CMP_GT_OQ)
#define GATHER(ix,p) _mm512_i32gather_ps(ix,p,4)
#define LDI(p) _mm512_loadu_si512(p)
#define MAXV _mm512_max_ps
#define MLD _mm512_maskz_loadu_ps
#endif
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static T*al(long n){T*p=aligned_alloc(64,(n*sizeof(T)+127)/64*64);memset(p,0,(n*sizeof(T)+127)/64*64);return p;}
typedef struct{int d,n,r;T*Wp,*W,*Wt,*b,*P,*Pt,*Pm,*m,*G,*gb,*gw;double mm;}Layer;    // W rows; Wt = columns; G = W P' by columns
static int K;static Layer L[8];
static T buf[9][8192] __attribute__((aligned(64)));static int32_t nzi[9][8192];static T nzv[9][8192] __attribute__((aligned(64)));
// h = b + sum_j x_j * column_j   (blocked so h stays in registers); also skips zero inputs when given an index list
static inline void colsum(const T*C,int n,const T*b,const int32_t*ix,const T*v,int k,T*h){
  for(int i=0;i<n;i+=4*VL){V a0=LD(b+i),a1=LD(b+i+VL),a2=LD(b+i+2*VL),a3=LD(b+i+3*VL);for(int q=0;q<k;q++){const T*c=C+(long)ix[q]*n+i;V x=S1(v[q]);a0=FMA(x,LD(c),a0);a1=FMA(x,LD(c+VL),a1);a2=FMA(x,LD(c+2*VL),a2);a3=FMA(x,LD(c+3*VL),a3);}
    ST(h+i,a0);ST(h+i+VL,a1);ST(h+i+2*VL,a2);ST(h+i+3*VL,a3);}}
static inline T dotd(const T*a,const T*b,int n){V s0=S1(0),s1=s0,s2=s0,s3=s0;int i=0;for(;i+4*VL<=n;i+=4*VL){s0=FMA(LD(a+i),LD(b+i),s0);s1=FMA(LD(a+i+VL),LD(b+i+VL),s1);s2=FMA(LD(a+i+2*VL),LD(b+i+2*VL),s2);s3=FMA(LD(a+i+3*VL),LD(b+i+3*VL),s3);}
  for(;i<n;i+=VL){M m=n-i>=VL?(M)-1:(M)((1u<<(n-i))-1);s0=FMA(MLD(m,a+i),MLD(m,b+i),s0);}return SUM(ADD(ADD(s0,s1),ADD(s2,s3)));}
static inline int compact(const T*x,int n,int32_t*ix,T*v){int k=0;V z=S1(0);for(int i=0;i<n;i+=VL){M m=GT(LD(x+i),z);while(m){int j=__builtin_ctz(m);m&=m-1;ix[k]=i+j;v[k++]=x[i+j];}}return k;}
static inline int compact0(const T*x,int n,int32_t*ix,T*v){int k=0;for(int i=0;i<n;i++)if(x[i]!=0){ix[k]=i;v[k++]=x[i];}return k;}
static int32_t all[8192];
// ---- A: ordinary dense network (row dot products, the usual way)
__attribute__((noinline)) void dense(const T*x,T*out){const T*in=x;for(int l=0;l<K;l++){Layer*q=L+l;T*o=l==K-1?out:buf[l];for(int i=0;i<q->n;i++){T h=dotd(q->W+(long)i*q->d,in,q->d)+q->b[i];o[i]=(l<K-1&&h<0)?0:h;}in=o;}}
// ---- B: dense network that merely skips zero inputs (exact, simple, well known)
static inline void relu(T*h,int n){V z=S1(0);for(int i=0;i<n;i+=VL)ST(h+i,MAXV(LD(h+i),z));}
__attribute__((noinline)) void zeroskip(const T*x,T*out){int k=compact0(x,L[0].d,nzi[0],nzv[0]);for(int l=0;l<K;l++){Layer*q=L+l;if(l==K-1){for(int i=0;i<q->n;i++){T h=q->b[i];const T*w=q->W+(long)i*q->d;for(int j=0;j<k;j++)h+=w[nzi[l][j]]*nzv[l][j];out[i]=h;}return;}
  colsum(q->Wt,q->n,q->b,nzi[l],nzv[l],k,buf[l]);k=compact(buf[l],q->n,nzi[l+1],nzv[l+1]);}}
// ---- C: proof guard, then exact computation of only the neurons that could be on
static long checked,computed,lines,runs;
__attribute__((noinline)) void guarded(const T*x,T*out){runs++;int k=compact0(x,L[0].d,nzi[0],nzv[0]);T h[8192] __attribute__((aligned(64)));
 for(int l=0;l<K;l++){Layer*q=L+l;const int32_t*ix=nzi[l];const T*v=nzv[l];
  if(l==K-1){for(int i=0;i<q->n;i++){T s=q->b[i];const T*w=q->W+(long)i*q->d;for(int j=0;j<k;j++)s+=w[ix[j]]*v[j];out[i]=s;}return;}
  if(!q->r){colsum(q->Wt,q->n,q->b,ix,v,k,h);k=compact(h,q->n,nzi[l+1],nzv[l+1]);continue;}
  T z[64];int r=q->r;                                                                 // z = P(x-m), touching nonzero inputs only
  {V a[4]={S1(0),S1(0),S1(0),S1(0)};int nv=(r+VL-1)/VL;for(int j=0;j<k;j++){const T*p=q->Pt+(long)ix[j]*nv*VL;V w=S1(v[j]);for(int e=0;e<nv;e++)a[e]=FMA(w,LD(p+e*VL),a[e]);}for(int e=0;e<nv;e++)ST(z+e*VL,a[e]);for(int e=0;e<r;e++)z[e]-=q->Pm[e];}
  double xx=0,xm=0,zz=0;for(int j=0;j<k;j++){xx+=(double)v[j]*v[j];xm+=(double)v[j]*q->m[ix[j]];}for(int e=0;e<r;e++)zz+=(double)z[e]*z[e];
  double tot=xx-2*xm+q->mm,rest=tot-zz;double slack=sizeof(T)==4?3e-6:1e-13;T rho=sqrt(fmax(rest,0)+slack*(xx+q->mm))*(1+slack)+slack*sqrt(xx+q->mm);   // rounding allowance, always upward
  static T vv[65];for(int e=0;e<r;e++)vv[e]=z[e];vv[r]=rho;                                          // last guard column = |w left-over|
  colsum(q->G,q->n,q->gb,all,vv,r+1,h);static int32_t bl[1024],id[8192],ln[1024];int c=0,cb=0;V zero=S1(0);
  for(int i=0;i<q->n;i+=VL){M m=GT(LD(h+i),zero);if(m)bl[cb++]=i/VL;while(m){int j=__builtin_ctz(m);m&=m-1;id[c++]=i+j;}}
  checked+=q->n;computed+=c;int nl=0;for(int j=0;j<k;j++){int e=ix[j]/VL;if(!nl||ln[nl-1]!=e)ln[nl++]=e;}      // memory lines of the input that hold any nonzero
  int kk=0;
  if((long)c*nl*4<=(long)cb*k*5){                                                                       // route 1: surviving neurons x nonzero input lines
   static T full[8192] __attribute__((aligned(64)));for(int j=0;j<k;j++)full[ix[j]]=v[j];lines+=(long)c*nl;int u=0;
   #define PUT(i,a) {T s=SUM(a)+q->b[i];if(s>0){nzi[l+1][kk]=i;nzv[l+1][kk++]=s;}}
   for(;u+4<=c;u+=4){const T*w0=q->W+(long)id[u]*q->d,*w1=q->W+(long)id[u+1]*q->d,*w2=q->W+(long)id[u+2]*q->d,*w3=q->W+(long)id[u+3]*q->d;V a0=zero,a1=zero,a2=zero,a3=zero;
    for(int j=0;j<nl;j++){long o=(long)ln[j]*VL;V x=LD(full+o);a0=FMA(x,LD(w0+o),a0);a1=FMA(x,LD(w1+o),a1);a2=FMA(x,LD(w2+o),a2);a3=FMA(x,LD(w3+o),a3);}PUT(id[u],a0)PUT(id[u+1],a1)PUT(id[u+2],a2)PUT(id[u+3],a3)}
   for(;u<c;u++){const T*w0=q->W+(long)id[u]*q->d;V a0=zero;for(int j=0;j<nl;j++){long o=(long)ln[j]*VL;a0=FMA(LD(full+o),LD(w0+o),a0);}PUT(id[u],a0)}
   for(int j=0;j<k;j++)full[ix[j]]=0;
  }else{long dv=(long)q->d*VL;int u=0;for(int j=k;j<k+8;j++)nzi[l][j]=0;lines+=(long)cb*k;                                              // route 2: surviving blocks of neurons x nonzero inputs
   #define OUT(a,B) {V t=ADD(LD(q->b+(long)(B)*VL),a);M m=GT(t,zero);T tmp[VL] __attribute__((aligned(64)));ST(tmp,t);while(m){int j=__builtin_ctz(m);m&=m-1;nzi[l+1][kk]=(B)*VL+j;nzv[l+1][kk++]=tmp[j];}}
   for(;u+4<=cb;u+=4){const T*w0=q->Wp+bl[u]*dv,*w1=q->Wp+bl[u+1]*dv,*w2=q->Wp+bl[u+2]*dv,*w3=q->Wp+bl[u+3]*dv;V a0=zero,a1=zero,a2=zero,a3=zero;
    for(int j=0;j<k;j++){long o=(long)ix[j]*VL,g=(long)ix[j+8]*VL;_mm_prefetch((const char*)(w0+g),_MM_HINT_T0);_mm_prefetch((const char*)(w1+g),_MM_HINT_T0);_mm_prefetch((const char*)(w2+g),_MM_HINT_T0);_mm_prefetch((const char*)(w3+g),_MM_HINT_T0);V x=S1(v[j]);a0=FMA(x,LD(w0+o),a0);a1=FMA(x,LD(w1+o),a1);a2=FMA(x,LD(w2+o),a2);a3=FMA(x,LD(w3+o),a3);}OUT(a0,bl[u])OUT(a1,bl[u+1])OUT(a2,bl[u+2])OUT(a3,bl[u+3])}
   for(;u<cb;u++){const T*w0=q->Wp+bl[u]*dv;V a0=zero;for(int j=0;j<k;j++)a0=FMA(S1(v[j]),LD(w0+(long)ix[j]*VL),a0);OUT(a0,bl[u])}}
  k=kk;}}
static void rd(FILE*f,T*o,long n){double*t=malloc(n*8);if(fread(t,8,n,f)!=(size_t)n)exit(2);for(long i=0;i<n;i++)o[i]=t[i];free(t);}
int main(int c,char**a){FILE*f=fopen(a[1],"rb");int32_t h[2];if(!fread(h,4,2,f))return 1;K=h[0];int Q=h[1];for(int i=0;i<8192;i++)all[i]=i;
 for(int l=0;l<K;l++){Layer*q=L+l;int32_t s[3];if(!fread(s,4,3,f))return 1;q->d=s[0];q->n=s[1];q->r=s[2];long d=q->d,n=q->n;q->W=al(n*d+64);rd(f,q->W,n*d);q->b=al(n+64);rd(f,q->b,n);
  if(l<K-1){q->Wt=al(n*d+64);for(long i=0;i<n;i++)for(long j=0;j<d;j++)q->Wt[j*n+i]=q->W[i*d+j];}
  if(q->r){q->Wp=al(n*d+64);for(long i=0;i<n;i++)for(long j=0;j<d;j++)q->Wp[(i/VL)*d*VL+j*VL+i%VL]=q->W[i*d+j];}
  if(q->r){int r=q->r,nv=(r+VL-1)/VL*VL;q->P=al(r*d);rd(f,q->P,r*d);q->m=al(d);rd(f,q->m,d);q->Pm=al(r+VL);rd(f,q->Pm,r);q->G=al((r+1)*n+64);rd(f,q->G,(r+1)*n);q->gb=al(n+64);rd(f,q->gb,n);q->Pt=al(d*nv);for(long j=0;j<d;j++)for(int e=0;e<r;e++)q->Pt[j*nv+e]=q->P[e*d+j];q->mm=0;for(long j=0;j<d;j++)q->mm+=(double)q->m[j]*q->m[j];}}
 int d=L[0].d,o=L[K-1].n;T*X=al((long)Q*d);rd(f,X,(long)Q*d);T*O[3];for(int i=0;i<3;i++)O[i]=al((long)Q*o);
 void(*fn[3])(const T*,T*)={dense,zeroskip,guarded};double B[3]={1e18,1e18,1e18};int only=c>2?atoi(a[2]):7;
 for(int rep=0;rep<5;rep++)for(int i=0;i<3;i++)if(only>>i&1){double t=now();for(int q=0;q<Q;q++)fn[i](X+(long)q*d,O[i]+(long)q*o);t=(now()-t)/Q;if(t<B[i])B[i]=t;}
 double g1=0,g2=0,mx=0;for(long i=0;i<(long)Q*o;i++){mx=fmax(mx,fabs(O[0][i]));g1=fmax(g1,fabs(O[1][i]-O[0][i]));g2=fmax(g2,fabs(O[2][i]-O[0][i]));}
 printf("{\"bits\":%d,\"dense_us\":%.2f,\"zeroskip_us\":%.2f,\"guarded_us\":%.2f,\"gap_zeroskip\":%.2e,\"gap_guarded\":%.2e,\"max_out\":%.3g,\"computed_frac\":%.4f,\"lines_per_input\":%.0f}\n",(int)sizeof(T)*8,B[0]/1e3,B[1]/1e3,B[2]/1e3,g1,g2,mx,checked?computed/(double)checked:0,runs?lines/(double)runs:0);}
