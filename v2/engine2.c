// v2: "most important part first". Exact inference; nothing computed early is thrown away; one copy of the weights.
// Build: gcc -O3 -march=native -shared -fPIC engine2.c -o eng2.so -lm      (AVX-512 with VNNI)
//
// Each layer uses one of four storage forms (chosen by timing on training data; all give the same answer):
//   Z  zero-skip     ordinary float32 weights, skips zero inputs                                         4 bytes/weight   (this is also the baseline)
//   P  digits/bytes  w = s*(q + r/65536), q 8-bit, r 16-bit; input is raw bytes. q.x is an exact integer  3 bytes/weight
//   D  digits        same weights, any non-negative input (hidden layers), optional low-dimensional pre-check
//   C  coarse first  input rotated by a fast cosine transform (as in JPEG), coefficients sorted by energy  4 bytes/weight
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/mman.h>
#define MAXN 4096
typedef __m512 V; typedef __m512i I;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
typedef struct{int kind,d,n,G,c0,S,ch,r;int ed[12];
  float*b,*Wc;                                   // Z: [d][n]
  int8_t*Q;int16_t*R;float*s,*E,*F,*bu;          // P: Q [n/16][d/4][16][4];  D: Q [n][d];  R [n][d]
  float*H,*Tl,*cm,*wn,*sl,*mu,*D,*mix;int32_t*perm; // C
  float*Pt,*Pm,*m,*A,*be;double mm;              // D pre-check
  float*W;                                       // dense baseline / output layer rows
}Layer;
typedef struct{int K;Layer L[8];}Net;
typedef struct{float x[MAXN] __attribute__((aligned(64)));float v[MAXN];int32_t ix[MAXN];int k,k2;float v2[MAXN];int32_t ix2[MAXN];   // current input (dense + nonzero list), next list
  uint8_t u8[MAXN] __attribute__((aligned(64)));int16_t w16[MAXN] __attribute__((aligned(64)));int32_t gi[MAXN/4],gv[MAXN/4];int ng;int32_t ln[MAXN/16];int nl;int32_t l64[MAXN/64];int n64;
  float y[MAXN] __attribute__((aligned(64)));float xn[12],nx,nd,sx,z[80] __attribute__((aligned(64)));const uint8_t*raw;int listed;}St;
static int nofin;void set_nofin(int v){nofin=v;}static long long seen,finished;static double lt[8],pt;double layer_time(int l){return l<0?pt:lt[l];}
static inline float hs(V a){return _mm512_reduce_add_ps(a);}
#define PUSH(i,h) {st->ix2[st->k2]=i;st->v2[st->k2++]=h;}
static inline void list(St*st,int d){if(st->listed)return;int k=0;V z=_mm512_setzero_ps();for(int i=0;i<d;i+=16){__mmask16 m=_mm512_cmp_ps_mask(_mm512_load_ps(st->x+i),z,_CMP_NEQ_UQ);while(m){int j=__builtin_ctz(m);m&=m-1;st->ix[k]=i+j;st->v[k++]=st->x[i+j];}}st->k=k;st->listed=1;}
// ------------------------------------------------------------------ Z
static inline void Zout(St*st,int i,V h){__mmask16 m=_mm512_cmp_ps_mask(h,_mm512_setzero_ps(),_CMP_GT_OQ);_mm512_storeu_ps(st->v2+st->k2,_mm512_maskz_compress_ps(m,h));_mm512_storeu_si512(st->ix2+st->k2,_mm512_maskz_compress_epi32(m,_mm512_add_epi32(_mm512_set1_epi32(i),_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15))));st->k2+=_mm_popcnt_u32(m);}
static void Zwork(Layer*q,St*st,int a,int e){int k=st->k;long n=q->n;const float*C=q->Wc;const int32_t*I=st->ix;const float*v=st->v;
  if(a==0&&e==n){float h[MAXN] __attribute__((aligned(64)));memcpy(h,q->b,4*n);int t=0;                                             // one input: 8 whole columns at a time
    for(;t+8<=k;t+=8){const float*w0=C+I[t]*n,*w1=C+I[t+1]*n,*w2=C+I[t+2]*n,*w3=C+I[t+3]*n,*w4=C+I[t+4]*n,*w5=C+I[t+5]*n,*w6=C+I[t+6]*n,*w7=C+I[t+7]*n;V x0=_mm512_set1_ps(v[t]),x1=_mm512_set1_ps(v[t+1]),x2=_mm512_set1_ps(v[t+2]),x3=_mm512_set1_ps(v[t+3]),x4=_mm512_set1_ps(v[t+4]),x5=_mm512_set1_ps(v[t+5]),x6=_mm512_set1_ps(v[t+6]),x7=_mm512_set1_ps(v[t+7]);
      for(int i=0;i<n;i+=16){V s=_mm512_load_ps(h+i);s=_mm512_fmadd_ps(x0,_mm512_loadu_ps(w0+i),s);s=_mm512_fmadd_ps(x1,_mm512_loadu_ps(w1+i),s);s=_mm512_fmadd_ps(x2,_mm512_loadu_ps(w2+i),s);s=_mm512_fmadd_ps(x3,_mm512_loadu_ps(w3+i),s);s=_mm512_fmadd_ps(x4,_mm512_loadu_ps(w4+i),s);s=_mm512_fmadd_ps(x5,_mm512_loadu_ps(w5+i),s);s=_mm512_fmadd_ps(x6,_mm512_loadu_ps(w6+i),s);s=_mm512_fmadd_ps(x7,_mm512_loadu_ps(w7+i),s);_mm512_store_ps(h+i,s);}}
    for(;t<k;t++){const float*w=C+I[t]*n;V x=_mm512_set1_ps(v[t]);for(int i=0;i<n;i+=16)_mm512_store_ps(h+i,_mm512_fmadd_ps(x,_mm512_loadu_ps(w+i),_mm512_load_ps(h+i)));}
    for(int i=0;i<n;i+=16)Zout(st,i,_mm512_load_ps(h+i));return;}
  for(int i=a;i<e;i+=64){V h0=_mm512_loadu_ps(q->b+i),h1=_mm512_loadu_ps(q->b+i+16),h2=_mm512_loadu_ps(q->b+i+32),h3=_mm512_loadu_ps(q->b+i+48);for(int t=0;t<k;t++){const float*w=C+I[t]*n+i;V x=_mm512_set1_ps(v[t]);h0=_mm512_fmadd_ps(x,_mm512_loadu_ps(w),h0);h1=_mm512_fmadd_ps(x,_mm512_loadu_ps(w+16),h1);h2=_mm512_fmadd_ps(x,_mm512_loadu_ps(w+32),h2);h3=_mm512_fmadd_ps(x,_mm512_loadu_ps(w+48),h3);}Zout(st,i,h0);Zout(st,i+16,h1);Zout(st,i+32,h2);Zout(st,i+48,h3);}}
// ------------------------------------------------------------------ P: raw bytes in
static void Pprep(Layer*q,St*st){int d=q->d,g=0;const uint8_t*x=st->raw;memcpy(st->u8,x,d);memset(st->u8+d,0,(64-d%64)%64);long long n2=0;for(int j=0;j<d;j+=4){int32_t v;memcpy(&v,st->u8+j,4);st->gi[g]=j/4;st->gv[g]=v;g+=v!=0;}st->ng=g;
  I acc=_mm512_setzero_si512();st->nl=0;for(int j=0;j<d;j+=32){I w=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(st->u8+j)));if(j+32>d)w=_mm512_maskz_mov_epi16((1u<<(d-j))-1,w);_mm512_store_si512(st->w16+j,w);if(_mm512_test_epi16_mask(w,w))st->ln[st->nl++]=j;acc=_mm512_dpwssd_epi32(acc,w,w);}n2=_mm512_reduce_add_epi32(acc);st->nx=sqrtf((float)n2)/255.f*(1+1e-6f);}
static void Pfinish(Layer*q,St*st,const int*al,const int*hq,int c){int d=q->d;
  finished+=c;int nl=st->nl;const int32_t*ln=st->ln;
  #define PF(r) {const char*f=(const char*)(q->R+(long)(r)*d);for(int t=0;t<nl;t++)_mm_prefetch(f+2*ln[t],_MM_HINT_T0);}
  int z=0;for(int e=0;e<8&&e<c;e++)PF(al[e])
  for(;z+4<=c;z+=4){const int16_t*R0=q->R+(long)al[z]*d,*R1=q->R+(long)al[z+1]*d,*R2=q->R+(long)al[z+2]*d,*R3=q->R+(long)al[z+3]*d;for(int e=z+8;e<z+12&&e<c;e++)PF(al[e])     // four neurons side by side; all sums are exact integers
    I a0=_mm512_setzero_si512(),a1=a0,a2=a0,a3=a0,b0=a0,b1=a0,b2=a0,b3=a0;int t=0;for(;t+2<=nl;t+=2){int l=ln[t],k=ln[t+1];I x=_mm512_load_si512(st->w16+l),y=_mm512_load_si512(st->w16+k);
      a0=_mm512_dpwssd_epi32(a0,x,_mm512_loadu_si512(R0+l));b0=_mm512_dpwssd_epi32(b0,y,_mm512_loadu_si512(R0+k));a1=_mm512_dpwssd_epi32(a1,x,_mm512_loadu_si512(R1+l));b1=_mm512_dpwssd_epi32(b1,y,_mm512_loadu_si512(R1+k));a2=_mm512_dpwssd_epi32(a2,x,_mm512_loadu_si512(R2+l));b2=_mm512_dpwssd_epi32(b2,y,_mm512_loadu_si512(R2+k));a3=_mm512_dpwssd_epi32(a3,x,_mm512_loadu_si512(R3+l));b3=_mm512_dpwssd_epi32(b3,y,_mm512_loadu_si512(R3+k));}
    if(t<nl){int l=ln[t];I x=_mm512_load_si512(st->w16+l);a0=_mm512_dpwssd_epi32(a0,x,_mm512_loadu_si512(R0+l));a1=_mm512_dpwssd_epi32(a1,x,_mm512_loadu_si512(R1+l));a2=_mm512_dpwssd_epi32(a2,x,_mm512_loadu_si512(R2+l));a3=_mm512_dpwssd_epi32(a3,x,_mm512_loadu_si512(R3+l));}
    #define PD(a) _mm512_add_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(a)),_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(a,1)))
    __m512d d0=_mm512_add_pd(PD(a0),PD(b0)),d1=_mm512_add_pd(PD(a1),PD(b1)),d2=_mm512_add_pd(PD(a2),PD(b2)),d3=_mm512_add_pd(PD(a3),PD(b3));__m512d u=_mm512_add_pd(_mm512_unpacklo_pd(d0,d1),_mm512_unpackhi_pd(d0,d1)),v=_mm512_add_pd(_mm512_unpacklo_pd(d2,d3),_mm512_unpackhi_pd(d2,d3));
    __m256d g=_mm256_add_pd(_mm512_castpd512_pd256(u),_mm512_extractf64x4_pd(u,1)),f=_mm256_add_pd(_mm512_castpd512_pd256(v),_mm512_extractf64x4_pd(v,1));__m256d lo=_mm256_add_pd(_mm256_permute2f128_pd(g,f,0x20),_mm256_permute2f128_pd(g,f,0x31));
    __m128i id=_mm_loadu_si128((const __m128i*)(al+z));__m256d Q0=_mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(hq+z)));__m256d h=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_i32gather_ps(q->s,id,4)),_mm256_fmadd_pd(lo,_mm256_set1_pd(1.0/65536),Q0),_mm256_cvtps_pd(_mm_i32gather_ps(q->b,id,4)));
    __m128 hf=_mm256_cvtpd_ps(h);__mmask8 m=_mm_cmp_ps_mask(hf,_mm_setzero_ps(),_CMP_GT_OQ);_mm_storeu_ps(st->v2+st->k2,_mm_maskz_compress_ps(m,hf));_mm_storeu_si128((__m128i*)(st->ix2+st->k2),_mm_maskz_compress_epi32(m,id));st->k2+=_mm_popcnt_u32(m);}
  for(;z<c;z++){int r=al[z];const int16_t*R=q->R+(long)r*d;I a0=_mm512_setzero_si512(),a1=a0;int t=0;for(;t+2<=nl;t+=2){a0=_mm512_dpwssd_epi32(a0,_mm512_load_si512(st->w16+ln[t]),_mm512_loadu_si512(R+ln[t]));a1=_mm512_dpwssd_epi32(a1,_mm512_load_si512(st->w16+ln[t+1]),_mm512_loadu_si512(R+ln[t+1]));}
    if(t<nl)a0=_mm512_dpwssd_epi32(a0,_mm512_load_si512(st->w16+ln[t]),_mm512_loadu_si512(R+ln[t]));
    long long lo=(long long)_mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a0)),_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a0,1))),_mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a1)),_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a1,1)))));
    float v=(float)((double)q->s[r]*((double)hq[z]+(double)lo/65536.0)+(double)q->b[r]);if(v>0)PUSH(r,v)}}
static void Pwork(Layer*q,St*st,int a,int e){int d=q->d,ng=st->ng;long stride=(long)(d/4)*64;V nx=_mm512_set1_ps(st->nx);int al[MAXN+16],hq[MAXN+16],c=0;const I seq=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
  for(int i=a;i<e;i+=128>e-i?e-i:128){int nb=(e-i<128?e-i:128)/16;const int8_t*W=q->Q+(long)(i/16)*stride;I h[8];
    if(nb==8){I h0=_mm512_setzero_si512(),h1=h0,h2=h0,h3=h0,h4=h0,h5=h0,h6=h0,h7=h0;for(int t=0;t<ng;t++){const int8_t*c=W+(long)st->gi[t]*64;I x=_mm512_set1_epi32(st->gv[t]);
       h0=_mm512_dpbusd_epi32(h0,x,_mm512_load_si512(c));h1=_mm512_dpbusd_epi32(h1,x,_mm512_load_si512(c+stride));h2=_mm512_dpbusd_epi32(h2,x,_mm512_load_si512(c+2*stride));h3=_mm512_dpbusd_epi32(h3,x,_mm512_load_si512(c+3*stride));h4=_mm512_dpbusd_epi32(h4,x,_mm512_load_si512(c+4*stride));h5=_mm512_dpbusd_epi32(h5,x,_mm512_load_si512(c+5*stride));h6=_mm512_dpbusd_epi32(h6,x,_mm512_load_si512(c+6*stride));h7=_mm512_dpbusd_epi32(h7,x,_mm512_load_si512(c+7*stride));}
      h[0]=h0;h[1]=h1;h[2]=h2;h[3]=h3;h[4]=h4;h[5]=h5;h[6]=h6;h[7]=h7;}
    else{for(int j=0;j<nb;j++)h[j]=_mm512_setzero_si512();for(int t=0;t<ng;t++){I x=_mm512_set1_epi32(st->gv[t]);for(int j=0;j<nb;j++)h[j]=_mm512_dpbusd_epi32(h[j],x,_mm512_load_si512(W+j*stride+(long)st->gi[t]*64));}}
    for(int j=0;j<nb;j++){int n0=i+16*j;V u=_mm512_fmadd_ps(_mm512_cvtepi32_ps(h[j]),_mm512_loadu_ps(q->s+n0),_mm512_fmadd_ps(nx,_mm512_loadu_ps(q->E+n0),_mm512_loadu_ps(q->bu+n0)));__mmask16 m=_mm512_cmp_ps_mask(u,_mm512_setzero_ps(),_CMP_GT_OQ);
      _mm512_storeu_si512(al+c,_mm512_maskz_compress_epi32(m,_mm512_add_epi32(seq,_mm512_set1_epi32(n0))));_mm512_storeu_si512(hq+c,_mm512_maskz_compress_epi32(m,h[j]));c+=_mm_popcnt_u32(m);}}
  Pfinish(q,st,al,hq,c);}
// many images: 32 neurons at a time (their leading digits fit in the first-level cache), 4 images side by side
static void Pbatch(Layer*q,St*S,int m){int d=q->d,G=d/4;long stride=(long)G*64;const I seq=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);static int32_t un[1024][MAXN/4];static int nu[1024];
  for(int j=0;j+4<=m;j+=4){int c=0;const int32_t*a=(const int32_t*)S[j].u8,*b=(const int32_t*)S[j+1].u8,*e=(const int32_t*)S[j+2].u8,*f=(const int32_t*)S[j+3].u8;for(int g=0;g<G;g++){un[j/4][c]=g;c+=(a[g]|b[g]|e[g]|f[g])!=0;}nu[j/4]=c;}
  for(int i=0;i<q->n;i+=32){const int8_t*W=q->Q+(long)(i/16)*stride;
    for(int j=0;j+4<=m;j+=4){const int32_t*x0=(const int32_t*)S[j].u8,*x1=(const int32_t*)S[j+1].u8,*x2=(const int32_t*)S[j+2].u8,*x3=(const int32_t*)S[j+3].u8;const int32_t*u=un[j/4];int nn=nu[j/4];I h[8];I h0=_mm512_setzero_si512(),h1=h0,h2=h0,h3=h0,h4=h0,h5=h0,h6=h0,h7=h0;
      for(int t=0;t<nn;t++){int g=u[t];I w0=_mm512_load_si512(W+(long)g*64),w1=_mm512_load_si512(W+stride+(long)g*64);I y=_mm512_set1_epi32(x0[g]);h0=_mm512_dpbusd_epi32(h0,y,w0);h1=_mm512_dpbusd_epi32(h1,y,w1);y=_mm512_set1_epi32(x1[g]);h2=_mm512_dpbusd_epi32(h2,y,w0);h3=_mm512_dpbusd_epi32(h3,y,w1);y=_mm512_set1_epi32(x2[g]);h4=_mm512_dpbusd_epi32(h4,y,w0);h5=_mm512_dpbusd_epi32(h5,y,w1);y=_mm512_set1_epi32(x3[g]);h6=_mm512_dpbusd_epi32(h6,y,w0);h7=_mm512_dpbusd_epi32(h7,y,w1);}
      h[0]=h0;h[1]=h1;h[2]=h2;h[3]=h3;h[4]=h4;h[5]=h5;h[6]=h6;h[7]=h7;
      for(int e=0;e<4;e++){St*st=S+j+e;V nx=_mm512_set1_ps(st->nx);int al[48],hq[48],c=0;for(int k=0;k<2;k++){int n0=i+16*k;V v=_mm512_fmadd_ps(_mm512_cvtepi32_ps(h[2*e+k]),_mm512_loadu_ps(q->s+n0),_mm512_fmadd_ps(nx,_mm512_loadu_ps(q->E+n0),_mm512_loadu_ps(q->bu+n0)));__mmask16 z=_mm512_cmp_ps_mask(v,_mm512_setzero_ps(),_CMP_GT_OQ);_mm512_storeu_si512(al+c,_mm512_maskz_compress_epi32(z,_mm512_add_epi32(seq,_mm512_set1_epi32(n0))));_mm512_storeu_si512(hq+c,_mm512_maskz_compress_epi32(z,h[2*e+k]));c+=_mm_popcnt_u32(z);}if(c&&!nofin)Pfinish(q,st,al,hq,c);}}
    for(int j=m/4*4;j<m;j++)Pwork(q,S+j,i,i+32);}}
// ------------------------------------------------------------------ D: non-negative real input
static void Dprep(Layer*q,St*st){int d=q->d,k=st->k;memset(st->x,0,(d+15)/16*64);memset(st->u8+(d&~63),0,64);      // rows are read 64 bytes at a time: the padding must be zero
  float mx=0;for(int t=0;t<k;t++){st->x[st->ix[t]]=st->v[t];if(st->v[t]>mx)mx=st->v[t];}float sx=mx/255.f;st->sx=sx;V is=_mm512_set1_ps(mx>0?255.f/mx:0),vs=_mm512_set1_ps(sx),n2=_mm512_setzero_ps(),d2=n2;st->nl=st->n64=0;
  for(int j=0;j<d;j+=16){V x=_mm512_load_ps(st->x+j);I u=_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(x,is)),_mm512_set1_epi32(255));_mm_store_si128((__m128i*)(st->u8+j),_mm512_cvtepi32_epi8(u));V e=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(u),vs,x);n2=_mm512_fmadd_ps(x,x,n2);d2=_mm512_fmadd_ps(e,e,d2);if(_mm512_cmp_ps_mask(x,_mm512_setzero_ps(),_CMP_GT_OQ)){st->ln[st->nl++]=j;if(!st->n64||st->l64[st->n64-1]!=(j&~63))st->l64[st->n64++]=j&~63;}}
  st->nx=sqrtf(hs(n2))*(1+1e-5f);st->nd=sqrtf(hs(d2))*(1+1e-5f)+1e-6f*st->nx;
  if(q->r){int r=q->r,nv=(r+15)/16;V a[5];for(int e=0;e<nv;e++)a[e]=_mm512_setzero_ps();for(int t=0;t<k;t++){const float*p=q->Pt+(long)st->ix[t]*nv*16;V w=_mm512_set1_ps(st->v[t]);for(int e=0;e<nv;e++)a[e]=_mm512_fmadd_ps(w,_mm512_loadu_ps(p+e*16),a[e]);}for(int e=0;e<nv;e++)_mm512_store_ps(st->z+e*16,a[e]);double xx=0,xm=0,zz=0;for(int t=0;t<k;t++){xx+=(double)st->v[t]*st->v[t];xm+=(double)st->v[t]*q->m[st->ix[t]];}for(int e=0;e<r;e++){st->z[e]-=q->Pm[e];zz+=(double)st->z[e]*st->z[e];}double tot=xx-2*xm+q->mm;st->z[r]=sqrt(fmax(tot-zz,0)+1e-5*(xx+q->mm))*(1+1e-5);}}
static inline void drow(Layer*q,St*st,const int*id,int c,int32_t*o){int d=q->d;I a[4];for(int j=0;j<4;j++)a[j]=_mm512_setzero_si512();const int8_t*w[4];for(int j=0;j<4;j++)w[j]=q->Q+(long)id[j<c?j:0]*d;for(int t=0;t<st->n64;t++){int l=st->l64[t];I x=_mm512_load_si512(st->u8+l);a[0]=_mm512_dpbusd_epi32(a[0],x,_mm512_loadu_si512(w[0]+l));a[1]=_mm512_dpbusd_epi32(a[1],x,_mm512_loadu_si512(w[1]+l));a[2]=_mm512_dpbusd_epi32(a[2],x,_mm512_loadu_si512(w[2]+l));a[3]=_mm512_dpbusd_epi32(a[3],x,_mm512_loadu_si512(w[3]+l));}
  I s0=_mm512_add_epi32(_mm512_unpacklo_epi32(a[0],a[1]),_mm512_unpackhi_epi32(a[0],a[1])),s1=_mm512_add_epi32(_mm512_unpacklo_epi32(a[2],a[3]),_mm512_unpackhi_epi32(a[2],a[3]));I s=_mm512_add_epi32(_mm512_unpacklo_epi64(s0,s1),_mm512_unpackhi_epi64(s0,s1));__m256i y=_mm256_add_epi32(_mm512_castsi512_si256(s),_mm512_extracti64x4_epi64(s,1));_mm_storeu_si128((__m128i*)o,_mm_add_epi32(_mm256_castsi256_si128(y),_mm256_extracti128_si256(y,1)));}
static void Dwork(Layer*q,St*st,int a,int e){int d=q->d;int id[MAXN],c=0;
  if(q->r){int r=q->r+1;for(int i=a;i<e;i+=64){V h[4];for(int j=0;j<4;j++)h[j]=_mm512_loadu_ps(q->be+i+16*j);for(int t=0;t<r;t++){V z=_mm512_set1_ps(st->z[t]);const float*g=q->A+(long)t*q->n+i;for(int j=0;j<4;j++)h[j]=_mm512_fmadd_ps(z,_mm512_loadu_ps(g+16*j),h[j]);}for(int j=0;j<4;j++){__mmask16 m=_mm512_cmp_ps_mask(h[j],_mm512_setzero_ps(),_CMP_GT_OQ);while(m){int t=__builtin_ctz(m);m&=m-1;id[c++]=i+16*j+t;}}}}
  else for(int i=a;i<e;i++)id[c++]=i;
  seen+=c;int al[MAXN],n=0;for(int i=0;i<c;i+=4){int32_t o[4];int m=c-i<4?c-i:4;drow(q,st,id+i,m,o);for(int j=0;j<m;j++){int r=id[i+j];float u=(float)o[j]*st->sx*q->s[r]+(q->bu[r]+q->E[r]*st->nx+q->F[r]*st->nd);al[n]=r;n+=u>0;}}
  finished+=n;V sc=_mm512_set1_ps(1.f/65536);
  for(int i=0;i<n;i++){int r=al[i];const int8_t*Q=q->Q+(long)r*d;const int16_t*R=q->R+(long)r*d;V f0=_mm512_setzero_ps(),f1=f0;if(i+1<n){_mm_prefetch((const char*)(q->R+(long)al[i+1]*d),_MM_HINT_T0);_mm_prefetch((const char*)(q->R+(long)al[i+1]*d+32),_MM_HINT_T0);}
    #define DEC(l) _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(Q+(l)))),16),_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(R+(l))))))
    int t=0;for(;t+2<=st->nl;t+=2){int l0=st->ln[t],l1=st->ln[t+1];f0=_mm512_fmadd_ps(DEC(l0),_mm512_load_ps(st->x+l0),f0);f1=_mm512_fmadd_ps(DEC(l1),_mm512_load_ps(st->x+l1),f1);}if(t<st->nl){int l0=st->ln[t];f0=_mm512_fmadd_ps(DEC(l0),_mm512_load_ps(st->x+l0),f0);}
    float v=(float)((double)hs(_mm512_mul_ps(_mm512_add_ps(f0,f1),sc))*q->s[r]+q->b[r]);if(v>0)PUSH(r,v)}}
// ------------------------------------------------------------------ C: coarse picture first
// 32x32 cosine transform of each colour plane, using its even/odd symmetry (half the multiplications). Even coefficients first, then odd; q->perm accounts for that order.
static void Cprep(Layer*q,St*st){int ch=q->ch;float Y[MAXN] __attribute__((aligned(64)));const I rev=_mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);const float*De=q->D,*Do=q->D+256;     // De,Do: [t][16 coefficients]
  for(int c=0;c<ch;c++){V S0[16],S1[16],M0[16],M1[16];const V m0=_mm512_set1_ps(q->mix[c*ch]),m1=_mm512_set1_ps(q->mix[c*ch+1]),m2=_mm512_set1_ps(q->mix[c*ch+2]);const float*r=st->x,*g=r+1024,*bl=r+2048;
    #define MIX(o) _mm512_fmadd_ps(m0,_mm512_loadu_ps(r+(o)),_mm512_fmadd_ps(m1,_mm512_loadu_ps(g+(o)),_mm512_mul_ps(m2,_mm512_loadu_ps(bl+(o)))))
    for(int t=0;t<16;t++){V a0=MIX(t*32),a1=MIX(t*32+16),b0=MIX((31-t)*32),b1=MIX((31-t)*32+16);S0[t]=_mm512_add_ps(a0,b0);S1[t]=_mm512_add_ps(a1,b1);M0[t]=_mm512_sub_ps(a0,b0);M1[t]=_mm512_sub_ps(a1,b1);}
    float*o=Y+c*1024;
    for(int h=0;h<2;h++){const float*D=h?Do:De;const V*A0=h?M0:S0,*A1=h?M1:S1;for(int k=0;k<16;k+=4){V p0,p1,p2,p3,r0,r1,r2,r3;p0=p1=p2=p3=r0=r1=r2=r3=_mm512_setzero_ps();
        for(int t=0;t<16;t++){V u=A0[t],v=A1[t],w=_mm512_set1_ps(D[t*16+k]);p0=_mm512_fmadd_ps(w,u,p0);r0=_mm512_fmadd_ps(w,v,r0);w=_mm512_set1_ps(D[t*16+k+1]);p1=_mm512_fmadd_ps(w,u,p1);r1=_mm512_fmadd_ps(w,v,r1);w=_mm512_set1_ps(D[t*16+k+2]);p2=_mm512_fmadd_ps(w,u,p2);r2=_mm512_fmadd_ps(w,v,r2);w=_mm512_set1_ps(D[t*16+k+3]);p3=_mm512_fmadd_ps(w,u,p3);r3=_mm512_fmadd_ps(w,v,r3);}
        V P[4]={p0,p1,p2,p3},R[4]={r0,r1,r2,r3};float s[4][16] __attribute__((aligned(64))),m[4][16] __attribute__((aligned(64)));for(int j=0;j<4;j++){V z=_mm512_permutexvar_ps(rev,R[j]);_mm512_store_ps(s[j],_mm512_add_ps(P[j],z));_mm512_store_ps(m[j],_mm512_sub_ps(P[j],z));}
        V e0,e1,e2,e3,f0,f1,f2,f3;e0=e1=e2=e3=f0=f1=f2=f3=_mm512_setzero_ps();for(int t=0;t<16;t++){V x=_mm512_load_ps(De+t*16),y=_mm512_load_ps(Do+t*16);e0=_mm512_fmadd_ps(x,_mm512_set1_ps(s[0][t]),e0);e1=_mm512_fmadd_ps(x,_mm512_set1_ps(s[1][t]),e1);e2=_mm512_fmadd_ps(x,_mm512_set1_ps(s[2][t]),e2);e3=_mm512_fmadd_ps(x,_mm512_set1_ps(s[3][t]),e3);f0=_mm512_fmadd_ps(y,_mm512_set1_ps(m[0][t]),f0);f1=_mm512_fmadd_ps(y,_mm512_set1_ps(m[1][t]),f1);f2=_mm512_fmadd_ps(y,_mm512_set1_ps(m[2][t]),f2);f3=_mm512_fmadd_ps(y,_mm512_set1_ps(m[3][t]),f3);}
        float*w=o+(h*16+k)*32;_mm512_store_ps(w,e0);_mm512_store_ps(w+16,f0);_mm512_store_ps(w+32,e1);_mm512_store_ps(w+48,f1);_mm512_store_ps(w+64,e2);_mm512_store_ps(w+80,f2);_mm512_store_ps(w+96,e3);_mm512_store_ps(w+112,f3);}}}
  int d=q->d;for(int j=0;j<d;j+=16)_mm512_store_ps(st->y+j,_mm512_i32gather_ps(_mm512_loadu_si512(q->perm+j),Y,4));float tot=0;for(int g=0;g<q->G;g++){V s=_mm512_setzero_ps();for(int j=q->ed[g];j<q->ed[g+1];j+=16){V t=_mm512_sub_ps(_mm512_load_ps(st->y+j),_mm512_loadu_ps(q->mu+j));s=_mm512_fmadd_ps(t,t,s);}float f=hs(s);tot+=f;st->xn[g]=sqrtf(f);}st->nx=sqrtf(tot);}
static void Cwork(Layer*q,St*st,int a,int e){int c0=q->c0,G=q->G,n=q->n,td=q->d-c0;int al[MAXN],c=0;float p[MAXN];
  for(int i=a;i<e;i+=64){V h0=_mm512_loadu_ps(q->b+i),h1=_mm512_loadu_ps(q->b+i+16),h2=_mm512_loadu_ps(q->b+i+32),h3=_mm512_loadu_ps(q->b+i+48);const float*W=q->H+(long)i*c0;for(int t=0;t<c0;t++){V x=_mm512_set1_ps(st->y[t]);const float*w=W+t*64;h0=_mm512_fmadd_ps(x,_mm512_load_ps(w),h0);h1=_mm512_fmadd_ps(x,_mm512_load_ps(w+16),h1);h2=_mm512_fmadd_ps(x,_mm512_load_ps(w+32),h2);h3=_mm512_fmadd_ps(x,_mm512_load_ps(w+48),h3);}
    V hh[4]={h0,h1,h2,h3};for(int j=0;j<4;j++){int n0=i+16*j;V u=_mm512_fmadd_ps(_mm512_set1_ps(st->nx),_mm512_loadu_ps(q->sl+n0),_mm512_add_ps(hh[j],_mm512_loadu_ps(q->cm+n0)));for(int g=1;g<G;g++)u=_mm512_fmadd_ps(_mm512_set1_ps(st->xn[g]),_mm512_loadu_ps(q->wn+(long)g*n+n0),u);__mmask16 m=_mm512_cmp_ps_mask(u,_mm512_setzero_ps(),_CMP_GT_OQ);_mm512_storeu_ps(p+n0-a,hh[j]);while(m){int t=__builtin_ctz(m);m&=m-1;al[c++]=n0+t;}}}
  seen+=c;for(int g=1;g<G;g++){int c2=0,lo=q->ed[g]-c0,hi=q->ed[g+1]-c0;for(int i=0;i<c;i++){int r=al[i];const float*w=q->Tl+(long)r*td;if(i+2<c){const char*f=(const char*)(q->Tl+(long)al[i+2]*td+lo);_mm_prefetch(f,_MM_HINT_T0);_mm_prefetch(f+64,_MM_HINT_T0);_mm_prefetch(f+128,_MM_HINT_T0);_mm_prefetch(f+192,_MM_HINT_T0);}V s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;for(int j=lo;j<hi;j+=64){s0=_mm512_fmadd_ps(_mm512_loadu_ps(w+j),_mm512_loadu_ps(st->y+c0+j),s0);s1=_mm512_fmadd_ps(_mm512_loadu_ps(w+j+16),_mm512_loadu_ps(st->y+c0+j+16),s1);s2=_mm512_fmadd_ps(_mm512_loadu_ps(w+j+32),_mm512_loadu_ps(st->y+c0+j+32),s2);s3=_mm512_fmadd_ps(_mm512_loadu_ps(w+j+48),_mm512_loadu_ps(st->y+c0+j+48),s3);}
      float h=p[r-a]+hs(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));p[r-a]=h;if(g==G-1){if(h>0)PUSH(r,h)}else{float u=h+q->cm[(long)g*n+r]+st->nx*q->sl[r];for(int f=g+1;f<G;f++)u+=st->xn[f]*q->wn[(long)f*n+r];al[c2]=r;c2+=u>0;}}if(g<G-1)c=c2;}finished+=c;}
// ------------------------------------------------------------------ driver
static inline void prep(Layer*q,St*st){st->k2=0;if(q->kind=='Z')list(st,q->d);else if(q->kind=='P')Pprep(q,st);else if(q->kind=='D'){list(st,q->d);Dprep(q,st);}else Cprep(q,st);}
static inline void work(Layer*q,St*st,int a,int e){if(q->kind=='Z')Zwork(q,st,a,e);else if(q->kind=='P')Pwork(q,st,a,e);else if(q->kind=='D')Dwork(q,st,a,e);else Cwork(q,st,a,e);}
static inline void next(St*st){st->k=st->k2;memcpy(st->ix,st->ix2,4*st->k2);memcpy(st->v,st->v2,4*st->k2);st->listed=1;}
static inline void last(Layer*q,St*st,float*o){for(int i=0;i<q->n;i++){const float*w=q->W+(long)i*q->d;V s=_mm512_setzero_ps();int t=0;for(;t+16<=st->k;t+=16)s=_mm512_fmadd_ps(_mm512_i32gather_ps(_mm512_loadu_si512(st->ix+t),w,4),_mm512_loadu_ps(st->v+t),s);float h=hs(s);for(;t<st->k;t++)h+=w[st->ix[t]]*st->v[t];o[i]=h+q->b[i];}}
static float dotf(const float*a,const float*b,int d){V s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;int j=0;for(;j+64<=d;j+=64){s0=_mm512_fmadd_ps(_mm512_loadu_ps(a+j),_mm512_loadu_ps(b+j),s0);s1=_mm512_fmadd_ps(_mm512_loadu_ps(a+j+16),_mm512_loadu_ps(b+j+16),s1);s2=_mm512_fmadd_ps(_mm512_loadu_ps(a+j+32),_mm512_loadu_ps(b+j+32),s2);s3=_mm512_fmadd_ps(_mm512_loadu_ps(a+j+48),_mm512_loadu_ps(b+j+48),s3);}for(;j<d;j+=16){__mmask16 m=d-j>=16?0xffff:(1u<<(d-j))-1;s0=_mm512_fmadd_ps(_mm512_maskz_loadu_ps(m,a+j),_mm512_maskz_loadu_ps(m,b+j),s0);}return hs(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));}
// X float inputs [N][d], B the same as raw bytes (or NULL), O [N][classes]. bs = images handled together. Returns best microseconds per input.
double run(Net*N,const float*X,const uint8_t*B,int n,float*O,int bs,int reps,long long*st_out){int d=N->L[0].d,K=N->K,o=N->L[K-1].n;long sz=(sizeof(St)*(long)bs+(1<<21)-1)>>21<<21;St*S=aligned_alloc(1<<21,sz);madvise(S,sz,MADV_HUGEPAGE);memset(S,0,sizeof(St)*(long)bs);double best=1e18;
  for(int r=0;r<reps;r++){seen=finished=0;for(int l=0;l<8;l++)lt[l]=0;pt=0;double t=now();for(int i=0;i<n;i+=bs){int m=n-i<bs?n-i:bs;
      for(int j=0;j<m;j++){if(N->L[0].kind!='P'){memcpy(S[j].x,X+(long)(i+j)*d,4*d);memset(S[j].x+d,0,4*((64-d%64)%64));}      // clear the padding: layers of different widths share this buffer
      S[j].raw=B?B+(long)(i+j)*d:0;S[j].listed=0;}
      for(int l=0;l<K-1;l++){Layer*q=N->L+l;double t0=now();for(int j=0;j<m;j++)prep(q,S+j);if(!l)pt+=now()-t0;if(m==1)work(q,S,0,q->n);else if(q->kind=='P'&&q->n%32==0)Pbatch(q,S,m);else{int st=q->n<128?q->n:128;for(int a=0;a<q->n;a+=st)for(int j=0;j<m;j++)work(q,S+j,a,a+st<q->n?a+st:q->n);}for(int j=0;j<m;j++)next(S+j);lt[l]+=now()-t0;}
      for(int j=0;j<m;j++)last(N->L+K-1,S+j,O+(long)(i+j)*o);}
    t=(now()-t)/n;if(t<best)best=t;}
  if(st_out){st_out[0]=seen/n;st_out[1]=finished/n;}free(S);return best;}
double run_dense(Net*N,const float*X,int n,float*O,int reps){int d=N->L[0].d,K=N->K,o=N->L[K-1].n;static float buf[2][MAXN];double best=1e18;for(int r=0;r<reps;r++){double t=now();for(int i=0;i<n;i++){const float*in=X+(long)i*d;for(int l=0;l<K;l++){Layer*q=N->L+l;float*u=l==K-1?O+(long)i*o:buf[l&1];for(int j=0;j<q->n;j++){float h=dotf(q->W+(long)j*q->d,in,q->d)+q->b[j];u[j]=l<K-1&&h<0?0:h;}in=u;}}t=(now()-t)/n;if(t<best)best=t;}return best;}
int layer_size(){return sizeof(Layer);}
