#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#if defined(N2)
#include <arm_sve.h>
#include <arm_neon_sve_bridge.h>
static_assert(__ARM_FEATURE_SVE_BITS==128);
#endif

// A panel contains 8 rows, each K step holds 4 pairs of 8-byte fragments.
// B has the same layout for 8 output channels. MMLA sums four 2x2 products.
using F=float32x4_t;
using I=int32x4_t;
using H=float16x8_t;
#if defined(N2) && !defined(ASIMD_MM)
using BV=svint8_t __attribute__((arm_sve_vector_bits(128)));
using IV=svint32_t __attribute__((arm_sve_vector_bits(128)));
static inline BV loadb(const int8_t* p){return svld1_s8(svptrue_b8(),p);}
static inline IV mm(IV c,BV a,BV b){return svmmla_s32(c,a,b);}
static inline I as_i(IV c){return svget_neonq_s32(c);}
#else
using BV=int8x16_t;
using IV=int32x4_t;
static inline BV loadb(const int8_t* p){return vld1q_s8(p);}
static inline IV mm(IV c,BV a,BV b){return vmmlaq_s32(c,a,b);}
static inline I as_i(IV c){return c;}
#endif
static inline F f4(float x){return vdupq_n_f32(x);}
static inline F ld(const float* p){return vld1q_f32(p);}
static inline void st(float* p,F v){vst1q_f32(p,v);}

template<bool Init,bool Final>
__attribute__((noinline)) static void tile(const int8_t* __restrict a, const int8_t* __restrict b,
        int k,float* __restrict y,int stride,const float* xs,const float* ws,const float* bias){
    IV c[4][4]={};
    do {
        BV a0=loadb(a),a1=loadb(a+16),a2=loadb(a+32),a3=loadb(a+48);
        #pragma GCC unroll 4
        for(int j=0;j<4;j++){
            BV bj=loadb(b+j*16);
            c[0][j]=mm(c[0][j],a0,bj); c[1][j]=mm(c[1][j],a1,bj);
            c[2][j]=mm(c[2][j],a2,bj); c[3][j]=mm(c[3][j],a3,bj);
        }
        a+=64;b+=64;
    } while((k-=8)!=0);
    // Each register holds [r0c0,r0c1,r1c0,r1c1]. Accumulate in int32 until last K block.
    for(int i=0;i<4;i++){
        for(int j=0;j<2;j++){
            int64x2_t u=vreinterpretq_s64_s32(as_i(c[i][j*2]));
            int64x2_t v=vreinterpretq_s64_s32(as_i(c[i][j*2+1]));
            I lo=vreinterpretq_s32_s64(vzip1q_s64(u,v)),hi=vreinterpretq_s32_s64(vzip2q_s64(u,v));
            float *p=y+i*2*stride+4*j;
            if(!Init){
                lo=vaddq_s32(lo,vreinterpretq_s32_f32(ld(p)));
                hi=vaddq_s32(hi,vreinterpretq_s32_f32(ld(p+stride)));
            }
            if(Final){
                F w=ld(ws+4*j),d=bias?ld(bias+4*j):f4(0);
                st(p,vfmaq_f32(d,vcvtq_f32_s32(lo),vmulq_n_f32(w,xs[2*i])));
                st(p+stride,vfmaq_f32(d,vcvtq_f32_s32(hi),vmulq_n_f32(w,xs[2*i+1])));
            }else{
                st(p,vreinterpretq_f32_s32(lo)); st(p+stride,vreinterpretq_f32_s32(hi));
            }
        }
    }
}

static inline int8x8_t narrow8(const float *p,F inv){
#if defined(N2)
    auto pg=svptrue_b32();
    auto v=svset_neonq_f32(svundef_f32(),inv);
    auto x=svrintn_f32_x(pg,svmul_f32_x(pg,svld1_f32(pg,p),v));
    auto y=svrintn_f32_x(pg,svmul_f32_x(pg,svld1_f32(pg,p+4),v));
    auto a=svqxtnb_s32(svcvt_s32_f32_x(pg,x));
    auto b=svqxtnb_s32(svcvt_s32_f32_x(pg,y));
    auto bytes=svqxtnb_s16(svuzp1_s16(a,b));
    return vget_low_s8(svget_neonq_s8(svuzp1_s8(bytes,bytes)));
#else
    auto u=vmovn_s32(vcvtnq_s32_f32(vmulq_f32(ld(p),inv)));
    auto v=vmovn_s32(vcvtnq_s32_f32(vmulq_f32(ld(p+4),inv)));
    return vmovn_s16(vcombine_s16(u,v));
#endif
}

// One dynamic scale per token, no block metadata in the inner product.
static inline float pack_row(const float *x,int8_t* p,int k,const float *smooth,float *tmp){
    F m0=f4(1e-10f),m1=m0;
    for(int j=0;j<k;j+=8){
        F a=ld(x+j),b=ld(x+j+4);
        if(smooth){
            a=vmulq_f32(a,ld(smooth+j)); b=vmulq_f32(b,ld(smooth+j+4));
            st(tmp+j,a);st(tmp+j+4,b);
        }
        m0=vmaxq_f32(m0,vabsq_f32(a));m1=vmaxq_f32(m1,vabsq_f32(b));
    }
    float mx=vmaxvq_f32(vmaxq_f32(m0,m1));
    F inv=f4(127.f/mx);
    if(smooth)x=tmp;
    for(int j=0;j<k;j+=8) vst1_s8(p+8*j,narrow8(x+j,inv));
    return mx*(1.f/127);
}

// Negative exponential for stabilized softmax and GELU. Range reduction to +/- ln(2)/2.
static inline F eneg(F x){
    x=vmaxq_f32(x,f4(-80));
#if defined(N2)
    // Bias encodes a 7-bit exponent and a 6-bit table index for FEXPA.
    F z=vfmaq_n_f32(f4(196735.f),x,1.442695041f);
    auto bits=svset_neonq_u32(svundef_u32(),vreinterpretq_u32_f32(z));
    F base=svget_neonq_f32(svexpa_f32(bits));
    F r=vfmsq_n_f32(x,vsubq_f32(z,f4(196735.f)),.69314718056f);
    return vfmaq_f32(base,base,r);
#else
    F n=vrndnq_f32(vmulq_n_f32(x,1.442695041f));
    F u=vfmsq_n_f32(x,n,0.69314718056f);
    F z=vfmaq_n_f32(f4(1.f/6),u,1.f/24);
    z=vfmaq_f32(f4(.5f),z,u); z=vfmaq_f32(f4(1),z,u);z=vfmaq_f32(f4(1),z,u);
    I e=vshlq_n_s32(vcvtq_s32_f32(n),23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(z),e));
#endif
}
static inline F gelu4(F x){
    F t=vmulq_f32(vabsq_f32(x),vfmaq_n_f32(f4(-1.59576912f),vmulq_f32(x,x),-.071354816f));
    F e=eneg(t),den=vaddq_f32(f4(1),e),r=vrecpeq_f32(den);
    r=vmulq_f32(r,vrecpsq_f32(den,r));
    return vmulq_f32(vmulq_f32(x,r),vbslq_f32(vcltq_f32(x,f4(0)),e,f4(1)));
}

static inline void softmax(const float* p,float16_t* out,int len,int padded,float* scratch){
    F mx=f4(-1e30f); int j=0;
    for(;j+4<=len;j+=4)mx=vmaxq_f32(mx,ld(p+j));
    float top=vmaxvq_f32(mx);
    for(;j<len;j++)top=std::max(top,p[j]);
    F sum=f4(0);
    for(int a=0;a<padded;a+=4){
        F z=vmulq_n_f32(vsubq_f32(ld(p+a),f4(top)),.125f);
        F e=eneg(vminq_f32(z,f4(0)));
        if(a+4>len){
            int32x4_t pos={a,a+1,a+2,a+3};
            e=vbslq_f32(vcltq_s32(pos,vdupq_n_s32(len)),e,f4(0));
        }
        st(scratch+a,e);sum=vaddq_f32(sum,e);
    }
    F inv=f4(1/vaddvq_f32(sum));
    for(int a=0;a<padded;a+=4)vst1_f16(out+a,vcvt_f16_f32(vmulq_f32(ld(scratch+a),inv)));
}

// Multiply 8 probability rows by V. Split reductions into 64-key blocks, sum blocks in FP32.
static inline void pv8(const float16_t* prob,const float16_t* val,int n,float* y,int stride){
    for(int col=0;col<64;col+=16){
        for(int k=0;k<n;k+=64){
            H s[8][2]={};
            for(int j=k;j<std::min(k+64,n);j++){
                H a=vld1q_f16(val+j*64+col),b=vld1q_f16(val+j*64+col+8);
                #pragma GCC unroll 8
                for(int r=0;r<8;r++){
                    auto p=prob[r*n+j];
                    s[r][0]=vfmaq_n_f16(s[r][0],a,p);
                    s[r][1]=vfmaq_n_f16(s[r][1],b,p);
                }
            }
            for(int r=0;r<8;r++)for(int j=0;j<2;j++){
                float* dst=y+r*stride+col+j*8;
                F lo=vcvt_f32_f16(vget_low_f16(s[r][j])),hi=vcvt_f32_f16(vget_high_f16(s[r][j]));
                if(k){lo=vaddq_f32(lo,ld(dst)); hi=vaddq_f32(hi,ld(dst+4));}
                st(dst,lo);st(dst+4,hi);
            }
        }
    }
}
