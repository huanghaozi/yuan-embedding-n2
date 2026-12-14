#pragma once
#include "kernels.h"

// Signed radix-128 representation of the stabilized exponentials. The second
// digit keeps probabilities below 1/254 of the peak, important for long texts.
template<bool Fine>
static inline void probs8(const float* p,int8_t* hi,int8_t* lo,float& scale,int len,int n){
    F mx=f4(-1e30f);int j=0;
    for(;j+4<=len;j+=4)mx=vmaxq_f32(mx,ld(p+j));
    float top=vmaxvq_f32(mx);
    for(;j<len;j++)top=std::max(top,p[j]);
    I sum={};
    for(int a=0;a<n;a+=8){
        I high[2],low[2];
        #pragma GCC unroll 2
        for(int b=0;b<2;b++){
            int i=a+4*b;
            F z=vmulq_n_f32(vsubq_f32(ld(p+i),f4(top)),.125f);
            F e=vmulq_n_f32(eneg(vminq_f32(z,f4(0))),127.f);
            if(i+4>len){
                I pos={i,i+1,i+2,i+3};
                e=vbslq_f32(vcltq_s32(pos,vdupq_n_s32(len)),e,f4(0));
            }
            high[b]=vcvtnq_s32_f32(e);
            if(Fine){
                low[b]=vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(e,vcvtq_f32_s32(high[b])),128));
                sum=vaddq_s32(sum,vaddq_s32(vshlq_n_s32(high[b],7),low[b]));
            }else sum=vaddq_s32(sum,high[b]);
        }
        vst1_s8(hi+a*8,vmovn_s16(vcombine_s16(vmovn_s32(high[0]),vmovn_s32(high[1]))));
        if(Fine)vst1_s8(lo+a*8,vmovn_s16(vcombine_s16(vmovn_s32(low[0]),vmovn_s32(low[1]))));
    }
    scale=(Fine?128.f:1.f)/vaddvq_s32(sum);
}

// Transpose 8x8 quantized V in registers to make 8 output-channel pairs.
static inline void pack_v(const float* v,int stride,int8_t* dst,float* scale,int n){
    for(int j=0;j<64;j+=8){
        F ma=f4(1e-10f),mb=ma;
        for(int i=0;i<n;i++){
            auto x=v+i*stride+j;
            ma=vmaxq_f32(ma,vabsq_f32(ld(x)));mb=vmaxq_f32(mb,vabsq_f32(ld(x+4)));
        }
        st(scale+j,vmulq_n_f32(ma,1.f/127));st(scale+j+4,vmulq_n_f32(mb,1.f/127));
        F a=vdivq_f32(f4(127.f),ma),b=vdivq_f32(f4(127.f),mb);
        for(int i=0;i<n;i+=8){
            int8x8_t rows[8];
            #pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto x=v+(i+k)*stride+j;
                auto u=vmovn_s32(vcvtnq_s32_f32(vmulq_f32(ld(x),a)));
                auto t=vmovn_s32(vcvtnq_s32_f32(vmulq_f32(ld(x+4),b)));
                rows[k]=vmovn_s16(vcombine_s16(u,t));
            }
            auto t0=vtrn_s8(rows[0],rows[1]),t1=vtrn_s8(rows[2],rows[3]);
            auto t2=vtrn_s8(rows[4],rows[5]),t3=vtrn_s8(rows[6],rows[7]);
            auto out=dst+j*n+i*8;
            #pragma GCC unroll 2
            for(int z=0;z<2;z++){
                auto u=vtrn_s16(vreinterpret_s16_s8(t0.val[z]),vreinterpret_s16_s8(t1.val[z]));
                auto w=vtrn_s16(vreinterpret_s16_s8(t2.val[z]),vreinterpret_s16_s8(t3.val[z]));
                #pragma GCC unroll 2
                for(int h=0;h<2;h++){
                    auto a2=vtrn_s32(vreinterpret_s32_s16(u.val[h]),vreinterpret_s32_s16(w.val[h]));
                    vst1_s8(out+8*(z+h*2),vreinterpret_s8_s32(a2.val[0]));
                    vst1_s8(out+8*(z+h*2+4),vreinterpret_s8_s32(a2.val[1]));
                }
            }
        }
    }
}
struct PV{
    int8_t v[512*64],p[8*512],q[8*512];
    float vs[64],ps[8],part[8*64];
    template<bool Fine>
    void run(const float* score,float* out,int len,int n,int stride){
        for(int i=0;i<8;i++)probs8<Fine>(score+i*n,p+i*8,q+i*8,ps[i],len,n);
        for(int j=0;j<64;j+=8){
            tile<true,true>(p,v+j*n,n,out+j,stride,ps,vs+j,nullptr);
            if(Fine)tile<true,true>(q,v+j*n,n,part+j,64,ps,vs+j,nullptr);
        }
        if(Fine)for(int i=0;i<8;i++)for(int j=0;j<64;j+=4){
            auto y=out+i*stride+j;
            st(y,vfmaq_n_f32(ld(y),ld(part+i*64+j),1.f/128));
        }
    }
};
