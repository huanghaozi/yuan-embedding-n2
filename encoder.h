#pragma once
#include "kernels.h"
#include "attention.h"
#include <barrier>
#include <fstream>
#include <string>
#include <vector>
#include <array>
#include <chrono>
#include <memory>
#include <cstdio>
#include <cstring>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
static inline double seconds(){
    return chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

constexpr int D=1024, V=21128, L=24, FFD=4096, MAXLEN=512;
constexpr int widths[]={4096,3840,3584,3072,2560};
struct Reader {
    unique_ptr<char[]> buf;
    size_t size=0,off=64;
    explicit Reader(const string& path){
        ifstream f(path,ios::binary|ios::ate);
        if(!f||f.tellg()!=333257312)throw runtime_error("bad yuan.q8 size or file missing");
        size=f.tellg();buf.reset(new char[size]);f.seekg(0);
        if(!f.read(buf.get(),size)||memcmp(buf.get(),"YUAN8N24",8))throw runtime_error("bad yuan.q8 header");
    }
    template<class T=float> const T* get(size_t n){
        auto p=buf.get()+off;off+=sizeof(T)*n;
        if(off>size)throw runtime_error("short file");
        return reinterpret_cast<const T*>(p);
    }
};
struct Linear {
    const float *inv,*scale,*bias;
    const int8_t *w;
    int stride;
    void load(Reader& r,int n,int k){
        inv=r.get(k);scale=r.get(n);bias=r.get(n);w=r.get<int8_t>(n*k);stride=k;
    }
};
struct Norm{
    const float *g,*b;
    void load(Reader& r){g=r.get(D); b=r.get(D);}
    void apply(float* x,const float* residual=nullptr)const{
        F sum=f4(0),sq=f4(0);
        for(int j=0;j<D;j+=4){
            F v=ld(x+j);
            if(residual){v=vaddq_f32(v,ld(residual+j));st(x+j,v);}
            sum=vaddq_f32(sum,v);sq=vfmaq_f32(sq,v,v);
        }
        float mu=vaddvq_f32(sum)/D;
        float inv=1.f/sqrtf(max(vaddvq_f32(sq)/D-mu*mu,0.f)+1e-12f);
        for(int j=0;j<D;j+=4){
            F v=vmulq_n_f32(vsubq_f32(ld(x+j),f4(mu)),inv);
            st(x+j,vfmaq_f32(ld(b+j),v,ld(g+j)));
        }
    }
};
struct Layer{
    Linear qkv,att,up,down;
    Norm a,b;
    float adjusted[D];
    void load(Reader& r,int width){
        qkv.load(r,3*D,D);att.load(r,D,D);a.load(r);
        up.load(r,FFD,D);down.load(r,D,FFD);
        for(int i=1;i<5;i++){
            auto corr=r.get(D);
            if(width==widths[i]){
                for(int j=0;j<D;j++)adjusted[j]=down.bias[j]+corr[j];
                down.bias=adjusted;
            }
        }
        b.load(r);
    }
};
struct Model{
    Reader mem;
    const float *wordscale,*pos,*proj,*bias;
    const int8_t* word;
    Norm embed;
    Layer layers[L];
    int width;
    bool mean_only=false;
    Model(const string& path,int w):mem(path),width(w){
        wordscale=mem.get(V); word=mem.get<int8_t>(V*D);
        pos=mem.get(MAXLEN*D);embed.load(mem);
        for(auto &l:layers)l.load(mem,width);
        proj=mem.get(D*D);bias=mem.get(D);
        if(mem.off!=mem.size)throw runtime_error("bad weight layout");
    }
    void init(float* y,int id,int i)const{
        float s=wordscale[id];
        for(int j=0;j<D;j++)y[j]=word[id*D+j]*s+pos[i*D+j];
        embed.apply(y);
    }
    void finish(const float* x,int len,float* out,bool raw)const{
        alignas(64) float pooled[D]={};
        for(int i=0;i<len;i++)for(int j=0;j<D;j++)pooled[j]+=x[i*D+j];
        for(auto &v:pooled)v/=len;
        double ss=0;
        // The Yuan BERT GGUF has mean pooling but no Sentence Transformers Dense head.
        if(mean_only){
            for(int i=0;i<D;i++){
                out[i]=pooled[i];
                ss+=double(out[i])*out[i];
            }
        }else{
            for(int i=0;i<D;i++){
                F acc=f4(0);
                for(int j=0;j<D;j+=4)acc=vfmaq_f32(acc,ld(proj+i*D+j),ld(pooled+j));
                out[i]=vaddvq_f32(acc)+bias[i];
                ss+=double(out[i])*out[i];
            }
        }
        if(!(ss>0 && ss<1e30))throw runtime_error("invalid embedding");
        if(raw)return; // llama.cpp embd_normalize=-1 returns the actual projection
        float norm=1./sqrt(ss);
        for(int i=0;i<D;i++)out[i]*=norm;
    }
};

struct Params{
    int block=64,kc=0,pv=16;
    bool profile=false;
};
struct Scratch{
    vector<float> tmp,mid,wide,as;
    vector<int8_t> a;
    // Each attention head owns its local panels. No 16x512x512 score tensor.
    alignas(64) int8_t q[MAXLEN*64],k[MAXLEN*64];
    float qs[MAXLEN],ks[MAXLEN],score[8*MAXLEN];
    float16_t val[MAXLEN*64],prob[8*MAXLEN];
    PV fast;
    double times[6]={};
    Params cfg;
    explicit Scratch(Params p):tmp(FFD),mid(p.block*D),wide(p.block*FFD),as(p.block),a(p.block*FFD),cfg(p){}
    void gemm(const Linear& lin,const float* x,float* dst,int m,int n,int k){
        for(int i=0;i<m;i++){
            as[i]=pack_row(x+i*k,a.data()+(i/8)*8*k+(i%8)*8,k,lin.inv,tmp.data());
        }
        int chunk=cfg.kc?min(cfg.kc,k):k;
        // Keep a panel of output in private cache while streaming the K blocks.
        for(int j0=0;j0<n;j0+=128){
            for(int h=0;h<k;h+=chunk){
                int l=min(chunk,k-h);
                auto run=[&]<bool Init,bool Final>(){
                    for(int j=j0;j<min(n,j0+128);j+=8){
                        auto b=lin.w+j*lin.stride+h*8;
                        for(int i=0;i<m;i+=8){
                            tile<Init,Final>(a.data()+i*k+h*8,b,l,dst+i*n+j,n,as.data()+i,lin.scale+j,lin.bias+j);
                        }
                    }
                };
                if(!h && l==k)run.template operator()<true,true>();
                else if(!h)run.template operator()<true,false>();
                else if(h+l==k)run.template operator()<false,true>();
                else run.template operator()<false,false>();
            }
        }
    }
    void attention(const float* qkv,float* out,int len,int padded,int head){
        for(int i=0;i<padded;i++){
            auto src=qkv+3*D*i+head*64;
            int off=(i/8)*512+(i%8)*8;
            qs[i]=pack_row(src,q+off,64,nullptr,nullptr);
            ks[i]=pack_row(src+D,k+off,64,nullptr,nullptr);
            if(cfg.pv==16)for(int j=0;j<64;j+=4)vst1_f16(val+i*64+j,vcvt_f16_f32(ld(src+2*D+j)));
        }
        if(cfg.pv!=16)pack_v(qkv+2*D+head*64,3*D,fast.v,fast.vs,padded);
        for(int i=0;i<padded;i+=8){
            for(int j=0;j<padded;j+=8)
                tile<true,true>(q+i*64,k+j*64,64,score+j,padded,qs+i,ks+j,nullptr);
            auto y=out+i*D+head*64;
            if(cfg.pv==8)fast.run<false>(score,y,len,padded,D);
            else if(cfg.pv==15)fast.run<true>(score,y,len,padded,D);
            else{
                for(int z=0;z<8;z++)softmax(score+z*padded,prob+z*padded,len,padded,tmp.data());
                pv8(prob,val,padded,y,D);
            }
        }
    }
};
// Each span occupies complete 8-token panels, matching a standalone forward
// including the padding used when computing per-channel value scales.
struct Span {
    const int* ids;
    int len,base;
    bool raw=false;
    int padded()const{return (len+7)/8*8;}
};
struct Group{
    const Model& model;
    vector<float> x,qkv,context;
    int threads;
    barrier<> sync;
    int job=-1;
    explicit Group(const Model& net,int t):model(net),x(MAXLEN*D),qkv(MAXLEN*D*3),context(MAXLEN*D),threads(t),sync(t){}
    void wait(){if(threads>1)sync.arrive_and_wait();}
    // Partition tokens by 8-row panels. The only cross-thread work per layer
    // is a transpose of the partition from tokens to attention heads and back.
    void forward(const vector<int>& ids,float* out,int tid,Scratch& s){
        Span one{ids.data(),int(ids.size()),0};
        forward_packed(&one,1,out,tid,s);
    }
    void forward_packed(const Span* spans,int count,float* out,int tid,Scratch& s){
        const int n=spans[count-1].base+spans[count-1].padded();
        const int first=n/8*tid/threads*8,last=n/8*(tid+1)/threads*8;
        for(int z=0;z<count;z++){
            const auto& seg=spans[z];
            for(int i=max(first,seg.base);i<min(last,seg.base+seg.padded());i++){
                int pos=i-seg.base;
                model.init(x.data()+i*D,pos<seg.len?seg.ids[pos]:0,pos);
            }
        }
        int block=s.cfg.block,ff=model.width;
        double lasttime=s.cfg.profile?seconds():0;
        auto mark=[&](int stage){
            if(s.cfg.profile){double now=seconds();s.times[stage]+=now-lasttime;lasttime=now;}
        };
        for(auto &l:model.layers){
            for(int i=first;i<last;i+=block)
                s.gemm(l.qkv,x.data()+i*D,qkv.data()+i*D*3,min(block,last-i),D*3,D);
            mark(0); wait();
            for(int z=0;z<count;z++){
                const auto& seg=spans[z];
                for(int h=tid;h<16;h+=threads)
                    s.attention(qkv.data()+seg.base*D*3,context.data()+seg.base*D,seg.len,seg.padded(),h);
            }
            mark(1); wait();
            for(int i=first;i<last;i+=block){
                int m=min(block,last-i);
                auto a=x.data()+i*D,b=s.mid.data(),c=s.wide.data();
                s.gemm(l.att,context.data()+i*D,b,m,D,D);
                for(int j=0;j<m;j++)l.a.apply(b+j*D,a+j*D);
                mark(2);
                s.gemm(l.up,b,c,m,ff,D);
                mark(3);
                for(int j=0;j<m*ff;j+=4)st(c+j,gelu4(ld(c+j)));
                mark(4);
                s.gemm(l.down,c,a,m,D,ff);
                for(int j=0;j<m;j++)l.b.apply(a+j*D,b+j*D);
                mark(5);
            }
        }
        wait();
        for(int z=tid;z<count;z+=threads)
            model.finish(x.data()+spans[z].base*D,spans[z].len,out+z*D,spans[z].raw);
        wait();
    }
};
