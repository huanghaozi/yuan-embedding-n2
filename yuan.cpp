#include "encoder.h"
#include <thread>
#include <atomic>
#include <sstream>
#include <numeric>
#include <iomanip>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <linux/mempolicy.h>
#include <linux/prctl.h>
#include <asm/hwcap.h>
#include <unistd.h>
#include <iostream>

static void require(bool ok,string error){
    if(!ok){cerr<<error<<endl;exit(1);}
}
static bool contains_cpu(int node,int cpu){
    string path="/sys/devices/system/node/node"+to_string(node)+"/cpu"+to_string(cpu);
    return node<0 || access(path.c_str(),F_OK)==0;
}
static void pin(int cpu){
    cpu_set_t mask; CPU_ZERO(&mask);CPU_SET(cpu,&mask);
    require(!sched_setaffinity(0,sizeof mask,&mask),"CPU binding failed");
}
#include "stream.h"
static int selftest(){
    int8_t a[8*1024],b[8*1024];
    float s[8],w[8],bias[8]={},out[64],temp[1024],x[1024];
    for(int i=0;i<8;i++){
        for(int j=0;j<1024;j++)x[j]=((j*124+i*17)%255-127);
        s[i]=pack_row(x,a+i*8,1024,nullptr,temp);w[i]=1;
        for(int j=0;j<1024;j++){
            require(a[i*8+64*(j/8)+j%8]==x[j],"pack failed");
            b[i*8+64*(j/8)+j%8]=(j*15+i*31)%211-105;
        }
    }
    for(int block:{1024,512,256}){
        for(int h=0;h<1024;h+=block){
            auto f=block==1024?tile<true,true>:!h?tile<true,false>:h+block==1024?tile<false,true>:tile<false,false>;
            f(a+h*8,b+h*8,block,out,8,s,w,bias);
        }
        for(int i=0;i<8;i++)for(int j=0;j<8;j++){
            int ref=0;
            for(int k=0;k<1024;k++)ref+=((k*124+i*17)%255-127)*((k*15+j*31)%211-105);
            require(out[8*i+j]==ref,"int8 kernel mismatch");
        }
    }
    float z[8]={3,1,-1,-100,-3,4,5,100};float16_t p[8];
    softmax(z,p,7,8,temp);float sum=0;
    for(int i=0;i<7;i++)sum+=expf(z[i]*.125f);
    for(int i=0;i<8;i++)require(abs(float(p[i])-(i==7?0:expf(z[i]*.125f)/sum))<.0003f,"softmax failed");
    cout<<"INT8 pack, SMMLA, blocked accumulation and masked softmax passed\n";
    return 0;
}
static int number(const string& s,int lo,int hi){
    size_t pos;int i=stoi(s,&pos);
    require(pos==s.size()&&i>=lo&&i<=hi,"invalid numeric argument "+s);return i;
}
int main(int argc,char**argv)try{
    string path="yuan.q8",input="full.ids",output,trace;
    int workers=1,threads=1,repeat=1,warmup=0,width=4096,node=-1;
    bool full=false,streaming=false,mean_only=true;Params cfg;
    vector<int> requested;
    for(int i=1;i<argc;i++){
        string key=argv[i];
        auto value=[&](){require(++i<argc,"missing "+key);return string(argv[i]);};
        if(key=="--test")return selftest();
        else if(key=="--stream")streaming=true;
        else if(key=="--output-space"){
            string space=value();
            require(space=="projected"||space=="gguf-mean","invalid output space");
            mean_only=space=="gguf-mean";
        }
        else if(key=="--cpus"){
            istringstream list(value());
            for(string s;getline(list,s,',');)requested.push_back(number(s,0,CPU_SETSIZE-1));
            require(!requested.empty(),"empty CPU list");
        }
        else if(key=="--model")path=value();
        else if(key=="--ids")input=value();
        else if(key=="--out")output=value();
        else if(key=="--trace")trace=value();
        else if(key=="--node")node=number(value(),0,1023);
        else if(key=="--workers")workers=number(value(),1,64);
        else if(key=="--threads")threads=number(value(),1,16);
        else if(key=="--repeat")repeat=number(value(),1,100000);
        else if(key=="--warmup")warmup=number(value(),0,1000);
        else if(key=="--ff")width=number(value(),2560,4096);
        else if(key=="--block")cfg.block=number(value(),8,512);
        else if(key=="--kc")cfg.kc=number(value(),0,4096);
        else if(key=="--pv"){cfg.pv=number(value(),8,16);require(cfg.pv==8||cfg.pv>=15,"pv must be 8, 15 or 16");}
        else if(key=="--profile")cfg.profile=true;
        else if(key=="--full")full=true;
        else throw runtime_error("unknown option "+key);
    }
    require(cfg.kc%8==0 && cfg.block%8==0,"kc and block must be multiples of 8");
    require(find(begin(widths),end(widths),width)!=end(widths),"bad FFN width");
    cpu_set_t mask; CPU_ZERO(&mask);
    require(!sched_getaffinity(0,sizeof mask,&mask),"cannot get CPU mask");
    vector<int> cpus;
    for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&mask)&&contains_cpu(node,i))cpus.push_back(i);
    if(!requested.empty()){
        for(int cpu:requested){
            require(find(cpus.begin(),cpus.end(),cpu)!=cpus.end(),"CPU outside requested node or cpuset");
            require(count(requested.begin(),requested.end(),cpu)==1,"duplicate CPU");
        }
        cpus=move(requested);
    }
    require(workers*threads<=int(cpus.size()),"not enough permitted CPUs in requested node");
    cpus.resize(workers*threads);
    if(node>=0){
        array<unsigned long,16> bits{},observed{};
        bits[node/64]=1ul<<(node%64);
        require(!syscall(SYS_set_mempolicy,MPOL_BIND,bits.data(),1024ul),
                "NUMA memory binding failed on node "+to_string(node));
        int policy=-1;
        require(!syscall(SYS_get_mempolicy,&policy,observed.data(),1024ul,nullptr,0ul)
                && policy==MPOL_BIND && observed==bits,"cannot verify MPOL_BIND on node "+to_string(node));
    }
    pin(cpus[0]);
    Model net(path,width);
    net.mean_only=mean_only;
    if(streaming)return serve_stream(net,cpus,workers,threads,cfg,node);
    vector<vector<int>> rows;
    ifstream fin(input);require(bool(fin),"cannot open input ids");
    for(string line;getline(fin,line);){
        istringstream stream(line);vector<int> ids;
        for(string word;stream>>word;)ids.push_back(number(word,1,V-1));
        require(ids.size()>=2&&ids.size()<=512&&ids.front()==101&&ids.back()==102,"invalid length or special tokens");
        require(!full||ids.size()==512,"--full requires 512 non-padding tokens");
        rows.push_back(move(ids));
    }
    require(!rows.empty()&&rows.size()*repeat<=1000000,"empty or oversized job");
    const int count=int(rows.size())*repeat;
    struct Event{double start,stop;int worker;};
    vector<Event> events(count);
    vector<float> result(size_t(count)*D);
    vector<unique_ptr<Group>> groups;
    vector<thread> pool;
    vector<array<double,6>> profiles(cpus.size());
    for(int i=0;i<workers;i++)groups.emplace_back(new Group(net,threads));
    atomic<int> next{0};double start=0;
    barrier ready(int(cpus.size()),[&]()noexcept{start=seconds();});
    for(int i=0;i<int(cpus.size());i++)pool.emplace_back([&,i](){
        pin(cpus[i]);int worker=i/threads,tid=i%threads;auto &g=*groups[worker];
        Scratch local(cfg);
        float dry[D];
        for(int z=0;z<warmup;z++)g.forward(rows[(worker+z)%rows.size()],dry,tid,local);
        fill_n(local.times,6,0.);
        ready.arrive_and_wait();
        while(true){
            if(!tid)g.job=next.fetch_add(1,memory_order_relaxed);
            g.wait();int j=g.job;
            if(j>=count)break;
            if(!tid)events[j].start=seconds();
            g.forward(rows[j%rows.size()],result.data()+size_t(j)*D,tid,local);
            if(!tid){events[j].stop=seconds();events[j].worker=worker;}
        }
        copy_n(local.times,6,profiles[i].begin());
    });
    for(auto &t:pool)t.join();
    double endtime=start;
    vector<double> ms;size_t total=0;double checksum=0;
    ofstream log;
    if(!trace.empty()){log.open(trace);require(bool(log),"trace open failed");log<<"job,worker,tokens,start_s,end_s\n"<<fixed<<setprecision(9);}
    for(int j=0;j<count;j++){
        auto &e=events[j];int len=rows[j%rows.size()].size();
        total+=len; endtime=max(endtime,e.stop);ms.push_back((e.stop-e.start)*1e3);
        checksum+=result[size_t(j)*D+j%D];
        if(!trace.empty())log<<j<<','<<e.worker<<','<<len<<','<<e.start-start<<','<<e.stop-start<<'\n';
    }
    if(!trace.empty()){log.close();require(bool(log),"trace write failed");}
    if(!output.empty()){
        ofstream f(output,ios::binary);f.write((char*)result.data(),result.size()*4);f.close();
        require(bool(f),"output write failed");
    }
    sort(ms.begin(),ms.end());
    auto pct=[&](double p){return ms[size_t(ceil(count*p))-1];};
    double sec=endtime-start;
    cout<<fixed<<setprecision(7)<<"{\"node\":"<<node<<",\"workers\":"<<workers<<",\"threads\":"<<threads
      <<",\"block\":"<<cfg.block<<",\"kc\":"<<cfg.kc<<",\"pv\":"<<cfg.pv<<",\"ff\":"<<width<<",\"n\":"<<count
      <<",\"warmup_per_worker\":"<<warmup<<",\"tokens\":"<<total<<",\"seconds\":"<<sec<<",\"rps\":"<<count/sec
      <<",\"tok_s\":"<<total/sec<<",\"p50_ms\":"<<pct(.5)<<",\"p95_ms\":"<<pct(.95)
      <<",\"checksum\":"<<checksum<<",\"cpus\":[";
    for(size_t i=0;i<cpus.size();i++)cout<<(i?",":"")<<cpus[i];
    cout<<"]";
    if(cfg.profile){
        cout<<",\"stage_pct\":[";
        for(int j=0;j<6;j++){
            double v=0;for(auto &p:profiles)v+=p[j];
            cout<<(j?",":"")<<v*100/(sec*cpus.size());
        }
        cout<<"]";
    }
    cout<<"}\n";
    return 0;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
