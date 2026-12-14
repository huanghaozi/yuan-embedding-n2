#pragma once
#include <mutex>

// Private little-endian stdin/stdout transport. One frame goes to one team.
// Read: u32 ticket, u32 count, repeated [u16 length, u16 token_ids[length]].
// Bit 15 of length requests unnormalized projection output for this item.
// Write: u32 ticket, u32 count, followed by count * 1024 fp32.
// The input lock is released before inference. Teams can finish out of order.
struct Packet {
    uint32_t header[2]{};
    int ids[MAXLEN];
    Span spans[64];
    float out[64*D];
    bool read_job(){
        if(fread(header,1,sizeof header,stdin)!=sizeof header){
            if(feof(stdin))return false;
            throw runtime_error("worker read failed");
        }
        if(header[1]<1||header[1]>64)throw runtime_error("invalid job size");
        int base=0;
        for(unsigned i=0;i<header[1];++i){
            uint16_t len,buffer[MAXLEN];
            if(fread(&len,2,1,stdin)!=1)throw runtime_error("missing length");
            bool raw=(len&0x8000)!=0;
            len&=0x7fff;
            if(len<2||len>MAXLEN||base+len>MAXLEN||
               fread(buffer,2,len,stdin)!=len||buffer[0]!=101||buffer[len-1]!=102)
                throw runtime_error("invalid job input");
            for(int j=0;j<len;++j){
                if(buffer[j]<1||buffer[j]>=V)throw runtime_error("bad token");
                ids[base+j]=buffer[j];
            }
            spans[i]={ids+base,len,base,raw};
            base+=spans[i].padded();
        }
        return true;
    }
    void write_job(){
        if(fwrite(header,1,sizeof header,stdout)!=sizeof header||
           fwrite(out,sizeof(float)*D,header[1],stdout)!=header[1]||fflush(stdout))
            throw runtime_error("worker write failed");
    }
};
static int serve_stream(const Model& net,const vector<int>& cpus,int workers,int threads,Params cfg,int node){
    vector<unique_ptr<Group>> groups;
    vector<unique_ptr<Packet>> packets;
    mutex input,output;
    for(int i=0;i<workers;i++){
        groups.emplace_back(new Group(net,threads));
        packets.emplace_back(new Packet);
    }
    barrier ready(int(cpus.size()),[&]()noexcept{
        printf("YQN2 %d %d %d",node,workers,threads);
        for(int c:cpus)printf(" %d",c);
        printf("\n");fflush(stdout);
    });
    vector<thread> pool;
    for(int i=0;i<int(cpus.size());i++)pool.emplace_back([&,i](){
        try {
            pin(cpus[i]);
            int tid=i%threads;
            auto& g=*groups[i/threads];
            auto& pkt=*packets[i/threads];
            Scratch s(cfg);
            float dry[D];
            g.forward(vector<int>{101,102},dry,tid,s);
            ready.arrive_and_wait();
            for(;;){
                if(!tid){
                    lock_guard lock(input);
                    g.job=pkt.read_job()?int(pkt.header[1]):0;
                }
                g.wait();
                int count=g.job;
                if(!count)break;
                g.forward_packed(pkt.spans,count,pkt.out,tid,s);
                if(!tid){
                    lock_guard lock(output);
                    pkt.write_job();
                }
            }
        } catch(const exception& e){fprintf(stderr,"worker: %s\n",e.what());_Exit(2);}
    });
    for(auto& t:pool)t.join();
    return 0;
}
