// 固定刻みの実時間用。PFFFTの並びを変えずに乗算し、前回の左右の変換結果を再利用する。
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <new>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include "pffft.h"
#include "halo_audio_fft.h"

namespace {
constexpr int capacity=4608, frames=400;
constexpr int lengths[]={640,1024,1536,2048,2560,2880,3072,4096,4608};
struct alignas(64) Work {
    float scratch[capacity],input[capacity],now[capacity],prior[capacity],mix[capacity];
};

struct Mixer {
    struct alignas(64) Spectrum { float channel[2][capacity]; };
    std::unique_ptr<Spectrum[]> saved;
    int previousSize[128]{};
    std::unique_ptr<Work[]> tmp;
    int limit,lanes;
    PFFFT_Setup* plans[9]{};
#ifdef _WIN32
    PTP_WORK pool=nullptr;
#endif
    std::vector<std::thread> team;
    std::mutex lock;
    std::condition_variable begin,done;
    unsigned epoch=0;
    int active=0;
    bool open=false,stop=false;
    std::atomic<int> next{0},worker{0};
    const Slot* slots=nullptr;
    int count=0;
    const float* dry=nullptr;
    float* output=nullptr;
    bool fade=false;
    void (*geometry)(void*,int)=nullptr;
    void* context=nullptr;
    const EchoStream* stream=nullptr;
    const int* sizes=nullptr;
    const float* impulse=nullptr;
    // メモリの初回書き込みは発音の前に済ませる。
    Mixer(int voices,int threads):
        saved(new(std::nothrow) Spectrum[voices]{}),
        tmp(new(std::nothrow) Work[threads]{}),limit(voices),lanes(threads) {}

    ~Mixer(){
        if(!team.empty()){
            { std::lock_guard<std::mutex> guard(lock); stop=true; }
            begin.notify_all();
            for(auto& t:team) t.join();
        }
#ifdef _WIN32
        if(pool) CloseThreadpoolWork(pool);
#endif
        for(auto p:plans) if(p) pffft_destroy_setup(p);
    }
    void process(int index,Work& w){
        auto& v=slots[index];
        int j=0;
        while(lengths[j]<frames-1+std::max(v.length,v.oldLength)) ++j;
        int n=lengths[j];
        auto plan=plans[j];
        const bool cached=v.cache && n==previousSize[index];
        const bool reuse=cached && v.current==v.previous;
        previousSize[index]=n;
        auto audio=[&](int i,float* dest){
            std::copy_n(dry+i*frames,frames,w.input);
            std::fill(w.input+frames,w.input+n,0.f);
            pffft_transform(plan,w.input,dest,w.scratch,PFFFT_FORWARD);
        };
        audio(index,w.now);
        if(fade) audio(index+count,w.prior);
        for(int c=0;c<2;c++){
            float* spectrum=saved[index].channel[c];
            auto update=[&](const float* ir,int len){
                for(int t=0;t<len;t++) w.input[t]=ir[t*2+c];
                std::fill(w.input+len,w.input+n,0.f);
                pffft_transform(plan,w.input,spectrum,w.scratch,PFFFT_FORWARD);
            };
            if(fade){
                if(!cached) update(v.previous,v.oldLength);
                pffft_zconvolve_scale(plan,w.prior,spectrum,w.mix,1.f/n);
            }
            if(!reuse) update(v.current,v.length);
            if(fade) pffft_zconvolve_accumulate(plan,w.now,spectrum,w.mix,1.f/n);
            else pffft_zconvolve_scale(plan,w.now,spectrum,w.mix,1.f/n);
            pffft_transform(plan,w.mix,w.input,w.scratch,PFFFT_BACKWARD);
            for(int t=0;t<n;t++) output[2*(index*capacity+t)+c]=w.input[t];
        }
    }
    void run(int tid){
        for(int k=next.fetch_add(1);k<count;k=next.fetch_add(1)){
            if(geometry){
                geometry(context,k);
                if(!stream || sizes[k]<=0) continue;
                // 前の声を待たず、今求めた応答を同じ作業スレッドで畳み込む。
                auto& v=stream->slots[k];
                if(stream->previous)
                    v={impulse+8192*k,stream->previous+8192*k,sizes[k],v.length,1};
                else
                    v={impulse+8192*k,impulse+8192*k,sizes[k],sizes[k],0};
            }
            process(k,tmp[tid]);
        }
    }
    // 128声は起動時に作業者を確保。未着手の作業者が起きるまで待たない。
    void serve(int tid){
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        unsigned seen=0;
        std::unique_lock<std::mutex> guard(lock);
        for(;;){
            begin.wait(guard,[&]{return stop || epoch!=seen;});
            if(stop) return;
            seen=epoch;
            if(!open || next.load()>=count) continue;
            ++active;
            guard.unlock();
            run(tid);
            guard.lock();
            if(--active==0) done.notify_one();
        }
    }
    void dispatch(){
        next=0;
        if(!team.empty() && count>=12){
            std::unique_lock<std::mutex> guard(lock);
            ++epoch;
            open=true;
            guard.unlock();
            begin.notify_all();
            run(0);
            guard.lock();
            open=false;
            done.wait(guard,[&]{return active==0;});
            return;
        }
#ifndef _WIN32
        run(0);
    }
#else
        worker=0;
        const bool parallel=count>=12 && pool;
        if(parallel) for(int i=1;i<std::min(lanes,1+count/9);i++) SubmitThreadpoolWork(pool);
        run(0);
        // 各声の割り当ては完了済み。未着手の空の呼び出しを待たず、実行中の声だけ待つ。
        if(parallel) WaitForThreadpoolWorkCallbacks(pool,TRUE);
    }
    static void CALLBACK work(PTP_CALLBACK_INSTANCE,void* context,PTP_WORK){
        auto self=static_cast<Mixer*>(context);
        auto thread=GetCurrentThread();
        int priority=GetThreadPriority(thread);
        bool raised=priority==THREAD_PRIORITY_NORMAL && SetThreadPriority(thread,THREAD_PRIORITY_ABOVE_NORMAL);
        self->run(1+self->worker.fetch_add(1));
        if(raised) SetThreadPriority(thread,priority);
    }
#endif
};
}

// 共有の主スレッドを音声合成の間だけ一段上げる。プロセスや他のアプリには触れない。
extern "C" __declspec(dllexport) int ha_audio_scope(int enter){
#ifdef _WIN32
    HANDLE h=GetCurrentThread();
    if(enter) return GetThreadPriority(h)==THREAD_PRIORITY_NORMAL && SetThreadPriority(h,THREAD_PRIORITY_ABOVE_NORMAL);
    return SetThreadPriority(h,THREAD_PRIORITY_NORMAL);
#else
    (void)enter;      // 管理者権限なしでは優先度を上げられない。何も変えなかったと返す
    return 0;
#endif
}

int echo_jobs(void* mixer,int count,void (*fn)(void*,int),void* context,
              const EchoStream* stream,const int* sizes,const float* impulse){
    auto m=static_cast<Mixer*>(mixer);
    if(!m || count>m->limit) return 0;
    m->count=count;
    m->geometry=fn;
    m->context=context;
    if(stream){
        m->stream=stream;
        m->sizes=sizes;
        m->impulse=impulse;
        m->fade=stream->previous!=nullptr;
        m->slots=stream->slots;
        m->dry=stream->dry;
        m->output=stream->output;
    }
    m->dispatch();
    m->geometry=nullptr;
    m->context=nullptr;
    m->stream=nullptr;
    if(!stream) return 1;
    for(int i=0;i<count;i++) if(sizes[i]<=0){
        // 合成済みの声があっても旧応答のFFTは再計算が必要。
        std::fill_n(m->previousSize,m->limit,0);
        return 1;
    }
    return 2;
}

static Mixer* create(int voices,int lanes){
    Mixer* m=new(std::nothrow) Mixer(voices,lanes);
    if(!m || !m->saved || !m->tmp){ delete m; return nullptr; }
    for(int i=0;i<9;i++){
        m->plans[i]=pffft_new_setup(lengths[i],PFFFT_REAL);
        if(!m->plans[i]){delete m;return nullptr;}
    }
#ifdef _WIN32
    const bool own=voices>32;       // 32声までは、Windowsの共有の作業者を使う
#else
    const bool own=true;
#endif
    if(own){
        try {
            for(int i=1;i<lanes;++i) m->team.emplace_back(&Mixer::serve,m,i);
        } catch(...) {
            // 既に起動済みの作業者と呼出元だけでも全声を消化できる。
        }
    }
#ifdef _WIN32
    else m->pool=CreateThreadpoolWork(Mixer::work,m,nullptr);
#endif
    return m;
}
extern "C" __declspec(dllexport) void* ha_fft_new(){ return create(32,4); }
extern "C" __declspec(dllexport) void* ha_fft_wide_new(){
#ifdef _WIN32
    int cpus=int(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#else
    int cpus=int(std::thread::hardware_concurrency());
#endif
    return create(128,std::clamp(cpus/2,2,8));
}
extern "C" __declspec(dllexport) void ha_fft_free(void* p){ delete static_cast<Mixer*>(p); }

// 同じ声が同じ順で続くときは、前回の残りを重ねてから今回の400サンプルを出力する。
extern "C" __declspec(dllexport) void ha_echo_sum(int count,const Slot* slots,const float* last,
                                                   float* blocks,int* used,float* out){
    // 従来の32声ごとの順序で和をとる。並列処理の完了順で波形を変えない。
    alignas(64) float part[2*frames];
    for(int k=0;k<count;k++){
        if(k%32==0) std::fill_n(part,2*frames,0.f);
        auto current=blocks+2*k*capacity;
        auto tail=last+2*(k*capacity+frames);
        int remaining=used[k]-frames;
        int length=frames-1+std::max(slots[k].length,slots[k].oldLength);
        int common=std::min(remaining,length);
        for(int i=0;i<2*common;i++) current[i]+=tail[i];
        if(remaining>length) std::copy(tail+2*length,tail+2*remaining,current+2*length);
        used[k]=std::max(remaining,length);
        for(int i=0;i<2*frames;i++) part[i]+=current[i];
        if(k%32==31 || k+1==count) for(int i=0;i<2*frames;i++) out[i]+=part[i];
    }
}
extern "C" __declspec(dllexport) int ha_fft_mix(void* p,int count,int fade,const Slot* slots,
                                                 const float* dry,float* output){
    if(!p || count<1 || count>static_cast<Mixer*>(p)->limit) return 0;
    for(int k=0;k<count;k++){
        auto& v=slots[k];
        if(v.length<1 || v.length>4096 || v.oldLength<1 || v.oldLength>4096) return 0;
    }
    auto m=static_cast<Mixer*>(p);
    m->count=count;
    m->slots=slots;
    m->fade=fade!=0;
    m->dry=dry;
    m->output=output;
    m->dispatch();
    return 1;
}
