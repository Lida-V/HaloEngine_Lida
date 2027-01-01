#pragma once

struct Slot {
    const float* current;
    const float* previous;
    int length,oldLength,cache;
};

// 連続再生だけで使う。新しい経路が長すぎる声があれば全体を通常の合成に戻す。
struct EchoStream {
    Slot* slots;
    float* dry;
    const float* previous;
    float* output;
};
int echo_jobs(void*,int,void (*)(void*,int),void*,const EchoStream*,const int*,const float*);
