#pragma once
// Synchronous C++ model of just the API subset exercised by these lessons.
// It deliberately has no device compiler, timing model or memory-order simulation.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <assert.h>
#define __aicore__
#define __global__
#define __vector__
#define __cube__
#define __gm__
using half = _Float16;
enum { PIPE_V, PIPE_ALL, EVENT_ID0 };
namespace AscendC {
inline uint32_t model_id, model_blocks;
inline uint32_t GetBlockIdx() { return model_id; }
inline uint32_t GetBlockNum() { return model_blocks; }
enum class HardEvent { V_S, S_V, MTE2_MTE1, MTE1_M, M_FIX };
template<int> inline void PipeBarrier() {}
template<HardEvent> inline void SetFlag(int) {}
template<HardEvent> inline void WaitFlag(int) {}
inline void InitSocState() {}
enum class TPosition { VECIN, VECOUT, VECCALC, A1, B1, A2, B2, CO1 };
using QuePosition = TPosition;

template<class T> struct LocalTensor {
    T* ptr;
    uint32_t size;
    T* span(uint32_t count) const { assert(count <= size); return ptr; }
    T GetValue(uint32_t i) const { return span(i+1)[i]; }
    LocalTensor operator[](uint32_t i) const { assert(i < size); return {ptr+i, size-i}; }
    template<class U> LocalTensor<U> ReinterpretCast() const {
        return {(U*)ptr, static_cast<uint32_t>(size * sizeof(T) / sizeof(U))};
    }
};
template<class T> struct GlobalTensor {
    T* ptr;
    void SetGlobalBuffer(T* p) { ptr = p; }
    GlobalTensor operator[](uint32_t i) const { return {ptr+i}; }
};

template<TPosition P,int D> struct TQue {
    alignas(32) unsigned char buf[D][16384];
    uint32_t size, used=0, queued=0, head=0, tail=0, next=0;
    void init(int depth, uint32_t bytes) {
        assert(depth == D && bytes <= sizeof(buf[0]));
        size = bytes;
    }
    template<class T> LocalTensor<T> AllocTensor() {
        assert(used < D); ++used;
        auto data = buf[next]; next = (next+1)%D;
        memset(data, 0xff, size);
        return {(T*)data, uint32_t(size/sizeof(T))};
    }
    template<class T> void EnQue(LocalTensor<T> t) {
        assert(queued < used && (void*)t.ptr == buf[tail]);
        tail = (tail+1)%D; ++queued;
    }
    template<class T> LocalTensor<T> DeQue() {
        assert(queued); --queued;
        auto data = buf[head]; head = (head+1)%D;
        return {(T*)data, uint32_t(size/sizeof(T))};
    }
    template<class T> void FreeTensor(LocalTensor<T>) { assert(used); --used; }
    ~TQue() { assert(!used && !queued); }
};
template<TPosition P> struct TBuf {
    alignas(32) unsigned char buf[32768];
    uint32_t size;
    void init(uint32_t n) { assert(n<=sizeof(buf)); size=n; }
    template<class T> LocalTensor<T> Get() { return {(T*)buf,uint32_t(size/sizeof(T))}; }
};
struct TPipe {
    template<class Q> void InitBuffer(Q& q,int d,uint32_t n) { q.init(d,n); }
    template<class Q> void InitBuffer(Q& q,uint32_t n) { q.init(n); }
};
struct DataCopyExtParams { uint32_t rows, bytes, src, dst, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; int left,right; T value; };
template<class T> void DataCopyPad(LocalTensor<T> d,GlobalTensor<T> x,DataCopyExtParams p,DataCopyPadExtParams<T>) {
    assert(p.rows==1 && p.bytes%sizeof(T)==0);
    memcpy(d.span(p.bytes/sizeof(T)),x.ptr,p.bytes);
}
template<class T> void DataCopyPad(GlobalTensor<T> d,LocalTensor<T> x,DataCopyExtParams p) {
    assert(p.rows==1 && p.bytes%sizeof(T)==0);
    memcpy(d.ptr,x.span(p.bytes/sizeof(T)),p.bytes);
}
template<class T> void DataCopy(LocalTensor<T> d,GlobalTensor<T> x,uint32_t n) {
    assert(n*sizeof(T)%32==0); memcpy(d.span(n),x.ptr,n*sizeof(T));
}
template<class T> void DataCopy(GlobalTensor<T> d,LocalTensor<T> x,uint32_t n) {
    assert(n*sizeof(T)%32==0); memcpy(d.ptr,x.span(n),n*sizeof(T));
}
using Floats = LocalTensor<float>;
#define LC_UNARY(name,expr) inline void name(Floats d,Floats a,uint32_t n){ \
    float *y=d.span(n), *x=a.span(n); for(uint32_t i=0;i<n;i++) y[i]=(expr); }
#define LC_BINARY(name,expr) inline void name(Floats d,Floats a,Floats b,uint32_t n){ \
    float *y=d.span(n), *x=a.span(n), *z=b.span(n); for(uint32_t i=0;i<n;i++) y[i]=(expr); }
#define LC_SCALAR(name,expr) inline void name(Floats d,Floats a,float s,uint32_t n){ \
    float *y=d.span(n), *x=a.span(n); for(uint32_t i=0;i<n;i++) y[i]=(expr); }
LC_UNARY(Abs, fabsf(x[i]))
LC_UNARY(Exp, expf(x[i]))
LC_UNARY(Ln, logf(x[i]))
LC_UNARY(Relu, fmaxf(0,x[i]))
LC_UNARY(Sqrt, sqrtf(x[i]))
LC_BINARY(Add, x[i]+z[i])
LC_BINARY(Sub, x[i]-z[i])
LC_BINARY(Mul, x[i]*z[i])
LC_BINARY(Div, x[i]/z[i])
LC_BINARY(Max, fmaxf(x[i],z[i]))
LC_BINARY(Min, fminf(x[i],z[i]))
LC_SCALAR(Adds, x[i]+s)
LC_SCALAR(Muls, x[i]*s)
LC_SCALAR(Maxs, fmaxf(x[i],s))
LC_SCALAR(Mins, fminf(x[i],s))
#undef LC_UNARY
#undef LC_BINARY
#undef LC_SCALAR
inline void Duplicate(Floats d,float s,uint32_t n){ for(uint32_t i=0;i<n;i++)d.span(n)[i]=s; }
template<class T> void ReduceSum(LocalTensor<T> d,LocalTensor<T> a,LocalTensor<T>,uint32_t n){
    T sum=0; for(uint32_t i=0;i<n;i++)sum+=a.GetValue(i); d.span(1)[0]=sum;
}
template<class T> void ReduceMax(LocalTensor<T> d,LocalTensor<T> a,LocalTensor<T>,uint32_t n,bool){
    T v=a.GetValue(0); for(uint32_t i=1;i<n;i++)if(a.GetValue(i)>v)v=a.GetValue(i); d.span(1)[0]=v;
}
inline void Gather(Floats d,Floats x,LocalTensor<uint32_t> offsets,uint32_t base,uint32_t n) {
    for(uint32_t i=0;i<n;i++){
        auto byte=base+offsets.GetValue(i); assert(byte%4==0 && byte/4<n);
        d.span(n)[i]=x.GetValue(byte/4);
    }
}
enum class RoundMode { CAST_NONE, CAST_RINT };
template<class D,class T> void Cast(LocalTensor<D> y,LocalTensor<T> x,RoundMode mode,uint32_t n) {
    for(uint32_t i=0;i<n;i++){
        float v=(float)x.GetValue(i);
        y.span(n)[i]=(D)(mode==RoundMode::CAST_RINT?nearbyintf(v):v);
    }
}

// Model the 16x16 fragment layout so a wrong ND pitch or transpose changes the answer.
enum class Hardware { L1,L0A,L0B,L0C };
template<Hardware H> struct LocalMemAllocator {
    alignas(32) unsigned char pool[32768];
    uint32_t at=0;
    template<TPosition P,class T> LocalTensor<T> Alloc(uint32_t n) {
        T* p=(T*)(pool+at); at+=n*sizeof(T); assert(at<=sizeof(pool)); return {p,n};
    }
};
struct Nd2NzParams { uint32_t ndNum,nValue,dValue,srcDValue,dstNzC0Stride,dstNzNStride; };
struct LoadData2DParams { uint16_t repeatTimes,srcStride; bool ifTranspose; };
struct MmadParams { uint16_t m,n,k; bool cmatrixInitVal; };
struct FixpipeParamsV220 { uint32_t nSize,mSize,srcStride,dstStride,ndNum; };
inline void DataCopy(LocalTensor<half> d, GlobalTensor<half> x,Nd2NzParams p) {
    assert(p.ndNum==1 && p.dstNzNStride==1);
    for(uint32_t i=0;i<p.nValue;i++)
        for(uint32_t j=0;j<p.dValue;j++)
            d.span(p.nValue*p.dValue)[(j/16*p.dstNzC0Stride+i)*16+j%16]=x.ptr[i*p.srcDValue+j];
}
inline void LoadData(LocalTensor<half> d, LocalTensor<half> x, LoadData2DParams p) {
    for(uint32_t r=0;r<p.repeatTimes;r++)
        for(uint32_t j=0;j<256;j++){
            auto k=p.ifTranspose ? j%16*16+j/16 : j;
            d.span((r+1)*256)[r*256+j]=x.GetValue(r*p.srcStride*256+k);
        }
}
inline void Mmad(Floats acc,LocalTensor<half> a,LocalTensor<half> b,MmadParams p) {
    for(int i=0;i<p.m;i++) for(int j=0;j<p.n;j++){
        float sum=p.cmatrixInitVal?0:acc.GetValue(i*p.n+j);
        for(int z=0;z<p.k;z++){
            auto x=a.GetValue((i/16*p.k/16+z/16)*256+i%16*16+z%16);
            auto y=b.GetValue((z/16*p.n/16+j/16)*256+j%16*16+z%16);
            sum+=(float)x*(float)y;
        }
        acc.span(p.m*p.n)[i*p.n+j]=sum;
    }
}
inline void Fixpipe(GlobalTensor<float> dst,Floats src,FixpipeParamsV220 p) {
    assert(p.ndNum==1 && p.srcStride==p.mSize);
    for(uint32_t i=0;i<p.mSize;i++)
        memcpy(dst.ptr+i*p.dstStride,src.ptr+i*p.nSize,p.nSize*sizeof(float));
}
} // namespace AscendC
