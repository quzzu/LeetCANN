#pragma once
#ifdef LC_HOST_TEST
#include "../tests/host/ascend_model.h"
#else
#include "kernel_operator.h"
#endif

namespace lc {
using namespace AscendC;
using F = LocalTensor<float>;
constexpr uint32_t W = 1024;   // FP32 elements per UB lane buffer
#define LC_INLINE __aicore__ inline

// Operations are deliberately separated by vector barriers. This version prioritizes
// visible data dependencies; queues take care of MTE2 -> V and V -> MTE3.
struct Math {
    uint32_t n;
    F p, q, r, u, tmp, one, reduced, work;

    LC_INLINE void plus(F y, F x, float s) { Adds(y, x, s, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void scale(F y, F x, float s) { Muls(y, x, s, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void floor_at(F y, F x, float s) { Maxs(y, x, s, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void cap(F y, F x, float s) { Mins(y, x, s, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void add(F y, F x, F z) { Add(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void sub(F y, F x, F z) { Sub(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void mul(F y, F x, F z) { Mul(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void div(F y, F x, F z) { Div(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void hi(F y, F x, F z) { Max(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void lo(F y, F x, F z) { Min(y, x, z, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void absval(F y, F x) { Abs(y, x, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void expval(F y, F x) { Exp(y, x, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void logval(F y, F x) { Ln(y, x, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void root(F y, F x) { Sqrt(y, x, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void relu(F y, F x) { Relu(y, x, n); PipeBarrier<PIPE_V>(); }
    LC_INLINE void emit(F out, float s) { Duplicate(out, s, 8); PipeBarrier<PIPE_V>(); }

    LC_INLINE float scalar(F x) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float value = x.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return value;
    }
    LC_INLINE float sum(F x) {
        ReduceSum<float>(reduced, x, work, n);
        PipeBarrier<PIPE_V>();
        return scalar(reduced);
    }
    LC_INLINE float peak(F x) {
        ReduceMax<float>(reduced, x, work, n, false);
        PipeBarrier<PIPE_V>();
        return scalar(reduced);
    }
    LC_INLINE float sqrt1(float x) {
        emit(reduced, x);
        Sqrt(reduced, reduced, 8);
        PipeBarrier<PIPE_V>();
        return scalar(reduced);
    }
    LC_INLINE float inv_rms(F x, float eps) {
        mul(u, x, x);
        return 1.0f / sqrt1(sum(u) / static_cast<float>(n) + eps);
    }
    LC_INLINE void sigmoid(F y, F x, float alpha = 1.0f) {
        scale(y, x, -alpha);
        expval(y, y);
        plus(y, y, 1.0f);
        Duplicate(one, 1.0f, n);
        PipeBarrier<PIPE_V>();
        div(y, one, y);
    }
    LC_INLINE void gelu_tanh(F y, F x) {
        // 0.5 * (1 + tanh(t)) = sigmoid(2*t)
        mul(tmp, x, x);
        scale(tmp, tmp, 0.044715f);
        plus(tmp, tmp, 1.0f);
        mul(tmp, tmp, x);
        sigmoid(y, tmp, 1.5957691216f);
        mul(y, y, x);
    }
    LC_INLINE void softplus(F y, F x) {
        absval(tmp, x);
        scale(tmp, tmp, -1.0f);
        expval(tmp, tmp);
        plus(tmp, tmp, 1.0f);
        logval(tmp, tmp);
        relu(y, x);
        add(y, y, tmp);
    }
    LC_INLINE void softmax(F y, F x) {
        plus(y, x, -peak(x));
        expval(y, y);
        scale(y, y, 1.0f / sum(y));
    }
    LC_INLINE void elu(F y, F x, float slope, float exponent) {
        cap(tmp, x, 0.0f);
        scale(tmp, tmp, exponent);
        expval(tmp, tmp);
        plus(tmp, tmp, -1.0f);
        scale(tmp, tmp, slope);
        relu(y, x);
        add(y, y, tmp);
    }
    LC_INLINE void quantize(F y, F x, F scaleOut) {
        absval(p, x);
        float bound = peak(p);
        float step = bound == 0.0f ? 1.0f : bound / 127.0f;
        emit(scaleOut, step);
        scale(q, x, 1.0f / step);
        // Round while still in FP32. All resulting integers are exactly representable in FP16.
        auto codes = r.ReinterpretCast<int32_t>();
        Cast(codes, q, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        Cast(p, codes, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        auto narrow = tmp.ReinterpretCast<half>();
        Cast(narrow, p, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        auto out8 = y.ReinterpretCast<int8_t>();
        Cast(out8, narrow, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
    }
};
} // namespace lc
