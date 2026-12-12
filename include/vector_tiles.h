#pragma once
#include "vector_math.h"

namespace lc {
enum Layout { Flat, Rows, Gate };
enum Result { Dense, Stat, TwoStats, ResidualStat, ResidualTwo, Scalar, Quant };

// x consists of planes, except for Gate where the two halves are adjacent in each row.
// The last Bias planes are vectors shared across rows. Output scalars have their own planes.
template<int Inputs, Layout L, int Bias, Result Out>
struct Shape {
    static constexpr int inputs = Inputs, shared = Bias;
    static constexpr Layout layout = L;
    static constexpr Result result = Out;
};

template<bool Fast, class T>
LC_INLINE void read_tile(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t at, uint32_t n) {
    const uint32_t bytes = n * sizeof(T);
    if constexpr (Fast) {
        if (((at * sizeof(T) | bytes) & 31) == 0) {
            DataCopy(dst, src[at], n);
            return;
        }
    }
    DataCopyExtParams params{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(dst, src[at], params, pad);
}
template<bool Fast, class T>
LC_INLINE void write_tile(GlobalTensor<T> dst, uint32_t at, LocalTensor<T> src, uint32_t n) {
    const uint32_t bytes = n * sizeof(T);
    if constexpr (Fast) {
        if (((at * sizeof(T) | bytes) & 31) == 0) {
            DataCopy(dst[at], src, n);
            return;
        }
    }
    DataCopyExtParams params{1, bytes, 0, 0, 0};
    DataCopyPad(dst[at], src, params);
}

template<class Op, int V>
class Tiles {
    static constexpr bool flat = V >= 3 && Op::layout == Flat;
    static constexpr bool fast = V >= 3;
    static constexpr int depth = V == 4 ? 2 : 1;
    static constexpr bool cache = V == 4 && Op::shared > 0;
    static constexpr int planes = Op::inputs - (cache ? Op::shared : 0);
    static constexpr bool residual = Op::result == ResidualStat || Op::result == ResidualTwo;
    static constexpr bool two = Op::result == TwoStats || Op::result == ResidualTwo;
    static constexpr bool stats = two || residual || Op::result == Stat || Op::result == Quant;
    TQue<QuePosition::VECIN, depth> input;
    TQue<QuePosition::VECIN, 1> constants;
    F weights;
    TQue<QuePosition::VECOUT, depth> output;
    TBuf<QuePosition::VECCALC> calc;
    GlobalTensor<float> src, dst;
    GlobalTensor<int8_t> bytesOut;
    uint32_t rows, cols, total;

    LC_INLINE uint32_t offset(uint32_t job) { return job * (flat ? W : cols); }
    LC_INLINE uint32_t count(uint32_t job) {
        if constexpr (!flat) return cols;
        uint32_t left = total - offset(job);
        return left < W ? left : W;
    }
    LC_INLINE void load(uint32_t job) {
        F in = input.template AllocTensor<float>();
        for (int i = 0; i < planes; ++i) {
            uint32_t at;
            if constexpr (Op::layout == Gate) at = (job * 2 + i) * cols;
            else if (i >= Op::inputs - Op::shared)
                at = (Op::inputs - Op::shared) * total + (i - Op::inputs + Op::shared) * cols;
            else at = i * total + offset(job);
            read_tile<fast>(in[i * W], src, at, count(job));
        }
        input.EnQue(in);
    }
    LC_INLINE void math(uint32_t job) {
        F in = input.template DeQue<float>();
        F out = output.template AllocTensor<float>();
        F buf = calc.Get<float>();
        Math m{count(job), buf, buf[W], buf[2*W], buf[3*W], buf[4*W], buf[5*W], buf[6*W], buf[7*W]};
        if constexpr (cache) Op::eval(m, in, out, weights);
        else if constexpr (Op::shared > 0) Op::eval(m, in, out, in[(Op::inputs - Op::shared)*W]);
        else Op::eval(m, in, out);
        output.EnQue(out);
        input.FreeTensor(in);
    }
    LC_INLINE void store(uint32_t job) {
        F out = output.template DeQue<float>();
        if constexpr (Op::result == Quant) {
            write_tile<fast>(bytesOut, offset(job), out.ReinterpretCast<int8_t>(), count(job));
        } else if constexpr (Op::result == Scalar) {
            write_tile<false>(dst, job, out, 1);
        } else {
            write_tile<fast>(dst, offset(job), out, count(job));
        }
        if constexpr (residual) write_tile<fast>(dst, total + offset(job), out[W], count(job));
        if constexpr (stats) {
            uint32_t base = (residual ? 2 : 1) * total;
            write_tile<false>(dst, base + job, out[2*W], 1);
            if constexpr (two) write_tile<false>(dst, base + rows + job, out[2*W+8], 1);
        }
        output.FreeTensor(out);
    }
public:
    LC_INLINE Tiles() {}
    LC_INLINE void run(TPipe& pipe, __gm__ float* x, __gm__ float* y, uint32_t r, uint32_t c) {
        rows = r; cols = c; total = r * c;
        src.SetGlobalBuffer(x);
        dst.SetGlobalBuffer(y);
        if constexpr (Op::result == Quant) bytesOut.SetGlobalBuffer((__gm__ int8_t*)y);
        pipe.InitBuffer(input, depth, planes * W * sizeof(float));
        pipe.InitBuffer(output, depth, (2*W+16) * sizeof(float));
        pipe.InitBuffer(calc, 8 * W * sizeof(float));
        // Per-channel scale and shift stay resident across all rows owned by this block.
        if constexpr (cache) {
            pipe.InitBuffer(constants, 1, Op::shared * W * sizeof(float));
            F w = constants.AllocTensor<float>();
            for (int j = 0; j < Op::shared; ++j)
                read_tile<true>(w[j*W], src, planes*total + j*cols, cols);
            constants.EnQue(w);
            weights = constants.DeQue<float>();
        }
        const uint32_t jobs = flat ? (total + W - 1) / W : rows;
        const uint32_t id = GetBlockIdx(), blocks = GetBlockNum();
        if constexpr (V == 1) {
            // Serial reference. No assumptions about 32-byte aligned rows.
            for (uint32_t i = 0; i < jobs; ++i) { load(i); math(i); store(i); }
        } else if constexpr (V == 2) {
            // Block-cyclic row ownership.
            for (uint32_t i = id; i < jobs; i += blocks) { load(i); math(i); store(i); }
        } else {
            // Balance the remainder across the first blocks, retaining contiguous ownership.
            const uint32_t q = jobs / blocks, rem = jobs % blocks;
            const uint32_t first = id * q + (id < rem ? id : rem);
            const uint32_t end = first + q + (id < rem);
            if constexpr (V == 3) {
                for (uint32_t i = first; i < end; ++i) { load(i); math(i); store(i); }
            } else if (first < end) {
                // Prime, pipeline, drain. One spare input and output slot during transitions.
                load(first);
                for (uint32_t i = first; i < end; ++i) {
                    if (i + 1 < end) load(i + 1);
                    math(i);
                    if (i > first) store(i - 1);
                }
                store(end - 1);
            }
        }
        if constexpr (cache) constants.FreeTensor(weights);
    }
};

template<class Op, int V>
LC_INLINE void vector_entry(__gm__ float* x, __gm__ float* y, uint32_t rows, uint32_t cols) {
    TPipe pipe;
    Tiles<Op, V> program;
    program.run(pipe, x, y, rows, cols);
}
} // namespace lc
