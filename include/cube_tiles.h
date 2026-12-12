#pragma once
#ifdef LC_HOST_TEST
#include "../tests/host/ascend_model.h"
#else
#include "kernel_operator.h"
#endif

// Atlas A3, ND half inputs and ND float output. A and B are packed consecutively.
// Axis contracts: M % 32 = 0, N % 64 = 0, K % 32 = 0, 32 <= K <= 256.
namespace lc {
using namespace AscendC;

template<bool Right>
__aicore__ inline void panel(LocalTensor<half> l1, LocalTensor<half> l0,
                             GlobalTensor<half> gm, uint32_t start, uint16_t h, uint16_t w,
                             uint16_t pitch) {
    Nd2NzParams layout{};
    layout.ndNum = 1;
    layout.nValue = h;
    layout.dValue = w;
    layout.srcDValue = pitch;
    layout.dstNzC0Stride = h;
    layout.dstNzNStride = 1;
    DataCopy(l1, gm[start], layout);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    // Each 16 x 16 fragment is one 512-byte block. The B fragment is transposed in L0B.
    LoadData2DParams copy{};
    copy.repeatTimes = w / 16;
    copy.srcStride = h / 16;
    copy.ifTranspose = Right;
    for (uint32_t i = 0; i < h / 16; ++i) {
        LoadData(l0[i * w * 16], l1[i * 256], copy);
    }
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
}

template<int V, bool Batched>
__aicore__ inline void cube_entry(__gm__ half* x, __gm__ float* y, uint32_t batches,
                                  uint32_t m, uint32_t k, uint32_t n) {
    InitSocState();
    constexpr uint16_t tile = V < 3 ? 16 : 32;
    constexpr uint16_t span = V == 4 ? 64 : tile;
    constexpr uint16_t cap = V == 4 ? 256 : tile;
    const uint16_t step = V == 4 ? static_cast<uint16_t>(k) : tile;
    const uint32_t batch = Batched ? batches : 1;
    GlobalTensor<half> a, b;
    GlobalTensor<float> c;
    a.SetGlobalBuffer(x);
    b.SetGlobalBuffer(x + batch * m * k);
    c.SetGlobalBuffer(y);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> la;
    LocalMemAllocator<Hardware::L0B> lb;
    LocalMemAllocator<Hardware::L0C> lcbuf;
    auto a1 = l1.Alloc<TPosition::A1, half>(tile * cap);
    auto b1 = l1.Alloc<TPosition::B1, half>(cap * tile);
    auto a2 = la.Alloc<TPosition::A2, half>(tile * cap);
    auto b2 = lb.Alloc<TPosition::B2, half>(cap * tile);
    auto acc = lcbuf.Alloc<TPosition::CO1, float>(tile * tile);

    const uint32_t nr = m / tile, nc = n / span;
    const uint32_t jobs = batch * nr * nc;
    const uint32_t first = V == 1 ? 0 : GetBlockIdx();
    const uint32_t stride = V == 1 ? 1 : GetBlockNum();
    for (uint32_t job = first; job < jobs; job += stride) {
        const uint32_t bi = Batched ? job / (nr * nc) : 0;
        const uint32_t i = (job / nc) % nr * tile;
        const uint32_t j0 = job % nc * span;
        const uint32_t row = bi * m + i;
        if constexpr (V == 4) {
            // Keep the entire A panel in L0A across two adjacent output tiles.
            panel<false>(a1, a2, a, row * k, tile, step, k);
        }
        for (uint32_t j = j0; j < j0 + span; j += tile) {
            for (uint32_t z = 0; z < k; z += step) {
                if constexpr (V != 4) panel<false>(a1, a2, a, row * k + z, tile, step, k);
                panel<true>(b1, b2, b, (bi * k + z) * n + j, step, tile, n);
                MmadParams mm{};
                mm.m = tile; mm.n = tile; mm.k = step;
                mm.cmatrixInitVal = (z == 0);
                Mmad(acc, a2, b2, mm);
                // Only one L0B slot. Do not overwrite it until M has consumed this panel.
                PipeBarrier<PIPE_ALL>();
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            FixpipeParamsV220 store{};
            store.nSize = tile;
            store.mSize = tile;
            store.srcStride = tile;
            store.dstStride = n;
            store.ndNum = 1;
            Fixpipe(c[row * n + j], acc, store);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace lc
