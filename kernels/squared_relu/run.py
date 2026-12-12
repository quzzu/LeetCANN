"""LeetCANN 001. CPU 分块演示、Atlas A3 精度检查与可选计时。"""
import argparse
import ctypes
import math
import statistics
import time
from pathlib import Path

TILE = 4096
LIBRARY = Path(__file__).resolve().parent / "build" / "squared_relu.so"


def variants(n, limit):
    if not (0 <= n <= 2**31 - 1 and 1 <= limit <= 64):
        raise ValueError("n 必须在 0 到 2^31-1 之间，blocks 必须在 1 到 64 之间")
    blocks = min(limit, (n + TILE - 1) // TILE)
    return [("v1", int(n > 0), 1), ("v2", blocks, 1), ("v3", blocks, 2)]


def tiles(n, blocks):
    """按 block 展示核函数的访问顺序。各 block 在设备上可并行执行。"""
    for block in range(blocks):
        for start in range(block * TILE, n, blocks * TILE):
            yield block, start, min(n - start, TILE)


def cases(limit):
    return sorted({0, 1, 7, 8, 9, 63, 64, 65, TILE - 1, TILE, TILE + 1,
                   2 * TILE + 3, limit * TILE - 1, limit * TILE, 2 * limit * TILE + 5})


def model(values, blocks):
    """只模拟分块、数学计算和部分写回。没有模拟硬件队列或 FP32 舍入。"""
    result = [None] * len(values)
    for _, start, valid in tiles(len(values), blocks):
        local = [max(0.0, x) for x in values[start:start + valid]]
        result[start:start + valid] = [x * x for x in local]
    return result


def cpu_check(limit):
    for n in cases(limit):
        data = [((i * 37) % 103 - 51) / 8 for i in range(n)]
        reference = [x**2 if x > 0 else 0.0 for x in data]
        for name, blocks, _ in variants(n, limit):
            plan = sorted((start, length) for _, start, length in tiles(n, blocks))
            expected = [(s, min(n - s, TILE)) for s in range(0, n, TILE)]
            if plan != expected or model(data, blocks) != reference:
                raise AssertionError((name, n, blocks))
    print(f"CPU model PASS | {len(cases(limit))} sizes | scheduling and math only")


def load_launch():
    if not LIBRARY.exists():
        raise SystemExit("缺少 build/squared_relu.so，请按本题 README 先用 bisheng 编译。")
    lib = ctypes.CDLL(str(LIBRARY))
    lib.leetcann_tile_size.restype = ctypes.c_uint32
    if lib.leetcann_tile_size() != TILE:
        raise RuntimeError("Python 和内核的 tile 长度不一致，请同步修改后重新编译。")
    ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
    lib.leetcann_launch.argtypes = [ptr, ptr, ptr, u32, u32, u32]
    lib.leetcann_launch.restype = ctypes.c_int
    return lib.leetcann_launch


def measure(fn, sync, iters):
    for _ in range(10):
        fn()
    sync()
    samples = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        sync()
        samples.append((time.perf_counter_ns() - start) / (iters * 1000))
    return statistics.median(samples)


def on_device(args):
    try:
        import torch
        import torch_npu
    except ImportError as exc:
        raise SystemExit("NPU 模式需要配套的 PyTorch 和 torch_npu，未执行设备测试。") from exc
    if not torch.npu.is_available():
        raise SystemExit("没有可用的 NPU，未执行设备测试。")
    torch.npu.set_device(args.device)
    launch = load_launch()
    sync = torch.npu.synchronize
    stream = torch.npu.current_stream().npu_stream
    device = f"npu:{args.device}"
    print(f"{torch.npu.get_device_name(args.device)} | torch={torch.__version__} "
          f"torch_npu={torch_npu.__version__} | FP32 | tile={TILE}")
    rng = torch.Generator().manual_seed(2026)

    def check(n, *, bench=False):
        host = torch.randn(n, generator=rng, dtype=torch.float32)
        if n:
            host[0] = -2.0
            host[n // 2] = 0.0
            host[-1] = 1.5  # A positive final value catches a dropped tail.
        golden = torch.relu(host).square()
        x = host.to(device).contiguous()
        # Protect 32 FP32 elements after the result against rounded-up stores.
        storage = torch.empty(n + 32, device=device, dtype=torch.float32)
        y = storage[:n]
        tmp = torch.empty_like(x)
        sync()

        def eager():
            torch.clamp_min(x, 0.0, out=tmp)
            torch.mul(tmp, tmp, out=y)

        def bind(blocks, buffers):
            params = (stream, x.data_ptr(), y.data_ptr(), n, blocks, buffers)

            def call():
                status = launch(*params)
                if status:
                    raise RuntimeError(f"leetcann_launch rejected arguments ({status})")
            return call

        jobs = [(f"{name} B={b} buffers={buf}", bind(b, buf)) for name, b, buf in variants(n, args.blocks)]
        if bench:
            jobs.append(("torch clamp_min + mul", eager))
        for name, fn in jobs:
            storage.fill_(-37.0)
            sync()  # Drain the framework queue before entering the direct-launch path.
            fn()
            sync()
            actual = storage.cpu()
            torch.testing.assert_close(actual[:n], golden, atol=1e-6, rtol=1e-5)
            if not torch.all(actual[n:] == -37.0).item():
                raise AssertionError(f"{name} n={n} modified the guard region")
        if bench:
            print(f"n={n} | median of 5 batches, {args.iters} calls/batch, synchronized wall time")
            for name, fn in jobs:
                us = measure(fn, sync, args.iters)
                print(f"{name:<26} {us:10.3f} us/call")

    with torch.no_grad():
        for n in cases(args.blocks):
            check(n)
        print(f"NPU checks PASS | {len(cases(args.blocks))} sizes | v1, v2, v3")
        if args.bench:
            check(args.n, bench=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true", help="执行真实设备校验")
    parser.add_argument("--bench", action="store_true", help="在设备校验成功后计时")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=8, help="v2 和 v3 的逻辑 block 上限")
    parser.add_argument("--plan", action="store_true", help="打印每个 block 负责的元素区间")
    parser.add_argument("--n", type=int, default=2**20, help="--plan 或 --bench 的输入长度")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.blocks <= 64 or not 1 <= args.n <= 2**31 - 1:
        parser.error("要求 1 <= blocks <= 64 且 1 <= n <= 2^31-1")
    if args.iters <= 0 or args.device < 0:
        parser.error("iters 必须为正，device 不能为负")
    if args.bench and not args.npu:
        parser.error("计时需要显式指定 --npu --bench")
    if args.plan:
        blocks = variants(args.n, args.blocks)[1][1]
        print(f"v2/v3 | {args.n} elements | {blocks} blocks | {math.ceil(args.n / TILE)} tiles")
        for block, offset, length in tiles(args.n, blocks):
            print(f"block {block:2}   [{offset:7}, {offset + length:7})   {4 * length:6} bytes")
    if args.npu:
        on_device(args)
    else:
        cpu_check(args.blocks)


if __name__ == "__main__":
    main()
