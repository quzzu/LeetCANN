"""Call the same exercise ABI in a synchronous CPU model or on the current torch_npu stream."""
import ctypes
import statistics
import time
import numpy as np

PAD = 64
SENTINEL = -123457.25


def compare(op, case, result):
    if not (np.all(result[:PAD] == SENTINEL) and np.all(result[-PAD:] == SENTINEL)):
        raise AssertionError("write outside the output buffer")
    raw = result[PAD:-PAD]
    at, worst = 0, 0.0
    for j, want in enumerate(case.gold):
        if want.dtype == np.int8:
            codes = raw[:want.size].view(np.int8)
            got = codes[:want.size].reshape(want.shape)
            np.testing.assert_array_equal(got, want)
            if not np.array_equal(codes[want.size:], np.full(want.size,SENTINEL,np.float32).view(np.int8)[want.size:]):
                raise AssertionError("INT8 store overwrote the gap before scales")
        else:
            got = raw[at:at+want.size].reshape(want.shape)
            atol, rtol = (2e-3, 5e-4) if op["layout"]=="Cube" else (2e-5, 2e-4)
            if not np.all(np.isfinite(got)):
                raise AssertionError(f"invalid value in output {j}")
            np.testing.assert_allclose(got,want,atol=atol,rtol=rtol,err_msg=f"output {j}")
            worst = max(worst, float(np.max(np.abs(got-want))))
        at += want.size
    if at != raw.size:
        raise AssertionError("unexpected output length")
    return worst


class Session:
    def __init__(self, target, device=0):
        self.target = target
        self.libraries = {}
        self.stream = None
        self.torch = None
        self.sync = lambda: None
        if target == "npu":
            import torch
            import torch_npu
            if not torch.npu.is_available():
                raise RuntimeError("NPU unavailable. No CPU fallback.")
            torch.npu.set_device(device)
            self.device = f"npu:{device}"
            self.stream = torch.npu.current_stream().npu_stream
            self.torch, self.sync = torch, torch.npu.synchronize
            print(torch.npu.get_device_name(device), "torch", torch.__version__, "torch_npu", torch_npu.__version__)

    def bind(self, library, op):
        if library not in self.libraries:
            self.libraries[library] = ctypes.CDLL(str(library))
        fn = getattr(self.libraries[library], f"lc{op['id']:03d}_launch")
        fn.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_uint32]*6
        fn.restype = ctypes.c_int
        return fn

    def exercise(self, fn, op, case, variants, cap, iters=0, eager=False):
        buf = np.full(case.words+2*PAD, SENTINEL, dtype=np.float32)
        src = case.packed.copy()
        jobs = []
        if self.torch:
            x = self.torch.from_numpy(src).to(self.device)
            storage = self.torch.from_numpy(buf).to(self.device)
            xptr, yptr = x.data_ptr(), storage.data_ptr()+4*PAD
        else:
            xptr, yptr = src.ctypes.data, buf.ctypes.data+4*PAD
        worst = 0.0
        for version in variants:
            args = (self.stream,xptr,yptr,version,cap,*case.shape)
            def call(params=args):
                error = fn(*params)
                if error:
                    raise ValueError(f"launch rejected, status {error}")
            try:
                if self.torch:
                    storage.fill_(SENTINEL)
                else:
                    buf.fill(SENTINEL)
                self.sync()
                call()
                self.sync()
                actual = storage.cpu().numpy() if self.torch else buf
                worst = max(worst, compare(op, case, actual))
            except Exception as exc:
                raise AssertionError(f"{op['name']} v{version}, shape={case.shape}, blocks<={cap}: {exc}") from exc
            jobs.append((f"v{version}",call))
        afterwards = x.cpu().numpy() if self.torch else src
        np.testing.assert_array_equal(afterwards.view(np.uint8), case.packed.view(np.uint8))
        timings = {}
        if iters:
            if eager:
                from .reference import reference
                values = [self.torch.from_numpy(v).to(self.device) for v in case.values]
                run_eager = lambda: reference(op["id"], values, self.torch)
                out = run_eager()
                parts = out if isinstance(out,tuple) else (out,)
                if len(parts) != len(case.gold):
                    raise AssertionError("incomplete eager baseline")
                for z,g in zip(parts,case.gold):
                    tol = 0.05 if op["layout"] == "Cube" else 0.001
                    np.testing.assert_allclose(z.cpu().numpy(),g,atol=tol,rtol=tol)
                jobs.append(("eager",run_eager))
            self.sync()
            for tag,job in jobs:
                timings[tag] = measure(job,self.sync,iters)
        return worst, timings


def measure(fn, sync, iters):
    for _ in range(10):
        fn()
    sync()
    batches=[]
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        sync()
        batches.append((time.perf_counter_ns()-start)/iters/1000)
    return statistics.median(batches)
