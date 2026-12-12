"""Build the host model as one library, or each A3 lesson as its own library."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"


def source(op):
    return ROOT / "kernels" / op["name"] / "kernel.asc"


def signature(paths, flags):
    h = hashlib.sha256(repr(flags).encode())
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build(ops, target, rebuild=False, dry=False):
    shared = sorted((ROOT / "include").glob("*.h"))
    folder = OUT / target
    if not dry:
        folder.mkdir(parents=True, exist_ok=True)
    if target == "cpu":
        if os.getenv("ZIG_EXE"):
            compiler = [os.environ["ZIG_EXE"], "cc"]
        else:
            compiler = [os.getenv("CXX", "c++")]
        flags = compiler + ["-std=c++17", "-O1", "-fno-strict-aliasing", "-fno-exceptions",
                            "-fno-rtti", "-DLC_HOST_TEST", "-shared"]
        if os.name != "nt":
            flags += ["-fPIC", "-lm"]
        paths = [source(op) for op in ops]
        key = signature(shared + paths + [ROOT / "tests/host/ascend_model.h"], flags)
        library = folder / ("model-" + key + (".dll" if os.name == "nt" else ".so"))
        unit = folder / ("ops-" + key + ".cpp")
        if not dry:
            unit.write_bytes("".join('#include "../../' + p.relative_to(ROOT).as_posix() + '"\n'
                                     for p in paths).encode())
        invoke(flags, unit, library, rebuild, dry)
        return {op["id"]: library for op in ops}
    if target != "npu":
        raise ValueError(target)
    flags = ["bisheng", "-shared", "-fPIC", "--npu-arch=dav-2201", "-O2", "-std=c++17"]
    libs = {}
    for op in ops:
        path = source(op)
        key = signature(shared + [path], flags)
        lib = folder / (op["name"] + "-" + key + ".so")
        invoke(flags, path, lib, rebuild, dry)
        libs[op["id"]] = lib
    return libs


def invoke(flags, path, output, rebuild, dry):
    command = [*flags, str(path), "-o", str(output)]
    if dry:
        print(" ".join(command))
    elif rebuild or not output.is_file():
        if not shutil.which(flags[0]):
            raise SystemExit(f"找不到 {flags[0]}，请检查本项目 README 中的编译环境。")
        print("Building", output.name, flush=True)
        temp = output.with_name(output.stem + f"-{os.getpid()}" + output.suffix)
        subprocess.run([*command[:-1], str(temp)], check=True)
        temp.replace(output)
