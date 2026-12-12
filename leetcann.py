"""LeetCANN | Atlas A3 exercises. Run from the repository root."""
import argparse
import json
import sys
from pathlib import Path

from lab.build import ROOT, build
from lab.shapes import validate_shape


def select(ops, selection):
    if selection == "all":
        return ops
    ids = set()
    for part in selection.split(","):
        part = part.strip()
        if "-" in part:
            a,b = map(int,part.split("-"))
            if a>b:
                raise ValueError("reversed range")
            if a < 1 or b > len(ops):
                raise ValueError('unknown exercise ID')
            ids.update(range(a,b+1))
        elif part.isdigit():
            ids.add(int(part))
        else:
            match = next((op["id"] for op in ops if op["name"] == part),None)
            if match is None:
                raise ValueError(f"unknown exercise {part!r}")
            ids.add(match)
    result = [op for op in ops if op["id"] in ids]
    if len(result) != len(ids) or not result:
        raise ValueError("unknown exercise ID")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list","build","check","bench"])
    parser.add_argument("selection", nargs="?", default="all", help="all | 001-012 | 1,7,rms_norm")
    parser.add_argument("--target", choices=["cpu","npu"], default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--version", type=int, choices=range(1,5))
    parser.add_argument("--extended", action="store_true", help="extra shapes and block limits")
    parser.add_argument("--shape", help="one custom R x D or B x M x K x N, e.g. 33x257")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print compiler invocations")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--eager", action="store_true", help="include the PyTorch eager expression in bench")
    parser.add_argument("--json", type=Path, help="write machine-readable results")
    args=parser.parse_args()
    all_ops = json.loads((ROOT/"catalog.json").read_text(encoding="utf-8"))
    try:
        ops=select(all_ops,args.selection)
    except ValueError as e:
        parser.error(str(e))
    if not 1<=args.blocks<=64 or args.device<0 or args.iters<1 or args.seed<0:
        parser.error("blocks must be 1..64, device and seed nonnegative, iters positive")
    if args.action=="list":
        # Preserve mathematical symbols in pipes and files on Windows as well.
        if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
            sys.stdout.reconfigure(encoding="utf-8")
        for op in ops:
            print(f"{op['id']:03}  {op['layout']:5}  {op['name']:28}  {op['formula']}")
        return
    if args.action=="bench" and args.target!="npu":
        parser.error("bench requires --target npu")
    custom = None
    if args.shape is not None:
        if args.action not in ("check", "bench"):
            parser.error("--shape requires check or bench")
        try:
            dims = tuple(int(d) for d in args.shape.lower().split("x"))
        except ValueError:
            parser.error("invalid dimension")
        if len(dims) not in (2,4) or any((op["layout"]=="Cube") != (len(dims)==4) for op in ops):
            parser.error("use RxD with vector exercises or BxMxKxN with Cube exercises")
        custom = (1,dims[0],0,dims[1]) if len(dims)==2 else dims
        try:
            for op in ops:
                validate_shape(op, custom)
        except ValueError as exc:
            parser.error(str(exc))
    if args.eager and args.action!="bench":
        parser.error("--eager is a bench option")
    if args.dry_run and args.action!="build":
        parser.error("--dry-run is a build option")
    if args.action=="build":
        build(ops, args.target,args.rebuild,args.dry_run)
        return
    try:
        from lab.check import Session
        from lab.reference import make_case,shapes
        session=Session(args.target,args.device)
    except ModuleNotFoundError as exc:
        if exc.name == "numpy":
            parser.error("NumPy is required. Run python -m pip install -r requirements.txt")
        if exc.name in {"torch", "torch_npu"}:
            parser.error("--target npu requires torch and torch_npu on a configured Atlas host")
        raise
    libs=build(ops,args.target,args.rebuild)
    versions=[args.version] if args.version else [1,2,3,4]
    report=[]
    bench = args.action=="bench"
    for op in ops:
        fn=session.bind(libs[op["id"]],op)
        tested=shapes(op,args.extended)
        if bench:
            tested=[(1 if op["id"]==11 else 3,256,128,256)] if op["layout"]=="Cube" else [(1,1024,0,1024)]
        if custom:
            tested = [custom]
        caps=sorted({1,3,args.blocks}) if args.extended and not bench else [args.blocks]
        worst=0.0
        times={}
        for shape in tested:
            try:
                case=make_case(op,shape,args.seed)
            except ValueError as e:
                parser.error(str(e))
            for cap in caps:
                err,times=session.exercise(fn,op,case,versions,cap,args.iters if bench else 0,args.eager)
                worst=max(worst,err)
        calls=len(tested)*len(versions)*len(caps)
        print(f"{op['id']:03} {op['name']:<28} PASS  {calls:3} checks  max_abs={worst:.3g}",flush=True)
        if times:
            for tag,t in times.items():
                print(f"    {tag:6} {t:10.3f} us/call")
        report.append(dict(id=op["id"],name=op["name"],checks=calls,shapes=tested,caps=caps,
                           max_abs=worst,median_us=times))
    summary=dict(target=args.target, seed=args.seed, versions=versions, exercises=len(ops),
                 variants=len(versions)*len(ops), checks=sum(item["checks"] for item in report), results=report)
    if session.torch:
        import torch_npu
        summary.update(device=session.torch.npu.get_device_name(args.device),torch=session.torch.__version__,
                       torch_npu=torch_npu.__version__,iters=args.iters if bench else 0)
    print(f"{'HOST MODEL' if args.target=='cpu' else 'NPU'} PASS | {len(ops)} exercises | "
          f"{summary['variants']} variants | {summary['checks']} checks")
    if args.json:
        args.json.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
