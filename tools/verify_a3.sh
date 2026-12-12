#!/usr/bin/env bash
# Isolate failures to a single lesson and retain its log.
set -eu
cd "$(dirname "$0")/.."
device="${DEVICE:-0}"
report="build/a3-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$report"
command -v bisheng >/dev/null || { echo 'Load the CANN toolkit environment first' >&2; exit 2; }
bisheng --version > "$report/compiler.txt"
if command -v npu-smi >/dev/null; then npu-smi info > "$report/device.txt"; fi
python3 -c 'import torch,torch_npu; print(torch.__version__,torch_npu.__version__); raise SystemExit(0 if torch.npu.is_available() else 2)' > "$report/torch.txt"
if [ "$#" -eq 0 ]; then
    set -- $(python3 -c 'import json; print(*(x["id"] for x in json.load(open("catalog.json",encoding="utf8"))))')
fi
failed=0
for id in "$@"; do
    case "$id" in ''|*[!0-9]*) echo "Expected a numeric lesson ID" >&2; exit 2;; esac
    if python3 leetcann.py check "$id" --extended --target npu --device "$device" --json "$report/$id.json" >"$report/$id.log" 2>&1; then
        echo "PASS $id" | tee -a "$report/summary.txt"
    else
        echo "FAIL $id  $report/$id.log" | tee -a "$report/summary.txt"
        failed=$((failed+1))
    fi
done
echo "Reports in $report, failed $failed of $#"
test "$failed" -eq 0
