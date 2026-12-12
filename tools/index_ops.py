"""从 ops-nn 的一次 Git 提交生成可复查的 Atlas A3 选题索引，仅使用 Python 标准库。"""
import argparse
import io
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "https://gitcode.com/cann/ops-nn"
CONFIG = re.compile(r"[^/]+/[^/]+/op_host/config/ascend910_93/[^/]+_binary\.json")


def a3_mark(markdown):
    # 兼容普通 Markdown 表格与部分算子使用的 HTML 表格。只读取产品行。
    text = re.sub(r"<tr\b[^>]*>.*?</tr\s*>", lambda m: "\n" + " ".join(m[0].split()) + "\n",
                  markdown, flags=re.I | re.S)
    text = re.sub(r"<[^>\n]+>", "", text)
    match = re.search(r"Atlas[ \t]*A3[^\n√✓✔×✗✘]{0,100}([√✓✔×✗✘])", text, re.I)
    if not match:
        return "未识别"
    return "支持" if match[1] in "√✓✔" else "不支持"


def scan(repo, revision):
    def git(*args, data=None):
        return subprocess.check_output(["git", "-C", str(repo), *args], input=data)

    sha = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    paths = git("ls-tree", "-r", "-z", "--name-only", sha).decode().strip("\0").split("\0")
    files = defaultdict(list)
    selected = set()
    for path in paths:
        parts = path.split("/", 2)
        if len(parts) != 3:
            continue
        op = "/".join(parts[:2])
        files[op].append(parts[2])
        if CONFIG.fullmatch(path):
            selected.add(op)
    if not selected:
        raise ValueError("没有找到 ascend910_93 算子配置，请检查仓库或版本。")

    names = sorted(selected)
    requests = "".join(f"{sha}:{op}/README.md\n" for op in names).encode()
    stream = io.BytesIO(git("cat-file", "--batch", data=requests))
    rows = []
    for op in names:
        header = stream.readline().split()
        if header[-1] == b"missing":
            mark = "无 README"
        else:
            mark = a3_mark(stream.read(int(header[-1])).decode("utf-8-sig"))
            stream.read(1)
        kernel = any(p.startswith("op_kernel/") and p.endswith((".cpp", ".asc")) for p in files[op])
        example = any(p.startswith("examples/") and "aclnn" in p.lower() and p.endswith(".cpp")
                      for p in files[op])
        reason = "" if mark == "支持" else "A3 文档标记为“" + mark + "”"
        if not kernel:
            reason = (reason + " 缺少内核源文件").strip()
        rows.append((op, example, reason))
    return sha, rows


def render(sha, rows):
    categories = defaultdict(list)
    skipped = []
    for op, example, reason in rows:
        if reason:
            skipped.append((op, reason))
        else:
            categories[op.split("/")[0]].append((op, example))

    def link(text, path):
        return f"[{text}]({REMOTE}/tree/{sha}/{path})"

    count = len(rows) - len(skipped)
    examples = sum(has for _, has, reason in rows if not reason)
    lines = [
        "# Atlas A3 选题索引", "",
        f"[返回学习路线](../README.md) · [ops-nn 快照 {sha[:10]}]({REMOTE}/tree/{sha})", "",
        f"共找到 **{len(rows)}** 个有 A3 二进制配置的算子目录。**{count}** 个通过初筛，"
        f"其中 **{examples}** 个目录还包含 aclnn 调用样例。另有 **{len(skipped)}** 个列入文末复核表。", "",
        "筛选范围为两级目录下的正式算子，要求同时满足以下条件。", "",
        "1. 存在 `op_host/config/ascend910_93/*_binary.json`。",
        "2. 中文 README 的产品表明确标记 Atlas A3 支持。",
        "3. `op_kernel/` 下面有 .cpp 或 .asc 文件。", "",
        "“样例”只表示 examples 目录含文件名带 aclnn 的 C++ 文件。"
        "目录可能含多种架构和不同接口，具体分支、数据类型和 SDK 版本须再核对。"
        "这些数量只反映源码筛选结果，不代表上板通过，也不覆盖所有 A3 可调用接口。", "",
        " · ".join(f"[{cat} ({len(ops)})](#{cat})" for cat, ops in sorted(categories.items())),
    ]
    for cat, ops in sorted(categories.items()):
        lines += ["", f"## {cat}", "", "| 算子 | Host | Kernel | aclnn |", "|---|---|---|---|"]
        for op, has in ops:
            cells = [link(op.split("/")[1], op), link("切分", op + "/op_host"),
                     link("源码", op + "/op_kernel"), link("样例", op + "/examples") if has else "—"]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 待复核", "", "| 目录 | 未纳入原因 |", "|---|---|"]
    for op, why in skipped:
        lines.append(f"| {link(op, op)} | {why} |")
    lines += ["", "用本地 ops-nn Git 仓库重建本页。可把提交号替换为要研究的版本。", "",
              "```bash", f"python3 tools/index_ops.py /path/to/ops-nn --rev {sha}", "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "a3-index.md")
    args = parser.parse_args()
    sha, rows = scan(args.repo, args.rev)
    args.out.write_bytes(render(sha, rows).encode())
    print(f"{sha[:10]}  selected={sum(not r for _, _, r in rows)}/{len(rows)}  {args.out}")


if __name__ == "__main__":
    main()
