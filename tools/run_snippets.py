#!/usr/bin/env python3
"""Run the code blocks in chapters and keep their printed output honest.

Two kinds of block are executed, each immediately followed by a ```text block
that is replaced with what actually printed:

* ```python   — run in a fresh interpreter (240 s limit, single-threaded BLAS).
                NumPy and Gymnasium are available.

Blocks whose first line is `# no-run` are not executed (they need a GPU, a model
download or a physics engine that is not installed) — but they are still compiled,
so a syntax error in any Python block fails the run.

    python3 tools/run_snippets.py 03_verilog_and_rtl.md         # fill outputs
    python3 tools/run_snippets.py --check [0-9]*.md             # fail if stale
"""
import os
import re
import subprocess
import sys
import tempfile

BLOCK = re.compile(r"```(python|verilog)\n((?:(?!```).)*?)```\n\n```text\n((?:(?!```).)*?)```", re.S)


def run_python(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=240, env=env)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        return p.stdout


def run_verilog(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "tb.v")
        with open(src, "w") as f:
            f.write(code)
        c = subprocess.run(["iverilog", "-g2012", "-o", os.path.join(d, "sim"), src], cwd=d, capture_output=True, text=True, timeout=120)
        if c.returncode != 0:
            raise RuntimeError(c.stderr[-2000:])
        p = subprocess.run(["vvp", "-n", os.path.join(d, "sim")], cwd=d, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        # vvp prints a "$finish called" line with a path; drop it so output is reproducible
        return "".join(l for l in p.stdout.splitlines(True) if "$finish called" not in l)


def main(argv):
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    stale = failed = 0
    for fn in files:
        src = open(fn).read()
        n = 0

        def sub(m):
            nonlocal n, stale, failed
            lang, code, old = m.group(1), m.group(2), m.group(3)
            first = code.lstrip().split("\n", 1)[0]
            if "no-run" in first:
                return m.group(0)
            if lang == "verilog" and not first.startswith("// run: iverilog"):
                return m.group(0)
            n += 1
            try:
                out = run_python(code) if lang == "python" else run_verilog(code)
            except Exception as e:  # report and keep going
                print(f"{fn}: block {n} FAILED\n{e}", file=sys.stderr)
                failed += 1
                return m.group(0)
            if out != old:
                stale += 1
                if check:
                    print(f"{fn}: block {n} output differs", file=sys.stderr)
            return f"```{lang}\n{code}```\n\n```text\n{out}```"

        for m in re.finditer(r"```python\n((?:(?!```).)*?)```", src, re.S):
            code = m.group(1)
            if "no-run" in code.lstrip().split("\n", 1)[0]:
                try:
                    compile(code, f"{fn}:no-run", "exec")
                except SyntaxError as e:
                    print(f"{fn}: no-run block does not compile: {e}", file=sys.stderr)
                    failed += 1
        new = BLOCK.sub(sub, src)
        if not check and new != src:
            open(fn, "w").write(new)
        print(f"{fn}: {n} block(s) run")
    if failed:
        sys.exit(2)
    if check and stale:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
