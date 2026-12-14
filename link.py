"""Join this repo with a private needle checkout and build the backends.

    python link.py --needle ../my-needle             # cpu
    python link.py --needle ../my-needle --metal     # + apple metal
    python link.py --needle ../my-needle --cuda      # + cuda

needle is CMU 10-414/714 coursework, so it is not in this repo. This script copies it and the files
here into build/linked/ inside the needle checkout and compiles there, so coursework never lands in
this folder. Re-run it after editing either side. Set NEEDLE_PRIVATE instead of passing --needle if you prefer. docs/needle-interface.md lists what
the private side has to provide.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OURS = ("python", "src", "apps", "tests", "benchmarks", "tools", "pytest.ini")
NEEDED = ("python/needle/autograd.py", "python/needle/backend_ndarray/ndarray.py",
          "python/needle/nn/nn_transformer.py", "src/ndarray_backend_cpu.cc")


def files(root, names):
    for name in names:
        path = root / name
        if path.is_file():
            yield Path(name)
        elif path.is_dir():
            yield from (p.relative_to(root) for p in sorted(path.rglob("*"))
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".so"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--needle", type=Path, default=os.environ.get("NEEDLE_PRIVATE"),
                        help="private needle checkout (default: $NEEDLE_PRIVATE)")
    parser.add_argument("--cuda", action="store_true", help="also build the CUDA backend")
    parser.add_argument("--metal", action="store_true", help="also build the Metal backend")
    parser.add_argument("--no-build", action="store_true", help="only link, do not compile")
    args = parser.parse_args()
    if args.needle is None:
        parser.error("this repo needs a private needle checkout: pass --needle PATH (see README.md)")
    needle = Path(args.needle).expanduser().resolve()
    missing = [name for name in NEEDED if not (needle / name).is_file()]
    if missing:
        parser.error(f"{needle} is not a needle checkout, missing: {', '.join(missing)}")

    if needle == ROOT or ROOT in needle.parents:
        parser.error("keep the needle checkout outside this repo, so it cannot be published by accident")
    out = needle / "build" / "linked"

    ours, theirs = set(files(ROOT, OURS)), set(files(needle, ("python", "src", "apps", "tests")))
    clash = sorted(ours & theirs)
    if clash:
        raise SystemExit("in both repos: " + ", ".join(map(str, clash)))
    if out.exists():
        shutil.rmtree(out)
    for root, names in ((needle, theirs), (ROOT, ours)):
        for name in names:
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target)
    print(f"linked {len(theirs)} private + {len(ours)} public files into {out}")
    if not args.no_build:
        flags = [flag for flag, on in (("--cuda", args.cuda), ("--metal", args.metal)) if on]
        subprocess.run([sys.executable, str(out / "tools/build_backends.py"), *flags], check=True)
    print(f"next: cd {out} && python -m pytest -q")


if __name__ == "__main__":
    main()
