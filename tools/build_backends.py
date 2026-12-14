"""Build the Needle CPU extension and, optionally, its Metal and CUDA backends."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import pybind11


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Require and build CUDA as well as CPU")
    parser.add_argument("--metal", action="store_true",
                        help="Also build the Apple Metal backend (macOS; our own MSL kernels, no MPS/Accelerate)")
    parser.add_argument("--cuda-output-dir", type=Path, help="Optional compile-only artifact directory; leaves the runnable CUDA extension intact")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "python/needle/backend_ndarray"
    includes = ["-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include")]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    compiler = os.environ.get("CXX", "c++")
    command = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", *includes]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup"]  # no Accelerate: the CPU backend uses its own loops
    command += [str(root / "src/ndarray_backend_cpu.cc"), "-o", str(output / ("ndarray_backend_cpu" + suffix))]
    subprocess.run(command, check=True)
    print("Built CPU backend", flush=True)
    if args.metal:
        if sys.platform != "darwin":
            raise SystemExit("The Metal backend builds only on macOS")
        # metal + foundation only; never link mps / mpsgraph / accelerate
        command = [compiler, "-x", "objective-c++", "-O3", "-std=c++17", "-fobjc-arc", "-shared",
                   "-fPIC", "-undefined", "dynamic_lookup", *includes, "-I" + str(root / "src"),
                   str(root / "src/ndarray_backend_metal.mm"), "-framework", "Metal",
                   "-framework", "Foundation", "-o",
                   str(output / ("ndarray_backend_metal" + suffix))]
        subprocess.run(command, check=True)
        print("Built Metal backend", flush=True)
    if args.cuda:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise SystemExit("CUDA build requested but nvcc is unavailable")
        arch = os.environ.get("NEEDLE_CUDA_ARCH", "native")
        # bf16 wmma can't compile for sm75, so resolve native arch for the gate (nvcc flag untouched)
        capability = arch.removeprefix("sm_").removeprefix("compute_").rstrip("af")
        if arch == "native":
            capability = subprocess.check_output([
                "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True).splitlines()[0].replace(".", "")
        if arch == "native" and capability == "100":
            arch = "sm_100a"
        sm100_flags = ["-DNEEDLE_CUDA_SM100"] if arch == "sm_100a" else []
        bf16_flags = ["-DNEEDLE_CUDA_BF16_WMMA"] if int(capability) >= 80 else []
        cuda_output = args.cuda_output_dir or output
        cuda_output.mkdir(parents=True, exist_ok=True)
        # sm_100a also emits a generic compute_100 pass; keep arch-specific ptx out of it
        arch_flags = ["-gencode=arch=compute_100a,code=sm_100a"] if arch == "sm_100a" else ["-arch="+arch]
        command = [nvcc, "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
                   *arch_flags, *bf16_flags, *sm100_flags, *includes,
                   str(root / "src/ndarray_backend_cuda.cu"), "-o",
                   str(cuda_output / ("ndarray_backend_cuda" + suffix))]
        subprocess.run(command, check=True)
        print("Built CUDA backend", flush=True)


if __name__ == "__main__":
    main()
