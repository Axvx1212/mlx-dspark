"""Build the single-primitive C++/Metal MegaMoESConvOp extension."""

import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import mlx


def _find_nanobind_cmake_dir(root: Path, env: dict[str, str]) -> str:
    # 1. Check current env / PYTHONPATH
    for cand_pypath in (
        env.get("PYTHONPATH", ""),
        str(root / ".build" / "turbo-moe" / "deps"),
        str(root / ".build" / "fixed-grid" / "python"),
    ):
        test_env = dict(env)
        if cand_pypath:
            test_env["PYTHONPATH"] = cand_pypath
        res = subprocess.run(
            [sys.executable, "-m", "nanobind", "--cmake_dir"],
            env=test_env,
            text=True,
            capture_output=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    # 2. Check local uv archive cache for nanobind 3.x (abi1_a1_v22 matching mlx 0.32.5)
    uv_arch = Path.home() / ".cache" / "uv" / "archive-v0"
    if uv_arch.exists():
        for dist in sorted(uv_arch.glob("*/nanobind-3.*.dist-info"), reverse=True):
            cmake_dir = dist.parent / "nanobind" / "cmake"
            if (cmake_dir / "nanobind-config.cmake").exists():
                return str(cmake_dir)
        for dist in sorted(uv_arch.glob("*/nanobind-*.dist-info"), reverse=True):
            cmake_dir = dist.parent / "nanobind" / "cmake"
            if (cmake_dir / "nanobind-config.cmake").exists():
                return str(cmake_dir)
    raise RuntimeError("nanobind cmake directory not found; install nanobind into build deps")


def main():
    source = Path(__file__).resolve().parent
    root = source.parents[1]
    build = root / ".build" / "turbo-moe"
    build.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    nb_dir = _find_nanobind_cmake_dir(root, env)
    mlx_dir = Path(next(iter(mlx.__path__))) / "share" / "cmake" / "MLX"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nb_dir}",
            f"-DMLX_DIR={mlx_dir}",
        ],
        env=env,
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--parallel", "4"], env=env, check=True)
    name = "_inkling_turbo_moe" + sysconfig.get_config_var("EXT_SUFFIX")
    dest_dir = root / "src" / "mlx_dspark"
    with tempfile.TemporaryDirectory(dir=dest_dir) as temporary:
        destination = Path(temporary) / name
        shutil.copy2(build / name, destination)
        destination.replace(dest_dir / name)
    print(dest_dir / name)


if __name__ == "__main__":
    main()
