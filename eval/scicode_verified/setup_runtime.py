"""按版本分别准备 Verified 数据，共用固定的两套评分环境。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from pipeline import BENCHMARK_VERSION, RELEASES, md5_file


def run(command: list[str]) -> None:
    """执行准备命令，并保留原始错误信息。"""
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    if result.returncode:
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{result.stderr[-4000:]}")
    print(result.stdout.strip() or f"Ready: {command[0]}", flush=True)


def prepare_source(source: Path, version: str = BENCHMARK_VERSION) -> None:
    """固定官方题目版本，保留已有文件，拒绝覆盖其他 checkout。"""
    release = RELEASES[version]
    created = not source.exists()
    if created:
        source.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/flyingwagner/scicode-verified.git", str(source)])
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != release["commit"]:
        dirty = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        if dirty or not created:
            raise RuntimeError(f"Refusing to replace existing upstream checkout; use a separate version directory: {source}")
        run(["git", "-C", str(source), "fetch", "origin", release["commit"]])
        run(["git", "-C", str(source), "checkout", "--detach", release["commit"]])
    manifest = json.loads((source / "scicode_verified/manifest.json").read_text())
    if (manifest["version"] != version or manifest["h5_md5"] != release["h5_md5"]
            or manifest["problems_test_jsonl_md5"] != release["jsonl_md5"]):
        raise RuntimeError(f"Expected pinned upstream data version {version}")
    path = source / "scicode_verified/problems_test.jsonl"
    if md5_file(path) != manifest["problems_test_jsonl_md5"]:
        raise RuntimeError("Upstream problem JSONL does not match its manifest")


def prepare_data(source: Path, version: str = BENCHMARK_VERSION) -> None:
    """下载 v2.2 目标到临时文件，校验通过后再原子替换。"""
    directory = source / "scicode_verified"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != version or manifest.get("h5_md5") != RELEASES[version]["h5_md5"]:
        raise RuntimeError(f"Expected pinned {version} manifest before downloading targets")
    target = directory / "test_data_cleaned.h5"
    if target.is_file() and md5_file(target) == manifest["h5_md5"]:
        print(f"Verified {version} HDF5 already matches manifest", flush=True)
        return
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/shhu2001/SciCode-Verified/resolve/{version}/test_data_cleaned.h5"
    partial = target.with_suffix(".h5.partial")
    print(f"Downloading matching {version} HDF5", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if md5_file(partial) != manifest["h5_md5"]:
            raise RuntimeError(f"Downloaded HDF5 does not match the {version} manifest")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def prepare_envs(env_root: Path) -> None:
    """从内层版本化依赖文件创建两套独立的科学计算环境。"""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv must be installed and available on PATH")
    for label in ("2024", "2025"):
        env = env_root / f"science{label}"
        python = env / "bin/python"
        if not python.is_file():
            run([uv, "venv", "--python", "3.11", str(env)])
        requirements = Path(__file__).with_name(f"requirements-{label}.txt")
        run([uv, "pip", "install", "--python", str(python), "-r", str(requirements)])
        run([str(python), "-c", "import numpy,scipy,h5py,sympy,matplotlib; "
             "print('numpy='+numpy.__version__+' scipy='+scipy.__version__)"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", choices=tuple(RELEASES), default=BENCHMARK_VERSION)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--env-root", type=Path, default=Path(__file__).parent / "envs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true")
    mode.add_argument("--envs-only", action="store_true")
    args = parser.parse_args()
    source = (args.source or Path(__file__).parent / "upstreams" / args.dataset_version).absolute()
    env_root = args.env_root.absolute()
    if not shutil.which("bwrap") or not shutil.which("taskset"):
        parser.error("Linux bubblewrap and taskset are required")
    if not args.envs_only:
        prepare_source(source, args.dataset_version)
        prepare_data(source, args.dataset_version)
    if not args.data_only:
        prepare_envs(env_root)
    print(f"SciCode-Verified {args.dataset_version} runtime ready", flush=True)


if __name__ == "__main__":
    main()
