#!/usr/bin/env python3
"""Bundle pte-flavors into one self-contained, zero-OAuth Colab .ipynb with auto-unassign."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ("pte_flavors", "csrc", "colab", "cms_verifier")


def build_bundle_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dname in INCLUDE_DIRS:
            dpath = ROOT / dname
            for fp in sorted(dpath.rglob("*")):
                if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix == ".pyc":
                    continue
                zf.write(fp, arcname=str(fp.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_nb(title: str, description: str, b64: str, runner_args: list[str], out_zip_name: str, log_name: str) -> dict:
    code = f'''import ast, base64, io, os, subprocess, sys, time, traceback, zipfile
from pathlib import Path

WORK = Path("/content/pte_flavors_work")
WORK.mkdir(parents=True, exist_ok=True)
REPO = WORK / "repo"
RESULTS_DIR = WORK / "results"
ADAPTERS_DIR = WORK / "adapters"
LOG_PATH = Path("/content/{log_name}")
OUT_ZIP = Path("/content/{out_zip_name}")

if REPO.exists():
    import shutil
    shutil.rmtree(REPO)
REPO.mkdir(parents=True, exist_ok=True)


def _stream_cmd(cmd_args, log_fh, env=None, cwd=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=merged_env,
        cwd=cwd,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_fh.write(line)
        log_fh.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd_args)


try:
    raw = base64.b64decode("{b64}")
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        zf.extractall(REPO)
    print(f"[notebook] Extracted {{len(list(REPO.rglob('*')))}} entries into {{REPO}}", flush=True)

    with LOG_PATH.open("w", encoding="utf-8") as log_fh:
        _stream_cmd(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate"],
            log_fh,
        )
        run_env = {{"PYTHONPATH": str(REPO), "TOKENIZERS_PARALLELISM": "false"}}
        _stream_cmd(
            [sys.executable, "-u", str(REPO / "colab" / "run_pte_flavors.py"), "--work-dir", str(WORK), *{runner_args!r}],
            log_fh,
            env=run_env,
            cwd=str(REPO),
        )

    # Zip results + adapters + run log for belt-and-suspenders download
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if LOG_PATH.exists():
            zf.write(LOG_PATH, arcname="run.log")
        for folder in (RESULTS_DIR, ADAPTERS_DIR):
            if folder.exists():
                for item in sorted(folder.rglob("*")):
                    if item.is_file():
                        zf.write(item, arcname=str(item.relative_to(WORK)))
    print(f"[notebook] Saved {{OUT_ZIP}} ({{OUT_ZIP.stat().st_size:,}} bytes)", flush=True)
    # Also emit compact base64 zip of preds_*.jsonl + verifier_*.json into cell stdout
    # so downloading the executed .ipynb recovers every per-record prediction file cleanly.
    preds_zip = Path("/content/pte_flavors_preds_only.zip")
    with zipfile.ZipFile(preds_zip, "w", compression=zipfile.ZIP_DEFLATED) as zfp:
        if RESULTS_DIR.exists():
            for item in sorted(RESULTS_DIR.iterdir()):
                if item.is_file() and (item.name.startswith("preds_") or item.name.startswith("verifier_")):
                    zfp.write(item, arcname=item.name)
    preds_b64 = base64.b64encode(preds_zip.read_bytes()).decode("ascii")
    print(f"[notebook] preds_only_zip_bytes={{preds_zip.stat().st_size:,}} b64_len={{len(preds_b64):,}}", flush=True)
    print("=== PTE_FLAVORS_V2_PREDS_B64_START ===", flush=True)
    print(preds_b64, flush=True)
    print("=== PTE_FLAVORS_V2_PREDS_B64_END ===", flush=True)
    try:
        from google.colab import files
        files.download(str(OUT_ZIP))
        time.sleep(15)
    except Exception as dl_exc:
        print(f"[notebook] browser download skipped: {{dl_exc}}", flush=True)
except Exception:
    print("=== NOTEBOOK_ERROR_START ===", flush=True)
    traceback.print_exc()
    print("=== NOTEBOOK_ERROR_END ===", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        from google.colab import files
        if LOG_PATH.exists():
            files.download(str(LOG_PATH))
            time.sleep(10)
    except Exception:
        pass
    time.sleep(5)
    raise
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    time.sleep(3)
    try:
        from google.colab import runtime
        print("[notebook] Unassigning runtime cleanly so 0 idle CUs burn...", flush=True)
        runtime.unassign()
    except Exception as exc:
        print(f"[notebook] runtime.unassign() skipped: {{exc}}", flush=True)
'''
    import ast
    ast.parse(code, filename=title)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", f"{description}\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
    }


def main() -> int:
    b64 = build_bundle_b64()
    nb_v1 = _make_nb(
        title="pte-flavors (Qwen3-8B Zero-Byte-Modified OS Page-Table Fine-Tuning)",
        description=(
            "Self-contained zero-OAuth Colab A100 bundle. Evaluates 32 SHA-256 CMS Medicare rules, "
            "3-point hardware page-size curve (4 KiB / 16 KiB / 2 MiB), Flavor B SQL-in-JSON, "
            "live Linux 4-KiB `mmap` proof, and A100 CUDA VMM probe. Auto-unassigns on exit."
        ),
        b64=b64,
        runner_args=[],
        out_zip_name="pte_flavors_results.zip",
        log_name="pte_flavors_run.log",
    )
    out = ROOT / "dist" / "pte_flavors_selfcontained.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb_v1, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")

    nb_v2 = _make_nb(
        title="pte-flavors v2 (Multi-Seed 42/43/44 + Matched LoRA Sweep + SQL Diagnosis)",
        description=(
            "Self-contained zero-OAuth Colab A100 bundle. Runs matched LoRA sweep (lr/KL/projections) on seed 42, "
            "3 seeds (42, 43, 44) across v1 LoRA, best matched LoRA, PTE 4 KiB gate, PTE 4 KiB gate+up, and PTE 16 KiB gate, "
            "saves per-record predictions + paired bootstrap 95% CIs, diagnoses SQL base 0% failures, and auto-unassigns."
        ),
        b64=b64,
        runner_args=["--v2-multiseed", "--seeds", "42,43,44"],
        out_zip_name="pte_flavors_v2_results.zip",
        log_name="pte_flavors_v2_run.log",
    )
    out_v2 = ROOT / "dist" / "pte_flavors_v2_multiseed_selfcontained.ipynb"
    out_v2.write_text(json.dumps(nb_v2, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_v2} ({out_v2.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
