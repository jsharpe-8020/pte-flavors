#!/usr/bin/env python3
"""Pre-publish privacy, weight-exclusion, locked-verifier, log-tracking, and claims audit for pte-flavors."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_TOKENS = (
    "playbook_fit",
    "follow_log",
    "outreach/",
    "debrief/",
    "job-hunt",
    "scout",
    "intent.md",
    "replies.md",
    "160,000",
    "kaiser",
    "buildops",
    "uipath",
)

BINARY_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
LOCKED_VERIFIER_PREFIXES = {
    "cms_verifier/score_submission.py": "fa5801e3bc473116",
    "cms_verifier/rewards.py": "d93c3be77b516976",
    "cms_verifier/gold_eval_36.jsonl": "9088fcf0ce46586a",
    "cms_verifier/train_teacher_120.jsonl": "9353755d11d11372",
    "cms_verifier/blind_holdout_30_inputs.jsonl": "28ac08a8ec71fe7e",
}
REQUIRED_LOGS = ("logs/pte_flavors_run_log.txt",)


def _git_lines(args: list[str]) -> list[str] | None:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [line for line in proc.stdout.splitlines() if line.strip()]


def main() -> int:
    failures: list[str] = []
    self_path = Path(__file__).resolve()

    tracked = _git_lines(["ls-files"]) or []
    untracked = _git_lines(["ls-files", "--others", "--exclude-standard"]) or []
    public_rel = sorted(set(tracked) | set(untracked))

    for rel in public_rel:
        path = REPO_ROOT / rel
        if not path.is_file() or path.resolve() == self_path:
            continue
        low = rel.lower()
        if path.suffix.lower() in BINARY_WEIGHT_SUFFIXES:
            failures.append(f"Binary weight artifact in repo tree: {rel}")
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                failures.append(f"Forbidden token {tok!r} in path {rel}")
        raw = path.read_bytes()
        if b"\x00" in raw or rel == ".gitignore":
            continue
        content_low = raw.decode("utf-8", errors="ignore").lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in content_low:
                failures.append(f"Forbidden token {tok!r} in {rel}")

    for rel, prefix in LOCKED_VERIFIER_PREFIXES.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            failures.append(f"Missing locked verifier file: {rel}")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if not h.startswith(prefix):
            failures.append(f"Locked verifier hash mismatch for {rel}: got {h[:16]}, expected {prefix}")

    for log_rel in REQUIRED_LOGS:
        if not (REPO_ROOT / log_rel).is_file():
            failures.append(f"Missing tracked log file: {log_rel}")

    chk = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_claims.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if chk.returncode != 0:
        failures.append(f"Claims drift check failed: {chk.stderr.strip() or chk.stdout.strip()}")

    if failures:
        for f in sorted(set(failures)):
            print(f"[AUDIT FAIL] {f}", file=sys.stderr)
        return 1

    print("[audit_public_repo] PASS: 0 forbidden tokens, 0 binary weights, verifier hashes intact, logs present, claims verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
