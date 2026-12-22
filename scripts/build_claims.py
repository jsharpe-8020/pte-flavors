#!/usr/bin/env python3
"""Build or verify results/claims.json from verified pte-flavors JSON receipts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_CLAIMS = RESULTS_DIR / "claims.json"
VERIFIED_DATE = "2026-12-21"


def _by_arm(rows: list[dict[str, Any]], key: str = "arm") -> dict[str, dict[str, Any]]:
    return {str(r[key]): r for r in rows}


def build_claims() -> dict[str, Any]:
    a100 = json.loads((RESULTS_DIR / "pte_flavors_a100_receipts.json").read_text(encoding="utf-8"))
    macos = json.loads((RESULTS_DIR / "macos_16k_mmu_proof.json").read_text(encoding="utf-8"))
    cms = _by_arm(a100["cms_arms"])
    sql = _by_arm(a100["sql_flavor_b"])
    linux = a100["linux_4k_mmu_proof"]
    vmm = a100["cuda_vmm_probe"]

    def _ci_str(arm_key: str) -> str:
        ci = cms[arm_key]["cleaned_32_strict"]["clause_only_row_ci95"]
        return f"[{ci['ci95_low']*100:.2f}%, {ci['ci95_high']*100:.2f}%]"

    claims = [
        {
            "id": "weights_sha256",
            "label": "Sample layer12:gate_proj SHA-256 unchanged",
            "value": a100["sample_layer12_gate_sha256"],
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "sample_layer12_gate_sha256",
            "scope": "Qwen/Qwen3-8B@b968826d9c46 layer12:gate_proj BF16 bytes",
            "limitation": "Zero-byte modification asserted by _assert_immutable after every arm; Linux C proof hashed real layer12 bytes, macOS C proof hashed a synthetic 96 MiB buffer.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_base_json_f1",
            "label": "Base Qwen3-8B CMS cleaned_32_strict",
            "value": f"JSON {cms['arm0_base']['cleaned_32_strict']['json_validity_rate']*100:.2f}%, pass@1 {cms['arm0_base']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, Clause F1 {cms['arm0_base']['cleaned_32_strict']['clause_only_composite_f1']*100:.2f}%, row CI95 {_ci_str('arm0_base')}",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cms_arms[arm0_base].cleaned_32_strict",
            "scope": "n=32 cleaned CMS Medicare LCD rules, single seed 42",
            "limitation": "Base is already 100.00% strict JSON; gold rows contain 0 ICD-10 additions/removals and 30/32 cleaned rows are admin_only.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_lora_r8",
            "label": "LoRA r8 baseline (gate_proj)",
            "value": f"{cms['arm2_lora_r8']['adapter_kib']:.2f} KiB, NLL {cms['arm2_lora_r8']['cms_test_nll']:.5f}, JSON {cms['arm2_lora_r8']['cleaned_32_strict']['json_validity_rate']*100:.2f}%, pass@1 {cms['arm2_lora_r8']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, Clause F1 {cms['arm2_lora_r8']['cleaned_32_strict']['clause_only_composite_f1']*100:.2f}%, row CI95 {_ci_str('arm2_lora_r8')}",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cms_arms[arm2_lora_r8]",
            "scope": "180 steps, lr=2e-4, no KL, gate_proj only, seed 42",
            "limitation": "Single hyperparameter setting (not jointly tuned with PTE); LoRA leads NLL and strict pass@1.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_4k_gate",
            "label": "Linux 4 KiB PTE (gate_proj)",
            "value": f"{cms['arm3_pte_4k_gate']['adapter_kib']:.2f} KiB, {cms['arm3_pte_4k_gate']['pct_of_lora_nll_gain']:.2f}% of LoRA NLL gain, JSON {cms['arm3_pte_4k_gate']['cleaned_32_strict']['json_validity_rate']*100:.2f}%, pass@1 {cms['arm3_pte_4k_gate']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, Clause F1 {cms['arm3_pte_4k_gate']['cleaned_32_strict']['clause_only_composite_f1']*100:.2f}%, row CI95 {_ci_str('arm3_pte_4k_gate')}",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cms_arms[arm3_pte_4k_gate]",
            "scope": "PyTorch PTELinear surrogate on A100, n=32 CMS rules, seed 42",
            "limitation": "64x smaller refers to deployed BF16 adapter bytes only (FP32 training state is ~11.65 MiB logits vs ~4 MiB LoRA). Clause F1 CI95 overlaps LoRA; 100.00% JSON matches base.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_4k_gate_up",
            "label": "Linux 4 KiB PTE (gate_proj+up_proj)",
            "value": f"{cms['arm4_pte_4k_gate_up']['adapter_kib']:.2f} KiB, JSON {cms['arm4_pte_4k_gate_up']['cleaned_32_strict']['json_validity_rate']*100:.2f}%, pass@1 {cms['arm4_pte_4k_gate_up']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, Clause F1 {cms['arm4_pte_4k_gate_up']['cleaned_32_strict']['clause_only_composite_f1']*100:.2f}%, row CI95 {_ci_str('arm4_pte_4k_gate_up')}, Gen PPL {cms['arm4_pte_4k_gate_up']['general_ppl_delta_pct']:+.2f}%",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cms_arms[arm4_pte_4k_gate_up]",
            "scope": "PyTorch PTELinear surrogate on A100, n=32 CMS rules, seed 42",
            "limitation": "Single-seed point estimate with overlapping 95% row CI vs LoRA; LoRA still leads NLL and strict pass@1.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_16k_apple",
            "label": "Apple Silicon 16 KiB PTE (gate_proj)",
            "value": f"{cms['arm5_pte_16k_apple_silicon']['adapter_kib']:.2f} KiB, {cms['arm5_pte_16k_apple_silicon']['pct_of_lora_nll_gain']:.2f}% of LoRA NLL gain, JSON {cms['arm5_pte_16k_apple_silicon']['cleaned_32_strict']['json_validity_rate']*100:.2f}%, pass@1 {cms['arm5_pte_16k_apple_silicon']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, Clause F1 {cms['arm5_pte_16k_apple_silicon']['cleaned_32_strict']['clause_only_composite_f1']*100:.2f}%, row CI95 {_ci_str('arm5_pte_16k_apple_silicon')}",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cms_arms[arm5_pte_16k_apple_silicon]",
            "scope": "PyTorch PTELinear surrogate on A100, 2 rows/page, seed 42",
            "limitation": "170x smaller refers to deployed BF16 adapter bytes. Clause F1 (39.10%) and JSON (96.88%) are below base/LoRA.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_2mb_cliff",
            "label": "NVIDIA CUDA VMM 2 MiB cliff",
            "value": f"{vmm['granularity_minimum_bytes']} B ({vmm['ratio_vs_linux_4k']:.0f}x coarser than 4 KiB), {cms['arm6_pte_2mb_cuda_vmm']['adapter_kib']:.2f} KiB, pass@1 {cms['arm6_pte_2mb_cuda_vmm']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, neg flips {cms['arm6_pte_2mb_cuda_vmm']['cleaned_32_strict']['negation_flip_rate']*100:.2f}%, Gen PPL {cms['arm6_pte_2mb_cuda_vmm']['general_ppl_delta_pct']:+.2f}%",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cuda_vmm_probe / cms_arms[arm6_pte_2mb_cuda_vmm]",
            "scope": "NVIDIA A100-SXM4-40GB cuMemGetAllocationGranularity + 256 rows/granule PTE run",
            "limitation": "Only 48 granules per gate_proj; collapses pass@1 to 0.00% and degrades general PPL.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "sql_format_lock",
            "label": "Flavor B SQL-in-JSON format/template-lock diagnostic",
            "value": f"sql_base {sql['sql_base']['exact_match_rate']*100:.1f}% (NLL {sql['sql_base']['test_nll']:.5f}) -> sql_pte_4k {sql['sql_pte_4k']['exact_match_rate']*100:.1f}% (NLL {sql['sql_pte_4k']['test_nll']:.5f}, {sql['sql_pte_4k']['adapter_kib']:.3f} KiB)",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "sql_flavor_b",
            "scope": "n=32 queries across 4 unseen table schemas and 3 fixed SQL templates",
            "limitation": "Format/template-lock diagnostic, NOT open-ended Text-to-SQL reasoning: scorer parses line 1 only (json.loads(first_line)), prompts restate every field, and raw sql_base outputs were not saved in the v1 run.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "linux_4k_mmap_proof",
            "label": "Linux 4 KiB live C mmap proof (1 of 8 layers)",
            "value": f"hot_switch_ms={linux['hot_switch_ms']:.3f}, attach_a_ms={linux['attach_a_ms']:.3f}, remaps_a={linux['remaps_a']}, mismatches={linux['bitwise_mismatches_a']}/{linux['bitwise_mismatches_b']}",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "linux_4k_mmu_proof",
            "scope": "1 of 8 layers (layer_slot=0, 96 MiB), real Qwen3-8B layer12:gate_proj + both real .pte adapters, 512/12,288 GEMV rows",
            "limitation": "Not wired into full 8-layer model serving; A100 quality metrics used PyTorch PTELinear surrogate.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "macos_16k_mmap_proof",
            "label": "macOS 16 KiB live C mmap proof (1 of 8 layers)",
            "value": f"hot_switch_ms={macos['hot_switch_ms']:.3f}, attach_a_ms={macos['attach_a_ms']:.3f}, remaps_a={macos['remaps_a']}, mismatches={macos['bitwise_mismatches_a']}/{macos['bitwise_mismatches_b']}",
            "receipt_file": "results/macos_16k_mmu_proof.json",
            "receipt_path": "hot_switch_ms",
            "scope": "1 of 8 layers (layer_slot=0, 96 MiB), real 16 KiB Medicare adapter, 512/12,288 GEMV rows",
            "limitation": "Uses synthetic 96 MiB 0444 backing matrix and synthetic 16 KiB second flavor; not wired into full 8-layer serving. Synthetic README command uses 256x4096 (2 MiB) and does not reproduce 0.412 ms.",
            "verified_date": VERIFIED_DATE,
        },
    ]
    return {
        "repo": "pte-flavors",
        "generated_from": [
            "results/pte_flavors_a100_receipts.json",
            "results/macos_16k_mmu_proof.json",
        ],
        "run_log": "logs/pte_flavors_run_log.txt",
        "claims": claims,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify results/claims.json matches generated output.")
    args = ap.parse_args(argv)
    rendered = json.dumps(build_claims(), indent=2) + "\n"
    if args.check:
        if not OUT_CLAIMS.exists():
            print(f"[build_claims] FAIL: missing {OUT_CLAIMS}", file=sys.stderr)
            return 1
        actual = OUT_CLAIMS.read_text(encoding="utf-8")
        if actual != rendered:
            print(f"[build_claims] FAIL: {OUT_CLAIMS} is out of date; rerun scripts/build_claims.py", file=sys.stderr)
            return 1
        print(f"[build_claims] PASS: {OUT_CLAIMS.relative_to(REPO_ROOT)} matches receipts.")
        return 0
    OUT_CLAIMS.write_text(rendered, encoding="utf-8")
    print(f"[build_claims] Wrote {OUT_CLAIMS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
