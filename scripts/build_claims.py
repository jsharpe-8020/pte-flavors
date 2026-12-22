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

sys.path.insert(0, str(REPO_ROOT))
from pte_flavors.tasks import score_sql_json_predictions  # noqa: E402


def _by_arm(rows: list[dict[str, Any]], key: str = "arm") -> dict[str, dict[str, Any]]:
    return {str(r[key]): r for r in rows}


def _rescore_sql_jsonl(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = [r["prediction"] for r in rows]
    tgts = [{"target_json": r["target_json"]} for r in rows]
    return score_sql_json_predictions(preds, tgts)


def build_claims() -> dict[str, Any]:
    a100 = json.loads((RESULTS_DIR / "pte_flavors_a100_receipts.json").read_text(encoding="utf-8"))
    v2 = json.loads((RESULTS_DIR / "pte_flavors_v2_multiseed_receipts.json").read_text(encoding="utf-8"))
    macos = json.loads((RESULTS_DIR / "macos_16k_mmu_proof.json").read_text(encoding="utf-8"))
    macos8 = json.loads((RESULTS_DIR / "macos_16k_8layer_mmu_proof.json").read_text(encoding="utf-8"))

    agg = v2["cms_aggregates"]
    cms_v1 = _by_arm(a100["cms_arms"])
    sql_v2 = _by_arm(v2["sql_flavor_b"])
    linux = a100["linux_4k_mmu_proof"]
    vmm = a100["cuda_vmm_probe"]

    sql_base_full = _rescore_sql_jsonl(RESULTS_DIR / "preds_sql_sql_base_v2.jsonl")
    sql_rand_full = _rescore_sql_jsonl(RESULTS_DIR / "preds_sql_sql_random_4k_v2.jsonl")
    sql_pte_full = _rescore_sql_jsonl(RESULTS_DIR / "preds_sql_sql_pte_4k_v2.jsonl")

    def _fmt_agg(key: str) -> str:
        g = agg[key]
        return (
            f"{g['adapter_kib']['mean']:.2f} KiB, "
            f"F1 {g['clause_only_composite_f1']['mean']*100:.2f}% ± {g['clause_only_composite_f1']['std']*100:.2f}%, "
            f"pass@1 {g['pass_at_1_rate']['mean']*100:.2f}% ± {g['pass_at_1_rate']['std']*100:.2f}%, "
            f"JSON {g['json_validity_rate']['mean']*100:.2f}%, "
            f"neg {g['negation_flip_rate']['mean']*100:.2f}%, "
            f"NLL {g['cms_test_nll']['mean']:.4f}, "
            f"gen PPL {g['general_ppl']['mean']:.3f}"
        )

    ci4 = v2["paired_bootstrap_ci95_vs_base_and_lora"]
    claims = [
        {
            "id": "weights_sha256",
            "label": "Sample layer12:gate_proj SHA-256 unchanged",
            "value": v2["sample_layer12_gate_sha256"],
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "sample_layer12_gate_sha256",
            "scope": "Qwen/Qwen3-8B@b968826d9c46 layer12:gate_proj BF16 bytes across v1 and v2 runs",
            "limitation": "Zero-byte modification asserted by _assert_immutable after every arm; Linux C proof hashed real layer12 bytes, macOS C proofs hashed synthetic 0444 buffers.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_base_v2",
            "label": "Base Qwen3-8B CMS cleaned_32_strict",
            "value": _fmt_agg("arm0_base"),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm0_base",
            "scope": "n=32 cleaned CMS Medicare LCD rules, greedy decode",
            "limitation": "Base is already 100.00% strict JSON; gold rows contain 0 ICD-10 additions/removals and 30/32 cleaned rows are admin_only.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_lora_v1_3seed",
            "label": "LoRA r8 baseline (gate_proj, lr=2e-4, no KL, 3 seeds)",
            "value": _fmt_agg("arm2_lora_r8_gate"),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm2_lora_r8_gate",
            "scope": "180 steps, gate_proj only, seeds 42/43/44, A100-SXM4-40GB",
            "limitation": "Leads strict pass@1 (36.46%) and NLL (0.7761), but trails arm4 PTE on Clause F1 (41.40% vs 47.94%) and JSON (96.88% vs 100.00%).",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_lora_matched_3seed",
            "label": "Matched LoRA r8 winner (gate_proj+up_proj, lr=2e-4, kl=0.15, 3 seeds)",
            "value": _fmt_agg("arm2b_lora_r8_matched"),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm2b_lora_r8_matched",
            "scope": "Best of 4-config seed-42 sweep (lr/KL/projections), evaluated across seeds 42/43/44",
            "limitation": "Deployed BF16 adapter is 4,096 KiB (64x larger than arm4 PTE). Leads general PPL (27.042) and NLL (0.8079), ties pass@1 (32.29%), trails arm4 on Clause F1 (44.79% vs 47.94%).",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_4k_gate_3seed",
            "label": "Linux 4 KiB PTE (gate_proj, 3 seeds)",
            "value": _fmt_agg("arm3_pte_4k_gate"),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm3_pte_4k_gate",
            "scope": "PyTorch PTELinear surrogate on A100, seeds 42/43/44, 128x smaller than matched LoRA",
            "limitation": "FP32 training state (~11.65 MiB logits) is larger than LoRA (~4-8 MiB). Seed-level pass@1 (29.17% ± 7.86%) has higher variance than LoRA.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_4k_gate_up_3seed",
            "label": "Linux 4 KiB PTE (gate_proj+up_proj, 3 seeds)",
            "value": (
                f"{_fmt_agg('arm4_pte_4k_gate_up')}; "
                f"row-F1 bootstrap delta vs matched LoRA s42={ci4['arm4_pte_4k_gate_up_s42']['vs_lora_matched_s0_clause_f1']['delta']:+.4f} "
                f"[{ci4['arm4_pte_4k_gate_up_s42']['vs_lora_matched_s0_clause_f1']['ci95_low']:+.4f}, {ci4['arm4_pte_4k_gate_up_s42']['vs_lora_matched_s0_clause_f1']['ci95_high']:+.4f}], "
                f"s43={ci4['arm4_pte_4k_gate_up_s43']['vs_lora_matched_s0_clause_f1']['delta']:+.4f} "
                f"[{ci4['arm4_pte_4k_gate_up_s43']['vs_lora_matched_s0_clause_f1']['ci95_low']:+.4f}, {ci4['arm4_pte_4k_gate_up_s43']['vs_lora_matched_s0_clause_f1']['ci95_high']:+.4f}], "
                f"s44={ci4['arm4_pte_4k_gate_up_s44']['vs_lora_matched_s0_clause_f1']['delta']:+.4f} "
                f"[{ci4['arm4_pte_4k_gate_up_s44']['vs_lora_matched_s0_clause_f1']['ci95_low']:+.4f}, {ci4['arm4_pte_4k_gate_up_s44']['vs_lora_matched_s0_clause_f1']['ci95_high']:+.4f}]"
            ),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm4_pte_4k_gate_up",
            "scope": "PyTorch PTELinear surrogate on A100, seeds 42/43/44, 64x smaller than matched LoRA",
            "limitation": "All 3 seeds strictly beat all 8 LoRA runs on Clause F1 (47.15%-49.20% vs 41.03%-45.25%); row bootstrap CI vs matched LoRA excludes 0 on 2/3 seeds (s42, s43). Pass@1 matches matched LoRA (32.29%) with higher variance (±9.02%) and trails v1 LoRA (36.46%). Deployed BF16 adapter bytes only; FP32 training logits are ~23.30 MiB.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_16k_apple_3seed",
            "label": "Apple Silicon 16 KiB PTE (gate_proj, 3 seeds)",
            "value": _fmt_agg("arm5_pte_16k_apple_silicon"),
            "receipt_file": "results/pte_flavors_v2_multiseed_receipts.json",
            "receipt_path": "cms_aggregates.arm5_pte_16k_apple_silicon",
            "scope": "PyTorch PTELinear surrogate on A100, 2 rows/page, seeds 42/43/44",
            "limitation": "12.02 KiB (341x smaller than matched LoRA deployed bytes); Clause F1 (40.97%) and pass@1 (23.96%) trail 4 KiB PTE and LoRA.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "cms_pte_2mb_cliff",
            "label": "NVIDIA CUDA VMM 2 MiB cliff (v1)",
            "value": f"{vmm['granularity_minimum_bytes']} B ({vmm['ratio_vs_linux_4k']:.0f}x coarser than 4 KiB), {cms_v1['arm6_pte_2mb_cuda_vmm']['adapter_kib']:.2f} KiB, pass@1 {cms_v1['arm6_pte_2mb_cuda_vmm']['cleaned_32_strict']['pass_at_1_rate']*100:.2f}%, neg flips {cms_v1['arm6_pte_2mb_cuda_vmm']['cleaned_32_strict']['negation_flip_rate']*100:.2f}%, Gen PPL {cms_v1['arm6_pte_2mb_cuda_vmm']['general_ppl_delta_pct']:+.2f}%",
            "receipt_file": "results/pte_flavors_a100_receipts.json",
            "receipt_path": "cuda_vmm_probe / cms_arms[arm6_pte_2mb_cuda_vmm]",
            "scope": "NVIDIA A100-SXM4-40GB cuMemGetAllocationGranularity + 256 rows/granule PTE run (v1, seed 42)",
            "limitation": "Only 48 granules per gate_proj; collapses pass@1 to 0.00% and degrades general PPL.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "sql_format_lock_v2",
            "label": "Flavor B SQL-in-JSON template-lock diagnostic (v2, full-JSON rescored)",
            "value": (
                f"full-JSON exact match: sql_base {sql_base_full['exact_match_rate']*100:.1f}% "
                f"(JSON {sql_base_full['json_validity_rate']*100:.1f}%, schema {sql_base_full['schema_ok_rate']*100:.1f}%, NLL {sql_v2['sql_base']['test_nll']:.5f}) "
                f"-> sql_random_4k {sql_rand_full['exact_match_rate']*100:.1f}% "
                f"(JSON {sql_rand_full['json_validity_rate']*100:.1f}%, schema {sql_rand_full['schema_ok_rate']*100:.1f}%, 32.00 KiB) "
                f"-> sql_pte_4k {sql_pte_full['exact_match_rate']*100:.1f}% "
                f"(JSON {sql_pte_full['json_validity_rate']*100:.1f}%, schema {sql_pte_full['schema_ok_rate']*100:.1f}%, NLL {sql_v2['sql_pte_4k']['test_nll']:.5f}, {sql_v2['sql_pte_4k']['adapter_kib']:.3f} KiB)"
            ),
            "receipt_file": "results/preds_sql_sql_base_v2.jsonl",
            "receipt_path": "rescore via pte_flavors.tasks.score_sql_json_predictions",
            "scope": "n=32 queries across 4 unseen table schemas and 3 fixed SQL templates",
            "limitation": "Legacy single-line scorer (text.splitlines()[0]) misreported valid pretty-printed multiline JSON from sql_base/sql_random_4k as 0% JSON; fixed in tasks.py. Real gap is exact template/alias/semicolon lock (0% -> 37.5% random -> 100.0% PTE), not open-ended Text-to-SQL reasoning.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "linux_4k_mmap_proof",
            "label": "Linux 4 KiB live C mmap proof (1 of 8 layers, v1)",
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
            "limitation": "Uses synthetic 96 MiB 0444 backing matrix and synthetic 16 KiB second flavor.",
            "verified_date": VERIFIED_DATE,
        },
        {
            "id": "macos_16k_8layer_mmap_proof",
            "label": "macOS 16 KiB live C mmap proof (all 8 layers)",
            "value": f"n_layers={macos8['n_layers']}, entries={macos8['pte_entries_applied']}, remaps={macos8['total_remaps']}, changed_rows={macos8['total_changed_rows']}, attach_ms={macos8['median_attach_all_layers_ms']:.3f}, restore_ms={macos8['median_restore_all_layers_ms']:.3f}, hot_switch_ms={macos8['median_hot_switch_all_layers_ms']:.3f}, mismatches={macos8['total_bitwise_mismatches']}",
            "receipt_file": "results/macos_16k_8layer_mmu_proof.json",
            "receipt_path": "median_hot_switch_all_layers_ms",
            "scope": "All 8 edit layers (768 MiB contiguous 0444 backing), all 1,535 real swaps from adapters/flavor_a_medicare_16k.pte, median of 5 restore+attach cycles",
            "limitation": "Uses synthetic 768 MiB 0444 BF16 backing buffer (all swap entries are real).",
            "verified_date": VERIFIED_DATE,
        },
    ]
    return {
        "repo": "pte-flavors",
        "generated_from": [
            "results/pte_flavors_v2_multiseed_receipts.json",
            "results/pte_flavors_a100_receipts.json",
            "results/macos_16k_mmu_proof.json",
            "results/macos_16k_8layer_mmu_proof.json",
            "results/preds_sql_sql_base_v2.jsonl",
            "results/preds_sql_sql_random_4k_v2.jsonl",
            "results/preds_sql_sql_pte_4k_v2.jsonl",
        ],
        "run_logs": [
            "logs/pte_flavors_v2_run_log.txt",
            "logs/pte_flavors_run_log.txt",
        ],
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
