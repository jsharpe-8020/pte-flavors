# pte-flavors

Zero-byte-modified OS page-table (`mmap`) fine-tuning for `Qwen/Qwen3-8B` (`b968826d9c46`, Apache-2.0, BF16), evaluated across **3 seeds (`42, 43, 44`)** plus a **matched LoRA sweep** (`lr`, `KL`, projections) on 32 SHA-256-locked federal Medicare coverage rules (`cms_verifier/`), a 3-point hardware page-size scaling curve (`4 KiB` Linux, `16 KiB` Apple Silicon, `2 MiB` NVIDIA CUDA VMM), and an **8-layer macOS `16 KiB` C `mmap` proof**.

**Credit:** Cleanroom MIT implementation inspired by Alexey Fateev (`@superalesha`) and [`alesha-pro/weird-silicon/02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning).

**Provenance:** [`results/claims.json`](results/claims.json) · [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) · [`logs/pte_flavors_v2_run_log.txt`](logs/pte_flavors_v2_run_log.txt) · [`logs/pte_flavors_run_log.txt`](logs/pte_flavors_run_log.txt).

---

## Core Finding (3 Seeds + Matched LoRA)

Lock `Qwen3-8B` weights read-only (`chmod 0444`). Change **zero bytes** in the weight file. Instead, swap OS virtual memory page pointers via `mmap(PROT_READ, MAP_FIXED | MAP_SHARED)` using a tiny `.pte` swap table (`PTEADPT1`: 32-byte header + 8 bytes per pairwise swap).

**Execution scope:** A100 quality numbers below come from the PyTorch `PTELinear` surrogate (exact forward algebra). Live OS `mmap` is proven in C on **all 8 edit layers** on macOS (`16 KiB`, `768 MiB` synthetic `0444` backing, `1,535` real swaps, `3.479 ms` median round-trip hot-switch) and on **1 of 8 layers** on Linux (`4 KiB`, real `Qwen3-8B` `layer12:gate_proj` bytes, `3.081 ms` hot-switch).

On **32 untouched SHA-256-locked CMS Medicare LCD rules** (`cleaned_32_strict`, `NVIDIA A100-SXM4-40GB`, `8,750.35s`, est. `13.13` CUs, **3 seeds: `42, 43, 44`**; gold rows have `0` ICD-10 additions/removals and `30/32` cleaned rows are `admin_only`, so the discriminating signal is clause F1 over `~31` criteria / `~20` exclusions):

- **Linux `4 KiB` `gate_proj+up_proj` (`63.97 KiB` deployed bytes, `64×` smaller than matched LoRA `4,096 KiB`):** **`47.94% ± 1.10%` Clause F1** (`47.15% / 47.48% / 49.20%`) — **every seed strictly beats all 8 LoRA runs** (`41.03%–45.25%`), with row-F1 bootstrap 95% CIs vs matched LoRA excluding zero on **2/3 seeds** (`s42: +6.70 pp [+1.01, +13.60]`, `s43: +5.75 pp [+0.80, +11.88]`, `s44: +0.31 pp [-7.21, +7.57]`). Achieves **`100.00%` JSON on all 3 seeds**, **`0.00%` negation flips on all 3 seeds**, and ties matched LoRA on **`pass@1` (`32.29% ± 9.02%`)** while trailing v1 `gate_proj` LoRA (`36.46% ± 4.77%`).
- **Linux `4 KiB` `gate_proj` (`32.00 KiB`, `128×` smaller than matched LoRA):** **`45.31% ± 2.46%` Clause F1** (edges matched LoRA `44.79%`), `98.96%` JSON, `29.17% ± 7.86%` `pass@1`, `0.00%` negation flips.
- **Matched LoRA r8 winner (`gate_proj+up_proj`, `lr=2e-4`, `kl=0.15`, `4,096 KiB`):** best of a 4-config seed-42 sweep; **`44.79% ± 0.45%` Clause F1**, `32.29% ± 3.61%` `pass@1`, `98.96%` JSON, `0.00%` negation flips, lowest general PPL (`27.042`).
- **Apple Silicon `16 KiB` `gate_proj` (`12.02 KiB`, `341×` smaller than matched LoRA):** **`40.97% ± 3.00%` Clause F1**, `98.96%` JSON, `23.96% ± 4.77%` `pass@1`, `0.00%` negation flips.
- **NVIDIA CUDA VMM `2 MiB` (`0.22 KiB`, 256 rows/granule, v1 seed 42):** **cliff.** `0.00%` `pass@1`, `9.38%` negation flips, `+17.30%` general PPL forgetting (`33.5651`).
- **Flavor B SQL-in-JSON (rescored with fixed full-JSON parser):** Qwen3-8B already outputs `100.0%` valid JSON and `100.0%` schema-ok (the legacy v1 line-1 parser misreported multiline pretty-printed JSON as `0%`). Real template/alias/semicolon exact-match progression across `n=32` unseen-table queries: **`0.0%` (`sql_base`) → `37.5%` (`sql_random_4k`, `32.00 KiB`) → `100.0%` (`sql_pte_4k`, `10.734 KiB`, `NLL = 0.00004`)**.

Sample `layer12:gate_proj` SHA-256 across every arm: `d39ccadb07836d63a0b55040f37d194fad8b41aba4a07bf467fcd1e6341b8c35` (`weights_sha256_unchanged: true`, asserted after every arm).

---

## 1. CMS Medicare 32-Rule Strict Verifier (`v2`, 3 Seeds `42/43/44` + Matched LoRA)

| Arm (`n` seeds) | Deployed KiB | Test NLL (mean) | Gen PPL (mean) | JSON % | pass@1 % (mean ± std) | Clause F1 % (mean ± std) | Neg Flip % | Train s / Seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` (`1`) | `0.00` | `1.7244` | `28.614` | `100.00%` | `0.00%` | `35.50%` | `9.38%` | -- |
| `arm2_lora_r8_gate` (`3`, `lr=2e-4`, no KL) | `2,048.00` | **`0.7761`** | `28.075` | `96.88%` | **`36.46%`** ± 4.77% | `41.40%` ± 0.39% | `0.00%` | `214.1` |
| `arm2b_lora_r8_matched` (`3`, `gate+up`, `lr=2e-4`, `kl=0.15`) | `4,096.00` | `0.8079` | **`27.042`** | `98.96%` | `32.29%` ± 3.61% | `44.79%` ± 0.45% | `0.00%` | `248.4` |
| `arm3_pte_4k_gate` (`3`) | `32.00` | `0.8099` | `28.300` | `98.96%` | `29.17%` ± 7.86% | `45.31%` ± 2.46% | `0.00%` | `437.4` |
| **`arm4_pte_4k_gate_up` (`3`)** | **`63.97`** | `0.8658` | `27.855` | **`100.00%`** | `32.29%` ± 9.02% | **`47.94%` ± 1.10%** | **`0.00%`** | `645.6` |
| `arm5_pte_16k_apple_silicon` (`3`) | `12.02` | `0.8151` | `28.442` | `98.96%` | `23.96%` ± 4.77% | `40.97%` ± 3.00% | `0.00%` | `272.6` |
| `arm6_pte_2mb_cuda_vmm` (`1`, v1) | `0.22` | `1.1553` | `33.565` | `100.00%` | `0.00%` | `38.10%` | `9.38%` | `172.7` |

**Seed-42 LoRA hyperparameter sweep (`lora_sweep_seed42`):**

| Config | Deployed KiB | Test NLL | Gen PPL | JSON % | pass@1 % | Clause F1 % | Neg Flip % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lora_r8_gate_lr2e4_kl0` | `2,048` | `0.7750` | `27.982` | `96.88%` | `37.50%` | `41.80%` | `0.00%` |
| `lora_r8_gate_up_lr2e4_kl015` *(winner)* | `4,096` | `0.8090` | `27.034` | `100.00%` | `28.12%` | `44.35%` | `0.00%` |
| `lora_r8_gate_up_lr5e4_kl015` | `4,096` | `0.9960` | `27.030` | `96.88%` | `18.75%` | `44.21%` | `0.00%` |
| `lora_r8_gate_lr5e4_kl015` | `2,048` | `0.9458` | `27.680` | `90.62%` | `18.75%` | `41.53%` | `0.00%` |

*Note:* "`64×` / `128×` / `341×` smaller" compares **deployed BF16 adapter bytes** only. During training, `PTELinear` stores FP32 routing logits (`~11.65 MiB` for `gate_proj`, `~23.30 MiB` for `gate_proj+up_proj`), larger than LoRA r8's FP32 training state (`~4–8 MiB`). Per-record CMS predictions (`preds_*.jsonl`) and verifier outputs (`verifier_*.json`) for all v2 arms live in `results/`.

## 2. Flavor B: SQL-in-JSON Template-Lock Diagnostic (`v2`, `n=32`, Full-JSON Parser)

We fixed a bug in `pte_flavors/tasks.py` where `json.loads(text.splitlines()[0])` misreported valid multiline pretty-printed JSON from `sql_base` and `sql_random_4k` as `0%` valid JSON. Rescoring the saved `results/preds_sql_*_v2.jsonl` files with full-string `json.loads`:

| Arm | Deployed KiB | Entries | Test NLL | Full-JSON Valid % | Schema OK % | Exact Match % | Legacy Line-1 JSON % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sql_base` | `0.00` | `0` | `0.31110` | **`100.0%`** | **`100.0%`** | **`0.0%`** | `0.0%` *(parser bug)* |
| `sql_random_4k` (placebo) | `32.00` | `4,092` | `0.31074` | **`100.0%`** | **`100.0%`** | **`37.5%`** | `0.0%` *(parser bug)* |
| `sql_pte_4k` | `10.734` | `1,370` | `0.00004` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `100.0%` |

This proves **strict template/alias/semicolon lock** via `10.734 KiB` of page swaps (`sql_base` uses `average_total_due` without trailing `;`), **not** open-ended Text-to-SQL reasoning.

## 3. 3-Point Hardware Page-Size & Live C `mmap` Proofs

- **CUDA VMM probe (`NVIDIA A100-SXM4-40GB`, driver `13000`):** `granularity_minimum_bytes = 2,097,152` (`2.0 MiB`), `512×` coarser than Linux `4 KiB`, `128×` coarser than Apple Silicon `16 KiB`, `256` BF16 rows per granule (`48` granules per `gate_proj`).
- **Live macOS `16-KiB` ALL-8-LAYER C `mmap` proof** ([`results/macos_16k_8layer_mmu_proof.json`](results/macos_16k_8layer_mmu_proof.json)): `8` layers × `96 MiB` = **`768 MiB` (`805,306,368` B)** contiguous `0444` synthetic backing, **all `1,535` real swaps** from `adapters/flavor_a_medicare_16k.pte`, `3,070` OS `mmap` remaps, `6,140` changed rows, **`0` bitwise mismatches**, **`sha256_unchanged: true`**, median of 5 warm cycles: **`3.056 ms` attach / `0.427 ms` restore / `3.479 ms` full round-trip hot-switch**.
- **Live Linux `4-KiB` C `mmap` proof (1 of 8 layers, v1):** real `Qwen3-8B` `layer12:gate_proj` bytes + both real `.pte` adapters (`Medicare` ↔ `SQL`), `1,244` remaps, `0` mismatches, **`3.081 ms`** hot-switch, `smaps_rollup_kb` confirms `~1×` `96 MiB` physical sharing.
- **Live macOS `16-KiB` C `mmap` proof (1 of 8 layers, v1):** `384` remaps, `0` mismatches, **`0.412 ms`** hot-switch (synthetic `96 MiB` backing + synthetic second flavor).

## 60-Second Playable Proof

```bash
# 1. Compile and run the portable C mmap proof (checks mechanics & overlapping swaps)
cc -O3 -Wall -Wextra -Wconversion -Werror csrc/pte_mmu_proof.c -o /tmp/pte_mmu_proof -lm
/tmp/pte_mmu_proof --synthetic 256 4096
/tmp/pte_mmu_proof --multi-layer 8 adapters/flavor_a_medicare_16k.pte

# 2. Run unit tests (parity, validation guards, overlapping C swaps, multiline SQL JSON)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 3. CPU dry-run, claims & audit verification
PYTHONPATH=. python3 colab/run_pte_flavors.py --dry-run-cpu
python3 scripts/build_claims.py --check
python3 scripts/audit_public_repo.py
```

## Summary of Limits

See [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) for full caveats: deployed bytes vs FP32 training logits, `pass@1` variance (`±9.02%`) and v1 LoRA leading `pass@1` (`36.46%`), CMS gold rows having `0` ICD-10 changes (`30/32` `admin_only`), SQL template-lock scope + multiline parser fix disclosure, PyTorch surrogate quality eval vs synthetic-backing 8-layer macOS C `mmap`, and the CUDA VMM `2 MiB` cliff.

Licensed under [MIT](LICENSE).
