# pte-flavors

Zero-byte-modified OS page-table (`mmap`) fine-tuning for `Qwen/Qwen3-8B` (`b968826d9c46`, Apache-2.0, BF16), evaluated on 32 SHA-256-locked federal Medicare coverage rules (`cms_verifier/`) and a 3-point hardware page-size scaling curve (`4 KiB` Linux, `16 KiB` Apple Silicon, `2 MiB` NVIDIA CUDA VMM).

**Credit:** Cleanroom MIT implementation inspired by Alexey Fateev (`@superalesha`) and [`alesha-pro/weird-silicon/02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning).

**Provenance:** [`results/claims.json`](results/claims.json) · [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) · [`logs/pte_flavors_run_log.txt`](logs/pte_flavors_run_log.txt) (tracked run log).

---

## Core Finding (and Scope)

Lock `Qwen3-8B` weights read-only (`chmod 0444`). Change **zero bytes** in the weight file. Instead, swap OS virtual memory page pointers via `mmap(PROT_READ, MAP_FIXED | MAP_SHARED)` using a tiny `.pte` swap table (`PTEADPT1`: 32-byte header + 8 bytes per pairwise swap).

**Execution scope:** A100 quality numbers below were measured with the PyTorch `PTELinear` surrogate (exact forward algebra, single seed `42`). Live OS `mmap` is proven in C on **1 of 8 layers** (`96 MiB`, `512/12,288` GEMV rows) and is not yet wired into full 8-layer model serving.

On **32 untouched SHA-256-locked CMS Medicare LCD rules** (`cleaned_32_strict`, `NVIDIA A100-SXM4-40GB`, `3,123.17s`, est. `4.6848` CUs; gold rows have `0` ICD-10 additions/removals and `30/32` cleaned rows are `admin_only`, so the discriminating signal is clause F1 over `~31` criteria / `~20` exclusions):

- **Linux `4 KiB` (`32.00 KiB` deployed BF16 adapter bytes, `64×` smaller than LoRA r8 deployed bytes; FP32 training state is `3.05M` logits ≈ `11.65 MiB` vs `~4 MiB` LoRA):** `95.36%` of LoRA's NLL drop, `100.00%` strict JSON (base is also `100.00%`), `45.81%` Clause F1 (single-seed `n=32` point estimate, row 95% CI `[43.55%, 53.97%]`, overlapping LoRA's `[37.46%, 52.66%]`), `28.12%` `pass@1` (below LoRA `43.75%`), `0.00%` negation flips (down from `9.38%`), flat general PPL (`28.5881`, `-0.09%`).
- **Linux `4 KiB` `gate_proj+up_proj` (`63.97 KiB` deployed bytes, `32×` smaller than LoRA r8 deployed bytes):** `47.83%` Clause F1 (row 95% CI `[43.63%, 55.69%]`, overlapping LoRA), `100.00%` strict JSON (matches base), `31.25%` `pass@1` (below LoRA `43.75%`), `0.00%` negation flips, lower general PPL (`27.4642`, `-4.02%`).
- **Apple Silicon `16 KiB` (`12.02 KiB` deployed bytes, `170×` smaller than LoRA r8 deployed bytes):** `95.39%` of LoRA's NLL drop (`0.81732`), `34.38%` `pass@1` (below LoRA `43.75%`), `39.10%` Clause F1 (below LoRA `42.66%`), `96.88%` JSON (below base `100.00%`), `0.00%` negation flips.
- **NVIDIA CUDA VMM `2 MiB` (`0.22 KiB`, 256 rows/granule):** **cliff.** `0.00%` `pass@1`, `9.38%` negation flips, `+17.30%` general PPL forgetting (`33.5651`).
- **Flavor B SQL-in-JSON format/template-lock diagnostic (`10.383 KiB`, `n=32` across 4 unseen table schemas × 3 fixed templates):** jumps from `0.0%` JSON / `0.0%` schema / `0.0%` exact (both base and random `32 KiB` control) to **`100.0%` / `100.0%` / `100.0%`**. Because `tasks.py` parses only line 1 as JSON and prompts restate every field (raw `sql_base` text was not logged in v1), this proves **strict format and template lock via page swaps**, not open-ended Text-to-SQL reasoning.

Sample `layer12:gate_proj` SHA-256 across every arm: `d39ccadb07836d63a0b55040f37d194fad8b41aba4a07bf467fcd1e6341b8c35` (`weights_sha256_unchanged: true`, asserted after every arm).

---

## 1. CMS Medicare 32-Rule Strict Verifier (`cleaned_32_strict`, single seed `42`)

| Arm | Deployed KiB | Entries | Test NLL | % of LoRA NLL Gain | Gen PPL (delta %) | JSON % | pass@1 % | Clause F1 % | Row F1 95% CI | Neg Flip % | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` | `0.00` | `0` | `1.72438` | `0.00%` | `28.6139` (`0.00%`) | `100.00%` | `0.00%` | `35.50%` | `32.1–41.3%` | `9.38%` | -- |
| `arm1_random_pte_4k` (placebo) | `32.00` | `4,092` | `1.76026` | `-3.77%` | `30.0570` (`+5.04%`) | `100.00%` | `0.00%` | `36.37%` | `32.5–42.9%` | `6.25%` | -- |
| `arm2_lora_r8` (`lr=2e-4`, no KL) | `2,048.00` | -- | `0.77344` | `100.00%` | `27.9509` (`-2.32%`) | `96.88%` | `43.75%` | `42.66%` | `37.5–52.7%` | `0.00%` | `226.32` |
| `arm3_pte_4k_gate` | `32.00` | `4,092` | `0.81753` | `95.36%` | `28.5881` (`-0.09%`) | `100.00%` | `28.12%` | `45.81%` | `43.6–54.0%` | `0.00%` | `440.84` |
| `arm4_pte_4k_gate_up` | `63.97` | `8,184` | `0.88491` | `88.28%` | `27.4642` (`-4.02%`) | `100.00%` | `31.25%` | `47.83%` | `43.6–55.7%` | `0.00%` | `651.44` |
| `arm5_pte_16k_apple_silicon` | `12.02` | `1,535` | `0.81732` | `95.39%` | `29.0850` (`+1.65%`) | `96.88%` | `34.38%` | `39.10%` | `35.0–48.5%` | `0.00%` | `275.18` |
| `arm6_pte_2mb_cuda_vmm` | `0.22` | `24` | `1.15532` | `59.84%` | `33.5651` (`+17.30%`) | `100.00%` | `0.00%` | `38.10%` | `35.4–44.6%` | `9.38%` | `172.74` |

*Note:* `Clause F1` is `clause_only_composite_f1` (`0.5 * criteria + 0.5 * exclusions`). `Row F1 95% CI` is `clause_only_row_ci95` (bootstrap CI over row-level F1). All PTE and LoRA 95% CIs overlap on `n=32`; LoRA leads NLL and `pass@1`. Base is already `100.00%` strict JSON.

## 2. Flavor B: SQL-in-JSON Format/Template-Lock Diagnostic (`n=32`, 4 unseen tables × 3 fixed templates)

Only line 1 of each output is parsed with `json.loads`, and prompts restate every field. Raw `sql_base` text was not logged in the v1 run (added as `preds_sql_*.jsonl` for future runs). This tests strict single-line format and template lock, not open Text-to-SQL.

| Arm | Deployed KiB | Entries | Test NLL | JSON Valid % | Schema OK % | Exact Match % | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sql_base` | `0.00` | `0` | `0.31110` | `0.0%` | `0.0%` | `0.0%` | -- |
| `sql_random_4k` (placebo) | `32.00` | `4,092` | `0.31074` | `0.0%` | `0.0%` | `0.0%` | -- |
| `sql_pte_4k` | `10.383` | `1,325` | `0.00001` | `100.0%` | `100.0%` | `100.0%` | `228.65` |

## 3. 3-Point Hardware Page-Size & Live C `mmap` Proofs (1 of 8 Layers)

- **CUDA VMM probe (`NVIDIA A100-SXM4-40GB`, driver `13000`):** `granularity_minimum_bytes = 2,097,152` (`2.0 MiB`), `512.0×` coarser than Linux `4 KiB`, `128.0×` coarser than Apple Silicon `16 KiB`, `256` BF16 rows per granule (`48` granules per `gate_proj`).
- **Live Linux `4-KiB` C `mmap` proof** (single layer `layer_slot=0`, real `Qwen3-8B` `layer12:gate_proj`, `100,663,296` B `0444`, real Flavor A Medicare `32.00 KiB` ↔ real Flavor B SQL `10.383 KiB`):
  - `remaps_a`: `1,244` (`622/4,092` = `15.2%` of full-adapter swaps; `1,166` changed rows), `remaps_b`: `442` (`221/1,325` = `16.7%` of full-adapter swaps; `429` changed rows)
  - `attach_a_ms`: `5.054`, `attach_b_ms`: `1.861`, **`hot_switch_ms`: `3.081`** (1 of 8 layers)
  - `bitwise_mismatches_a`: `0`, `bitwise_mismatches_b`: `0`, `sha256_unchanged`: `true`
  - `gemv_base_ms`: `2.936` vs `gemv_mmu_a_ms`: `2.920` (copy fallback: `2.932`, measured over `512/12,288` rows)
  - `smaps_rollup_kb`: `rss=493264`, `pss=295321`, `shared_clean=1472`, `private_dirty=196880` (`pss - private_dirty = 98,441 KiB` confirms ~1× `96 MiB` physical sharing across the 3 `mmap` views; the two `96 MiB` `copy_a`/`copy_b` buffers explain `private_dirty`)
- **Live Apple Silicon macOS `16-KiB` C `mmap` proof** (single layer `layer_slot=0`, `os: "darwin"`, `os_page_bytes: 16384`, `100,663,296` B `0444` **synthetic backing**, real `adapters/flavor_a_medicare_16k.pte` ↔ **synthetic** `16-KiB` Flavor B):
  - `remaps_a`: `384` (`192/1,535` = `12.5%` of full-adapter swaps; `768` changed rows)
  - `attach_a_ms`: `0.400`, `attach_b_ms`: `0.390`, **`hot_switch_ms`: `0.412`** (1 of 8 layers, synthetic buffer/Flavor B)
  - `bitwise_mismatches_a`: `0`, `bitwise_mismatches_b`: `0`, `sha256_unchanged`: `true`
  - `gemv_base_ms`: `0.923` vs `gemv_mmu_a_ms`: `0.924` (copy fallback: `0.937`, measured over `512/12,288` rows)

## 60-Second Playable Proof

```bash
# 1. Compile and run the portable C mmap proof (synthetic 256x4096 = 2 MiB matrix; checks mechanics, not 0.412 ms timing)
cc -O3 -Wall -Wextra -Wconversion -Werror csrc/pte_mmu_proof.c -o /tmp/pte_mmu_proof -lm
/tmp/pte_mmu_proof --synthetic 256 4096

# 2. Run unit tests (parity, validation guards, overlapping C swaps, traversal check)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 3. CPU dry-run geometry, dataset, claims & audit verification
PYTHONPATH=. python3 colab/run_pte_flavors.py --dry-run-cpu
python3 scripts/audit_public_repo.py
```

## Summary of Limits

See [`RESULTS_AND_LIMITS.md`](RESULTS_AND_LIMITS.md) for the full breakdown: single seed (`42`), overlapping 95% CIs on Clause F1 (`n=32`), LoRA leading NLL/`pass@1` (and single LoRA hyperparameter setting), FP32 training state larger than LoRA, CMS gold rows having `0` ICD-10 changes (`30/32` `admin_only`), SQL line-1 format/template-lock diagnostic, PyTorch surrogate A100 eval vs 1-of-8-layer live C `mmap` proof, synthetic macOS backing + second flavor, and the CUDA VMM `2 MiB` cliff.

## Repository Layout

- `pte_flavors/` — `PTELinear`, `LoRALinear`, validated `PTEADPT1` binary export/load, CMS & SQL datasets
- `csrc/pte_mmu_proof.c` — hardened portable Linux/macOS `mmap` + SHA-256 + GEMV proof (composed `v2p` swaps)
- `csrc/cuda_vmm_probe.cu` — `cuMemGetAllocationGranularity` hardware probe
- `colab/run_pte_flavors.py` — full A100 runner (aligned prompt truncation, `preds_sql_*.jsonl`, multi-seed/LoRA flags)
- `adapters/*.pte` — all 5 real trained adapters (`0.22 KiB` to `63.97 KiB`)
- `results/` — `pte_flavors_a100_receipts.json`, `macos_16k_mmu_proof.json`, `claims.json`
- `logs/` — tracked raw run log (`pte_flavors_run_log.txt`)
- `scripts/` — `build_claims.py`, `audit_public_repo.py`, `build_colab_notebook.py`, `extract_receipt.py`
- `cms_verifier/` — untouched SHA-256-locked 32-rule CMS Medicare verifier

## License

MIT — see [LICENSE](LICENSE).
