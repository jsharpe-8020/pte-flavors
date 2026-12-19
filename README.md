# pte-flavors

Zero-byte-modified OS page-table (`mmap`) fine-tuning for `Qwen/Qwen3-8B` (`b968826d9c46`, Apache-2.0, BF16), evaluated on 32 SHA-256-locked federal Medicare coverage rules (`cms_verifier/`) and a 3-point hardware page-size scaling curve (`4 KiB` Linux, `16 KiB` Apple Silicon, `2 MiB` NVIDIA CUDA VMM).

**Credit:** Cleanroom MIT implementation inspired by Alexey Fateev (`@superalesha`) and [`alesha-pro/weird-silicon/02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning).

---

## Core Finding

Lock `Qwen3-8B` weights read-only (`chmod 0444`). Change **zero bytes** in the weight file. Instead, swap OS virtual memory page pointers via `mmap(PROT_READ, MAP_FIXED | MAP_SHARED)` using a tiny `.pte` swap table (`PTEADPT1`: 32-byte header + 8 bytes per pairwise swap).

On **32 untouched SHA-256-locked CMS Medicare LCD rules** (`cleaned_32_strict`, `NVIDIA A100-SXM4-40GB`, `3,123.17s`, est. `4.6848` CUs):

- **Linux `4 KiB` (`32.00 KiB`, 64x smaller than LoRA r8):** `95.36%` of LoRA's NLL drop, **`100.00%`** strict JSON (vs LoRA `96.88%`), **`45.81%`** Clause F1 (beats LoRA `42.66%` by `+3.15` pts), **`0.00%`** negation flips (down from `9.38%`), flat general PPL (`28.5881`, `-0.09%`).
- **Linux `4 KiB` `gate_proj+up_proj` (`63.97 KiB`, 32x smaller than LoRA r8):** **`47.83%`** Clause F1 (`+5.17` pts above LoRA), **`100.00%`** strict JSON, **`31.25%`** pass@1, **`0.00%`** negation flips, better general PPL (`27.4642`, `-4.02%`).
- **Apple Silicon `16 KiB` (`12.02 KiB`, 170x smaller than LoRA r8):** `95.39%` of LoRA's NLL drop (`0.81732`), **`34.38%`** pass@1 (`+6.26` pts vs 4-KiB `gate_proj`), **`0.00%`** negation flips.
- **NVIDIA CUDA VMM `2 MiB` (`0.22 KiB`, 256 rows/granule):** **cliff.** `0.00%` pass@1, `9.38%` negation flips, `+17.30%` general PPL forgetting (`33.5651`).
- **Flavor B SQL-in-JSON (`10.38 KiB`, `n=32` unseen tables):** jumps from `0.0%` JSON / `0.0%` schema / `0.0%` exact (both base and random `32 KiB` control) to **`100.0%` / `100.0%` / `100.0%`**.

Sample `layer12:gate_proj` SHA-256 across every arm: `d39ccadb07836d63a0b55040f37d194fad8b41aba4a07bf467fcd1e6341b8c35` (`weights_sha256_unchanged: true`).

---

## 1. CMS Medicare 32-Rule Strict Verifier (`cleaned_32_strict`)

| Arm | Adapter KiB | Entries | Test NLL | % of LoRA NLL Gain | Gen PPL (delta %) | JSON % | pass@1 % | Clause F1 % | Neg Flip % | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base` | `0.00` | `0` | `1.72438` | `0.00%` | `28.6139` (`0.00%`) | `100.00%` | `0.00%` | `35.50%` | `9.38%` | -- |
| `arm1_random_pte_4k` (placebo) | `32.00` | `4,092` | `1.76026` | `-3.77%` | `30.0570` (`+5.04%`) | `100.00%` | `0.00%` | `36.37%` | `6.25%` | -- |
| `arm2_lora_r8` | `2,048.00` | -- | `0.77344` | `100.00%` | `27.9509` (`-2.32%`) | `96.88%` | `43.75%` | `42.66%` | `0.00%` | `226.32` |
| `arm3_pte_4k_gate` | `32.00` | `4,092` | `0.81753` | `95.36%` | `28.5881` (`-0.09%`) | `100.00%` | `28.12%` | `45.81%` | `0.00%` | `440.84` |
| `arm4_pte_4k_gate_up` | `63.97` | `8,184` | `0.88491` | `88.28%` | `27.4642` (`-4.02%`) | `100.00%` | `31.25%` | `47.83%` | `0.00%` | `651.44` |
| `arm5_pte_16k_apple_silicon` | `12.02` | `1,535` | `0.81732` | `95.39%` | `29.0850` (`+1.65%`) | `96.88%` | `34.38%` | `39.10%` | `0.00%` | `275.18` |
| `arm6_pte_2mb_cuda_vmm` | `0.22` | `24` | `1.15532` | `59.84%` | `33.5651` (`+17.30%`) | `100.00%` | `0.00%` | `38.10%` | `9.38%` | `172.74` |

## 2. Flavor B: SQL-in-JSON (`n=32` unseen holdout tables)

| Arm | Adapter KiB | Entries | Test NLL | JSON Valid % | Schema OK % | Exact Match % | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sql_base` | `0.00` | `0` | `0.31110` | `0.0%` | `0.0%` | `0.0%` | -- |
| `sql_random_4k` (placebo) | `32.00` | `4,092` | `0.31074` | `0.0%` | `0.0%` | `0.0%` | -- |
| `sql_pte_4k` | `10.383` | `1,325` | `0.00001` | `100.0%` | `100.0%` | `100.0%` | `228.65` |

## 3. 3-Point Hardware Page-Size & Live C `mmap` Proofs

- **CUDA VMM probe (`NVIDIA A100-SXM4-40GB`, driver `13000`):** `granularity_minimum_bytes = 2,097,152` (`2.0 MiB`), `512.0x` coarser than Linux `4 KiB`, `128.0x` coarser than Apple Silicon `16 KiB`, `256` BF16 rows per granule (`48` granules per `gate_proj`).
- **Live Linux `4-KiB` C `mmap` proof** (single layer `layer_slot=0`, real `Qwen3-8B` `layer12:gate_proj`, `100,663,296` B `0444`, Flavor A Medicare `32.00 KiB` <-> Flavor B SQL `10.383 KiB`):
  - `remaps_a`: `1,244` (`622/4,092` = `15.2%` of full-adapter swaps; `1,166` changed rows), `remaps_b`: `442` (`221/1,325` = `16.7%` of full-adapter swaps; `429` changed rows)
  - `attach_a_ms`: `5.054`, `attach_b_ms`: `1.861`, **`hot_switch_ms`: `3.081`** (1 of 8 layers)
  - `bitwise_mismatches_a`: `0`, `bitwise_mismatches_b`: `0`, `sha256_unchanged`: `true`
  - `gemv_base_ms`: `2.936` vs `gemv_mmu_a_ms`: `2.920` (copy fallback: `2.932`, measured over `512/12,288` rows)
  - `smaps_rollup_kb`: `rss=493264`, `pss=295321`, `shared_clean=1472`, `private_dirty=196880` (`pss - private_dirty = 98,441 KiB` confirms ~1x `96 MiB` physical sharing across the 3 `mmap` views; the two `96 MiB` `copy_a`/`copy_b` buffers explain `private_dirty`)
- **Live Apple Silicon macOS `16-KiB` C `mmap` proof** (single layer `layer_slot=0`, `os: "darwin"`, `os_page_bytes: 16384`, `100,663,296` B `0444` synthetic backing, real `adapters/flavor_a_medicare_16k.pte` <-> synthetic `16-KiB` Flavor B):
  - `remaps_a`: `384` (`192/1,535` = `12.5%` of full-adapter swaps; `768` changed rows)
  - `attach_a_ms`: `0.400`, `attach_b_ms`: `0.390`, **`hot_switch_ms`: `0.412`** (1 of 8 layers)
  - `bitwise_mismatches_a`: `0`, `bitwise_mismatches_b`: `0`, `sha256_unchanged`: `true`
  - `gemv_base_ms`: `0.923` vs `gemv_mmu_a_ms`: `0.924` (copy fallback: `0.937`, measured over `512/12,288` rows)

## 60-Second Playable Proof

```bash
# 1. Compile and run the portable C mmap proof (macOS 16 KiB or Linux 4 KiB)
cc -O3 -Wall csrc/pte_mmu_proof.c -o /tmp/pte_mmu_proof -lm
/tmp/pte_mmu_proof --synthetic 256 4096

# 2. Run unit tests (exact bitwise parity for 4 KiB, 16 KiB, and 2 MiB layouts)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 3. CPU dry-run geometry & dataset verification
PYTHONPATH=. python3 colab/run_pte_flavors.py --dry-run-cpu
```

## Honest Limits

- **LoRA r8 still leads strict `pass@1`:** `43.75%` vs `34.38%` (`16 KiB` PTE) and `31.25%` (`64 KiB` `gate+up` PTE). PTE leads Clause F1 (`47.83%` / `45.81%` vs `42.66%`) and ties `0.00%` negation flips.
- **Single seed (`42`):** full multi-seed confidence intervals are not run yet.
- **Discrete GPU wall:** CUDA VMM `2 MiB` granularity (`256` rows/granule) collapses `Qwen3-8B` Medicare quality (`0.00%` pass@1, `+17.30%` general PPL). Live `mmap` pointer hot-switching today targets CPU and unified-memory hosts (`4 KiB` Linux, `16 KiB` Apple Silicon).
- **Synthetic backing in macOS proof:** `results/macos_16k_mmu_proof.json` pairs the real extracted `adapters/flavor_a_medicare_16k.pte` with a synthetic `96 MiB` `0444` BF16 backing matrix (exact `12288 x 4096` shape) and a synthetic `16 KiB` Flavor B adapter. The Linux proof (`results/pte_flavors_a100_receipts.json`) used the real `Qwen3-8B` `layer12:gate_proj` bytes and both real trained `.pte` adapters.
- **Unmodified `cms_verifier/`:** Locked SHA-256 prefixes match the original FoldBank release (`score_submission.py: fa5801e3bc473116`, `rewards.py: d93c3be77b516976`, `gold_eval_36.jsonl: 9088fcf0ce46586a`, `train_teacher_120.jsonl: 9353755d11d11372`, `blind_holdout_30_inputs.jsonl: 28ac08a8ec71fe7e`).

## Repository Layout

- `pte_flavors/` — `PTELinear`, `LoRALinear`, `PTEADPT1` binary export/load, CMS & SQL datasets
- `csrc/pte_mmu_proof.c` — portable Linux/macOS `mmap` + SHA-256 + GEMV proof
- `csrc/cuda_vmm_probe.cu` — `cuMemGetAllocationGranularity` hardware probe
- `colab/run_pte_flavors.py` — full A100 runner
- `adapters/*.pte` — all 5 real trained adapters (`0.22 KiB` to `63.97 KiB`)
- `results/` — `pte_flavors_a100_receipts.json` and `macos_16k_mmu_proof.json`
- `cms_verifier/` — untouched 32-rule CMS Medicare verifier

## License

MIT — see [LICENSE](LICENSE).
