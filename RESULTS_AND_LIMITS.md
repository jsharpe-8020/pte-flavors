# Results and Limits — pte-flavors

Public companion to `README.md`, `results/claims.json`, and `logs/pte_flavors_run_log.txt`. Every caveat that affects interpretation of a headline number is summarized here and repeated inline in `README.md`.

## Provenance

- **A100 receipt:** `results/pte_flavors_a100_receipts.json` (matches `logs/pte_flavors_run_log.txt` verbatim except `adapters_b64`, extracted to `adapters/*.pte`).
- **macOS 16 KiB receipt:** `results/macos_16k_mmu_proof.json`.
- **Claims ledger:** `results/claims.json` (generated and verified by `python3 scripts/build_claims.py --check`).
- **Untouched CMS verifier:** `cms_verifier/` SHA-256 prefixes match the original release (`score_submission.py: fa5801e3bc473116`, `rewards.py: d93c3be77b516976`, `gold_eval_36.jsonl: 9088fcf0ce46586a`, `train_teacher_120.jsonl: 9353755d11d11372`, `blind_holdout_30_inputs.jsonl: 28ac08a8ec71fe7e`).

## Key Findings & Inline Limitations

1. **Clause F1 vs LoRA r8 (single seed, overlapping CIs):**
   - `arm2_lora_r8`: `42.66%` composite Clause F1 (row 95% CI `[37.46%, 52.66%]`), `43.75%` `pass@1`, `0.77344` NLL, `96.88%` JSON.
   - `arm3_pte_4k_gate`: `45.81%` composite Clause F1 (row 95% CI `[43.55%, 53.97%]`), `28.12%` `pass@1`, `0.81753` NLL, `100.00%` JSON.
   - `arm4_pte_4k_gate_up`: `47.83%` composite Clause F1 (row 95% CI `[43.63%, 55.69%]`), `31.25%` `pass@1`, `0.88491` NLL, `100.00%` JSON.
   - `arm5_pte_16k_apple_silicon`: `39.10%` composite Clause F1 (row 95% CI `[35.01%, 48.48%]`), `34.38%` `pass@1`, `0.81732` NLL, `96.88%` JSON.
   - Single seed (`42`), `n=32`, and overlapping row-level 95% CIs mean the Clause F1 edge is a **point estimate**, not yet a statistically separated win. LoRA r8 still leads strict `pass@1` and NLL. Note the headline `clause_only_composite_f1` is `0.5 * criteria + 0.5 * exclusions`, while `clause_only_row_ci95` is the bootstrap CI over row-level F1.
   - Base (`arm0_base`) is already `100.00%` strict JSON, so `100.00%` JSON on 4 KiB PTE arms is **not** a gain over base (and 16 KiB PTE is `96.88%`).

2. **Adapter size vs training state:**
   - "`64× smaller`" (`32.00 KiB` vs `2,048 KiB`) and "`170× smaller`" (`12.02 KiB` vs `2,048 KiB`) describe **deployed BF16 adapter bytes** only.
   - During training, `PTELinear` holds `3.05M` FP32 routing logits (`~11.65 MiB`), which is larger than LoRA r8's `~4 MiB` FP32 training state in this run.
   - LoRA used `180` steps at `lr=2e-4` with no KL penalty on `gate_proj` only; PTE used `lr=0.08` with KL. Multi-seed and jointly tuned LoRA sweeps are planned next.

3. **SQL-in-JSON (`0.0% -> 100.0%`) is a format/template-lock diagnostic:**
   - `pte_flavors/tasks.py` parses only line 1 (`json.loads(first_line)`) and requires exact object equality across `3` fixed templates × `4` unseen table schemas (`n=32`), with prompts restating every field.
   - Raw `sql_base` outputs were not saved in the v1 run (fixed in `colab/run_pte_flavors.py` for future runs via `preds_sql_*.jsonl`). This proves strict single-line format + template lock via page swaps, **not** open-ended Text-to-SQL reasoning.

4. **CMS benchmark composition:**
   - Across all `36` gold rows, `added_icd10` and `removed_icd10` are empty; `34/36` (`30/32` in `cleaned_32`) are `admin_only`.
   - `linked_article_f1` is `1.0` for base because article IDs appear in the prompt. Real discriminating signal is `~31` criteria and `~20` exclusions clause F1.

5. **PyTorch surrogate vs live OS `mmap` scope:**
   - All A100 quality numbers were evaluated with the PyTorch `PTELinear` surrogate (exact algebra, not live OS page remapping).
   - Live C `mmap` proofs cover **1 of 8 layers** (`layer_slot=0`, `96 MiB`) and `512 / 12,288` GEMV rows:
     - Linux `4 KiB` (`3.081 ms` hot-switch): real `Qwen3-8B` `layer12:gate_proj` bytes + both real `.pte` adapters (`Medicare` ↔ `SQL`).
     - macOS `16 KiB` (`0.412 ms` hot-switch): real `adapters/flavor_a_medicare_16k.pte` + **synthetic** `96 MiB` `0444` backing matrix + **synthetic** `16 KiB` Flavor B adapter.
     - Full 8-layer model-side `mmap` inference is not yet wired.
   - NVIDIA A100 CUDA VMM reports `2 MiB` minimum granularity (`256` rows/granule, `512×` coarser than Linux `4 KiB`), collapsing `Qwen3-8B` Medicare quality (`0.00%` `pass@1`, `9.38%` negation flips, `+17.30%` general PPL drift).

6. **Hardening completed (2026-12-21):**
   - `pte_flavors/pte_layer.py`: rejects non-BF16 inputs, non-positive / non-power-of-two `page_bytes`, negative `budget`, malformed headers (`version`, `mode`, `flags`, `tensor_kind`, `dims`), `page_a == page_b`, parity mismatch on `two_pages_per_row`, duplicate group edits, and non-multiple raw byte lengths.
   - `csrc/pte_mmu_proof.c`: compiles cleanly with `-Wall -Wextra -Wconversion -Werror`; adds `read_full`, header/entry/allocation/`fstat`/`MAP_FAILED` checks; composes overlapping swaps via a `v2p` virtual-to-physical map so `mmap` matches `memcpy` bit-for-bit even on non-disjoint swaps.
   - `colab/run_pte_flavors.py`: aligns prompt truncation (`[:max_prompt_tokens]`) with `_generate_batch`, saves per-record SQL predictions (`preds_sql_*.jsonl`), and adds `--seeds`, `--lora-lr`, `--lora-kl-weight`, and `--lora-kinds` flags for multi-seed/matched-LoRA follow-up runs.
