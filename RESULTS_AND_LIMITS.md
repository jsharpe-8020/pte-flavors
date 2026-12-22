# Results and Limits — pte-flavors

Public companion to `README.md`, `results/claims.json`, `logs/pte_flavors_v2_run_log.txt`, and `logs/pte_flavors_run_log.txt`. Every caveat that affects interpretation of a headline number is summarized here and repeated inline in `README.md`.

## Provenance

- **v2 multi-seed + matched-LoRA A100 receipt:** `results/pte_flavors_v2_multiseed_receipts.json` (tracked log: `logs/pte_flavors_v2_run_log.txt`, all 39 per-record `preds_*.jsonl` and `verifier_*.json` files in `results/`).
- **v1 single-seed A100 receipt (Linux 4-KiB `mmap` + CUDA VMM 2 MiB cliff):** `results/pte_flavors_a100_receipts.json` (tracked log: `logs/pte_flavors_run_log.txt`).
- **macOS 16 KiB proofs:** `results/macos_16k_mmu_proof.json` (1 of 8 layers) and `results/macos_16k_8layer_mmu_proof.json` (all 8 layers, `768 MiB` synthetic backing, all `1,535` real swaps).
- **Claims ledger:** `results/claims.json` (generated and verified by `python3 scripts/build_claims.py --check`).
- **Untouched CMS verifier:** `cms_verifier/` SHA-256 prefixes match the original release (`score_submission.py: fa5801e3bc473116`, `rewards.py: d93c3be77b516976`, `gold_eval_36.jsonl: 9088fcf0ce46586a`, `train_teacher_120.jsonl: 9353755d11d11372`, `blind_holdout_30_inputs.jsonl: 28ac08a8ec71fe7e`).

## Key Findings & Inline Limitations

1. **Multi-seed Clause F1 vs Matched LoRA (`v2`, 3 seeds `42/43/44`, `n=32`):**
   - `arm4_pte_4k_gate_up` (`63.97 KiB`): **`47.94% ± 1.10%`** (`47.15% / 47.48% / 49.20%`) — all 3 seeds strictly beat all 8 LoRA runs (`41.03%–45.25%`).
   - Row-level paired bootstrap 95% CIs vs `arm2b_lora_r8_matched` (`4,096 KiB`, `gate_proj+up_proj`, `lr=2e-4`, `kl=0.15`): `s42: +0.0670 [+0.0101, +0.1360]`, `s43: +0.0575 [+0.0080, +0.1188]`, `s44: +0.0031 [-0.0721, +0.0757]` (excludes zero on 2/3 seeds).
   - `arm3_pte_4k_gate` (`32.00 KiB`): `45.31% ± 2.46%` (edges `arm2b` `44.79% ± 0.45%`).
   - `arm5_pte_16k_apple_silicon` (`12.02 KiB`): `40.97% ± 3.00%` (trails 4 KiB PTE and both LoRA baselines).
   - **Where LoRA still leads:** v1 `arm2_lora_r8_gate` (`2,048 KiB`, `lr=2e-4`, no KL) leads strict `pass@1` (`36.46% ± 4.77%` vs `arm4`'s `32.29% ± 9.02%`) and NLL (`0.7761` vs `0.8658`). Matched `arm2b_lora_r8_matched` leads general PPL (`27.042` vs `27.855`).
   - Base (`arm0_base`) is already `100.00%` strict JSON, so `100.00%` JSON on `arm4` preserves base formatting rather than adding it.

2. **Deployed adapter bytes vs FP32 training state:**
   - "`64×` / `128×` / `341×` smaller" describe **deployed BF16 adapter bytes** only (`63.97 KiB` / `32.00 KiB` / `12.02 KiB` vs `4,096 KiB` matched LoRA).
   - During training, `PTELinear` stores `3.05M` FP32 routing logits (`~11.65 MiB`) for `gate_proj` and `6.11M` (`~23.30 MiB`) for `gate_proj+up_proj`, larger than LoRA r8's FP32 training state (`~4–8 MiB`), and runs `2–2.6×` slower per training seed (`437–646s` vs `214–248s`).

3. **SQL-in-JSON parser fix & disclosure (`v2`):**
   - The legacy v1 scorer called `json.loads(text.splitlines()[0])`, which misreported valid pretty-printed multiline JSON from `sql_base` and `sql_random_4k` as `0%` valid JSON.
   - Rescoring the saved `results/preds_sql_*_v2.jsonl` files with full-string `json.loads` (`pte_flavors/tasks.py`) yields:
     - `sql_base`: `100.0%` valid JSON, `100.0%` schema-ok, **`0.0%` exact match** (uses `average_total_due` alias and omits trailing `;`).
     - `sql_random_4k` (`32.00 KiB`): `100.0%` valid JSON, `100.0%` schema-ok, **`37.5%` exact match**.
     - `sql_pte_4k` (`10.734 KiB`, `NLL = 0.00004`): `100.0%` valid JSON, `100.0%` schema-ok, **`100.0%` exact match**.
   - This proves strict template/alias/semicolon lock via page swaps, **not** open-ended Text-to-SQL reasoning.

4. **CMS benchmark composition:**
   - Across all `36` gold rows, `added_icd10` and `removed_icd10` are empty; `34/36` (`30/32` in `cleaned_32`) are `admin_only`.
   - `linked_article_f1` is `1.0` for base because article IDs appear in the prompt. Real discriminating signal is `~31` criteria and `~20` exclusions clause F1.

5. **PyTorch surrogate vs live OS `mmap` scope:**
   - All A100 quality numbers were evaluated with the PyTorch `PTELinear` surrogate (exact algebra, not live OS page remapping inside transformers).
   - Live macOS `16 KiB` C `mmap` proof (`results/macos_16k_8layer_mmu_proof.json`) applies **all `1,535` real swaps across all 8 layers** (`768 MiB` contiguous `0444` synthetic backing, `3,070` remaps, `6,140` changed rows, `0` mismatches, `3.056 ms` attach, `0.427 ms` restore, `3.479 ms` median full round-trip hot-switch, `sha256_unchanged: true`).
   - Live Linux `4 KiB` C `mmap` proof (v1, 1 of 8 layers) used real `Qwen3-8B` `layer12:gate_proj` bytes + both real `.pte` adapters (`3.081 ms` hot-switch, `0` mismatches).
   - NVIDIA A100 CUDA VMM reports `2 MiB` minimum granularity (`256` rows/granule, `512×` coarser than Linux `4 KiB`), collapsing quality (`0.00%` `pass@1`, `9.38%` negation flips, `+17.30%` general PPL drift).
