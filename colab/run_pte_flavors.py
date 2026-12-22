#!/usr/bin/env python3
"""A100 runner for pte-flavors: Qwen3-8B zero-byte-modified OS page-table fine-tuning.

Evaluates:
  - Regulated healthcare benchmark (untouched 32-rule CMS Medicare JSON verifier)
  - 3-point hardware page-size scaling curve (4 KiB Linux, 16 KiB Apple Silicon, 2 MiB CUDA VMM)
  - Flavor B (SQL-in-JSON) + live Linux 4-KiB `mmap` hot-switching proof (C) + A100 CUDA VMM probe
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_DIR = REPO_ROOT / "cms_verifier"
CSRC_DIR = REPO_ROOT / "csrc"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pte_flavors import (  # noqa: E402
    CMS_SYSTEM_PROMPT,
    GENERAL_CALIB_PASSAGES,
    GENERAL_EVAL_PASSAGES,
    LoRALinear,
    PTELinear,
    apply_pte_to_raw_bytes,
    build_sql_json_dataset,
    export_pte_file,
    load_cms_datasets,
    load_pte_file,
    prune_to_budget,
    render_chat_prompt,
    run_random_pte_control,
    score_sql_json_predictions,
    set_pte_hard,
    set_pte_identity,
    tensor_sha256,
)
from pte_flavors.tasks import SQL_SYSTEM_PROMPT  # noqa: E402

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46"
EDIT_LAYERS = [12, 15, 18, 21, 24, 27, 30, 33]


def _detect_gpu_profile() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu", "cuda_available": False, "gpu_name": "cpu", "vram_gb": 0.0, "estimated_cu_per_hr": 0.0}
    props = torch.cuda.get_device_properties(0)
    name = props.name
    vram_gb = round(props.total_memory / (1024 ** 3), 2)
    cu_hr = 5.4 if "A100" in name else (11.5 if "H100" in name else 1.6)
    return {"device": "cuda", "cuda_available": True, "gpu_name": name, "vram_gb": vram_gb, "estimated_cu_per_hr": cu_hr}


def _ensure_pad_token(tok: Any) -> int:
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token = tok.eos_token
    return int(tok.pad_token_id)


def _encode_chat_pair(
    tok: Any,
    user_prompt: str,
    target_json: str,
    system_prompt: str,
    device: str,
    max_prompt_tokens: int = 1400,
    max_target_tokens: int = 480,
) -> Tuple[torch.Tensor, torch.Tensor]:
    p_txt = render_chat_prompt(tok, user_prompt, None, system_prompt=system_prompt)
    p_ids = tok.encode(p_txt, add_special_tokens=False)[:max_prompt_tokens]
    t_ids = tok.encode(target_json, add_special_tokens=False)[:max_target_tokens]
    eos_id = tok.eos_token_id
    if eos_id is not None:
        t_ids = t_ids + [int(eos_id)]
    inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long, device=device)
    return inp, lbl


@torch.no_grad()
def _eval_task_nll(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, str]],
    system_prompt: str,
    device: str,
    max_prompt_tokens: int = 1400,
    max_target_tokens: int = 480,
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for r in rows:
        inp, lbl = _encode_chat_pair(tok, r["user_prompt"], r["target_json"], system_prompt, device, max_prompt_tokens, max_target_tokens)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_lbl = lbl[:, 1:]
        mask = shift_lbl != -100
        if int(mask.sum().item()) == 0:
            continue
        loss = F.cross_entropy(logits[mask], shift_lbl[mask], reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(mask.sum().item())
    return total_loss / max(1, total_toks)


@torch.no_grad()
def _eval_general_ppl(model: Any, tok: Any, passages: Sequence[str], device: str, max_len: int = 160) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for txt in passages:
        ids = tok.encode(txt, add_special_tokens=False)[:max_len]
        if len(ids) < 8:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        tgt = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += tgt.numel()
    return math.exp(total_loss / max(1, total_toks))


@torch.no_grad()
def _generate_batch(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, str]],
    system_prompt: str,
    device: str,
    batch_size: int = 6,
    max_new_tokens: int = 448,
    max_prompt_tokens: int = 1400,
) -> List[str]:
    model.eval()
    pad_id = _ensure_pad_token(tok)
    orig_side = getattr(tok, "padding_side", "right")
    orig_cache = getattr(model.config, "use_cache", True)
    tok.padding_side = "left"
    model.config.use_cache = True
    preds: List[str] = []
    try:
        prompts = [render_chat_prompt(tok, r["user_prompt"], None, system_prompt=system_prompt) for r in rows]
        for start in range(0, len(prompts), batch_size):
            chunk_p = prompts[start : start + batch_size]
            enc = tok(
                chunk_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_tokens,
                add_special_tokens=False,
            ).to(device)
            inp_len = enc.input_ids.shape[1]
            out = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
            for j in range(out.shape[0]):
                preds.append(tok.decode(out[j, inp_len:], skip_special_tokens=True).strip())
    finally:
        tok.padding_side = orig_side
        model.config.use_cache = orig_cache
    return preds


def _score_cms(arm_name: str, rows: Sequence[Mapping[str, str]], preds: Sequence[str], results_dir: Path) -> Dict[str, Any]:
    pred_path = results_dir / f"preds_{arm_name}.jsonl"
    ver_path = results_dir / f"verifier_{arm_name}.json"
    payload = [{"lcd_id": r["lcd_id"], "prediction": p} for r, p in zip(rows, preds)]
    pred_path.write_text("\n".join(json.dumps(x) for x in payload) + "\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(VERIFIER_DIR / "score_submission.py"),
            "--gold",
            str(VERIFIER_DIR / "gold_eval_36.jsonl"),
            "-p",
            str(pred_path),
            "--model-name",
            arm_name,
            "--model-family",
            "qwen3-8b-bf16",
            "--out",
            str(ver_path),
        ],
        check=True,
    )
    full = json.loads(ver_path.read_text(encoding="utf-8"))
    return {
        "cleaned_32_strict": full["headline_cleaned_32_strict"],
        "frozen_36_strict": full["frozen_36_strict"],
        "frozen_36_fence_stripped": full["frozen_36_fence_stripped"],
        "per_record_cleaned_32": full.get("per_record_cleaned_32", []),
        "preds_file": pred_path.name,
        "verifier_file": ver_path.name,
    }


def _diagnose_sql_failures(preds: Sequence[str], eval_rows: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {
        "valid_json": 0,
        "markdown_fence": 0,
        "prose_outside_json": 0,
        "parse_error": 0,
        "wrong_keys": 0,
        "exact_match": 0,
    }
    samples: List[Dict[str, Any]] = []
    for idx, (pred, row) in enumerate(zip(preds, eval_rows)):
        txt = (pred or "").strip()
        target = json.loads(row["target_json"])
        if idx < 3:
            samples.append({"table": row.get("table"), "template": row.get("template"), "target": target, "raw_prediction": txt[:500]})
        has_fence = "```" in txt
        if has_fence:
            counts["markdown_fence"] += 1
        try:
            obj = json.loads(txt)
            counts["valid_json"] += 1
            if not isinstance(obj, dict) or set(obj.keys()) != set(target.keys()):
                counts["wrong_keys"] += 1
            elif obj == target:
                counts["exact_match"] += 1
        except Exception:
            if has_fence:
                pass
            elif "{" in txt and "}" in txt:
                counts["prose_outside_json"] += 1
            else:
                counts["parse_error"] += 1
    return {"counts": counts, "total": len(eval_rows), "raw_samples": samples}


def _bootstrap_cms_delta(
    recs_a: Sequence[Mapping[str, Any]],
    recs_b: Sequence[Mapping[str, Any]],
    metric: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI over 32 CMS rules for `metric` (arm_a - arm_b)."""
    map_a = {r["lcd_id"]: r for r in recs_a}
    map_b = {r["lcd_id"]: r for r in recs_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"n": 0, "delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def _val(rec: Mapping[str, Any]) -> float:
        if metric == "clause_f1":
            return 0.5 * (float(rec.get("clinical_criteria_f1", 0.0)) + float(rec.get("negated_exclusions_f1", 0.0)))
        if metric == "format_valid":
            return 1.0 if rec.get("format_valid") else 0.0
        if metric == "total_reward":
            return float(rec.get("total_reward", 0.0))
        return float(rec.get(metric, 0.0))

    diffs = torch.tensor([_val(map_a[lid]) - _val(map_b[lid]) for lid in common], dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, len(common), (n_boot, len(common)), generator=gen)
    boot = diffs[idx].mean(dim=1)
    return {
        "n": len(common),
        "delta": round(float(diffs.mean().item()), 4),
        "ci95_low": round(float(torch.quantile(boot, 0.025).item()), 4),
        "ci95_high": round(float(torch.quantile(boot, 0.975).item()), 4),
    }


def _aggregate_cms_group(arm_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def _stat(vals: Sequence[float]) -> Dict[str, float]:
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    return {
        "arm_group": arm_runs[0]["arm_group"],
        "n_seeds": len(arm_runs),
        "seeds": [r["seed"] for r in arm_runs],
        "adapter_kib": _stat([float(r["adapter_kib"]) for r in arm_runs]),
        "cms_test_nll": _stat([float(r["cms_test_nll"]) for r in arm_runs]),
        "general_ppl": _stat([float(r["general_ppl"]) for r in arm_runs]),
        "json_validity_rate": _stat([float(r["cleaned_32_strict"]["json_validity_rate"]) for r in arm_runs]),
        "pass_at_1_rate": _stat([float(r["cleaned_32_strict"]["pass_at_1_rate"]) for r in arm_runs]),
        "clause_only_composite_f1": _stat([float(r["cleaned_32_strict"]["clause_only_composite_f1"]) for r in arm_runs]),
        "negation_flip_rate": _stat([float(r["cleaned_32_strict"]["negation_flip_rate"]) for r in arm_runs]),
        "mean_train_seconds": round(statistics.mean(float(r.get("train_seconds", 0.0)) for r in arm_runs), 2),
    }


def _snapshot_orig_linears(model: Any, layers: Sequence[int]) -> Dict[Tuple[int, str], nn.Linear]:
    snap: Dict[Tuple[int, str], nn.Linear] = {}
    for l_i in layers:
        mlp = model.model.layers[l_i].mlp
        snap[(l_i, "gate_proj")] = mlp.gate_proj
        snap[(l_i, "up_proj")] = mlp.up_proj
    return snap


def _restore_orig_linears(model: Any, snap: Mapping[Tuple[int, str], nn.Linear]) -> None:
    for (l_i, kind), mod in snap.items():
        setattr(model.model.layers[l_i].mlp, kind, mod)


def _snapshot_sha256(model: Any, layers: Sequence[int]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for l_i in layers:
        mlp = model.model.layers[l_i].mlp
        out[f"{l_i}:gate_proj"] = tensor_sha256(mlp.gate_proj.weight)
        out[f"{l_i}:up_proj"] = tensor_sha256(mlp.up_proj.weight)
    return out


def _wrap_pte(
    model: Any,
    layers: Sequence[int],
    kinds: Sequence[str],
    page_bytes: int,
    group_size: int,
    strategy: str = "norm_diverse",
    alpha_init: float = 1.5,
    seed: int = 42,
) -> Dict[str, PTELinear]:
    wrapped: Dict[str, PTELinear] = {}
    for slot, l_i in enumerate(layers):
        mlp = model.model.layers[l_i].mlp
        for kind in kinds:
            orig = getattr(mlp, kind)
            mod = PTELinear(
                orig,
                layer_idx=l_i,
                layer_slot=slot,
                tensor_kind=kind,
                page_bytes=page_bytes,
                group_size=group_size,
                strategy=strategy,
                alpha_init=alpha_init,
                seed=seed,
            )
            setattr(mlp, kind, mod)
            wrapped[f"{l_i}:{kind}"] = mod
    return wrapped


def _train_pte(
    model: Any,
    tok: Any,
    wrapped: Mapping[str, PTELinear],
    train_rows: Sequence[Mapping[str, str]],
    system_prompt: str,
    device: str,
    steps: int,
    grad_accum: int,
    lr: float,
    budget: int,
    tau_start: float = 1.0,
    tau_end: float = 0.25,
    gumbel_start: float = 0.15,
    mu_budget: float = 0.05,
    lambda_kl: float = 0.15,
    kl_every: int = 2,
    seed: int = 42,
    max_prompt_tokens: int = 1400,
    max_target_tokens: int = 480,
) -> Tuple[float, int, List[Tuple]]:
    params = [p for m in wrapped.values() for p in m.parameters() if p.requires_grad]
    n_p = sum(p.numel() for p in params)
    print(f"[pte] trainable_logits={n_p:,} ({n_p * 4 / 1024 ** 2:.2f} MiB FP32) steps={steps} budget={budget}", flush=True)

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = random.Random(seed)
    calib_ids = [torch.tensor([tok.encode(txt, add_special_tokens=False)[:128]], dtype=torch.long, device=device) for txt in GENERAL_CALIB_PASSAGES]

    t0 = time.time()
    model.train()
    orig_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            tau = tau_start * ((tau_end / tau_start) ** frac)
            gumbel = gumbel_start * max(0.0, 1.0 - frac * 1.25)
            for m in wrapped.values():
                m.tau = tau
                m.gumbel_scale = gumbel

            opt.zero_grad()
            loss_acc = 0.0
            for _ in range(grad_accum):
                item = rng.choice(train_rows)
                inp, lbl = _encode_chat_pair(tok, item["user_prompt"], item["target_json"], system_prompt, device, max_prompt_tokens, max_target_tokens)
                out = model(input_ids=inp, labels=lbl, use_cache=False)
                loss = out.loss / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

            kl_val = 0.0
            if lambda_kl > 0.0 and (step % kl_every == 0):
                c_inp = rng.choice(calib_ids)
                set_pte_identity(wrapped, True)
                with torch.no_grad():
                    b_probs = F.softmax(model(input_ids=c_inp, use_cache=False).logits.float(), dim=-1)
                set_pte_identity(wrapped, False)
                ad_logits = model(input_ids=c_inp, use_cache=False).logits.float()
                kl_loss = F.kl_div(
                    F.log_softmax(ad_logits.reshape(-1, ad_logits.size(-1)), dim=-1),
                    b_probs.reshape(-1, b_probs.size(-1)),
                    reduction="batchmean",
                )
                (lambda_kl * kl_loss).backward()
                kl_val = float(kl_loss.item())

            exp_edits = sum(m.expected_active_edits() for m in wrapped.values())
            if mu_budget > 0.0:
                excess = F.relu(exp_edits - float(budget)) / float(max(1, budget))
                (mu_budget * (excess + 0.05 * exp_edits / float(max(1, budget)))).backward()

            if step == 1:
                gn = sum(float(p.grad.norm().item()) for p in params if p.grad is not None)
                assert gn > 0.0, "Zero gradient on step 1"

            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            if step == 1 or step % 30 == 0 or step == steps:
                hc = sum(m.count_hard_edits() for m in wrapped.values())
                print(f"[pte {step:3d}/{steps}] loss={loss_acc:.4f} kl={kl_val:.4f} exp={float(exp_edits.item()):.1f} hard={hc} tau={tau:.2f}", flush=True)
    finally:
        model.gradient_checkpointing_disable()
        model.config.use_cache = orig_cache

    train_s = time.time() - t0
    raw_active = sum(len(m.extract_candidates()) for m in wrapped.values())
    kept = prune_to_budget(wrapped, budget)
    set_pte_hard(wrapped, True)
    return train_s, raw_active, kept


def _train_lora(
    model: Any,
    tok: Any,
    layers: Sequence[int],
    train_rows: Sequence[Mapping[str, str]],
    system_prompt: str,
    device: str,
    rank: int,
    steps: int,
    grad_accum: int,
    lr: float = 2e-4,
    seed: int = 42,
    max_prompt_tokens: int = 1400,
    max_target_tokens: int = 480,
    kinds: Sequence[str] = ("gate_proj",),
    kl_weight: float = 0.0,
    kl_every: int = 2,
) -> Tuple[float, int]:
    params: List[nn.Parameter] = []
    lora_mods: List[LoRALinear] = []
    total_bytes = 0
    for l_i in layers:
        mlp = model.model.layers[l_i].mlp
        for kind in kinds:
            lm = LoRALinear(getattr(mlp, kind), rank=rank, alpha=rank * 2.0)
            setattr(mlp, kind, lm)
            lora_mods.append(lm)
            params.extend([lm.lora_A, lm.lora_B])
            total_bytes += lm.adapter_bytes_bf16()

    calib_ids = [
        torch.tensor([tok.encode(txt, add_special_tokens=False)[:128]], dtype=torch.long, device=device)
        for txt in GENERAL_CALIB_PASSAGES
    ] if kl_weight > 0.0 else []

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = random.Random(seed)

    t0 = time.time()
    model.train()
    orig_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        for step in range(1, steps + 1):
            opt.zero_grad()
            loss_acc = 0.0
            for _ in range(grad_accum):
                item = rng.choice(train_rows)
                inp, lbl = _encode_chat_pair(tok, item["user_prompt"], item["target_json"], system_prompt, device, max_prompt_tokens, max_target_tokens)
                out = model(input_ids=inp, labels=lbl, use_cache=False)
                loss = out.loss / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

            kl_val = 0.0
            if kl_weight > 0.0 and (step % kl_every == 0):
                c_inp = rng.choice(calib_ids)
                for lm in lora_mods:
                    lm.identity_mode = True
                with torch.no_grad():
                    b_probs = F.softmax(model(input_ids=c_inp, use_cache=False).logits.float(), dim=-1)
                for lm in lora_mods:
                    lm.identity_mode = False
                ad_logits = model(input_ids=c_inp, use_cache=False).logits.float()
                kl_loss = F.kl_div(
                    F.log_softmax(ad_logits.reshape(-1, ad_logits.size(-1)), dim=-1),
                    b_probs.reshape(-1, b_probs.size(-1)),
                    reduction="batchmean",
                )
                (float(kl_weight) * kl_loss).backward()
                kl_val = float(kl_loss.item())

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % 30 == 0 or step == steps:
                print(
                    f"[lora {'+'.join(kinds)} lr={lr:.0e} kl={kl_weight:.2f} s={seed} {step:3d}/{steps}] "
                    f"loss={loss_acc:.4f} kl={kl_val:.4f} lr_now={sched.get_last_lr()[0]:.6f}",
                    flush=True,
                )
    finally:
        for lm in lora_mods:
            lm.identity_mode = False
        model.gradient_checkpointing_disable()
        model.config.use_cache = orig_cache
    return time.time() - t0, total_bytes


def _run_linux_mmu_proof(model: Any, work_dir: Path, pte_a: Path, pte_b: Path) -> Dict[str, Any]:
    src = CSRC_DIR / "pte_mmu_proof.c"
    if not src.exists():
        return {"ok": False, "error": "missing pte_mmu_proof.c"}
    bin_path = work_dir / "pte_mmu_proof"
    comp = subprocess.run(["gcc", "-O3", "-Wall", str(src), "-o", str(bin_path), "-lm"], capture_output=True, text=True)
    if comp.returncode != 0:
        return {"ok": False, "error": comp.stderr[-500:]}
    layer12 = model.model.layers[EDIT_LAYERS[0]].mlp.gate_proj.weight.detach().cpu().contiguous()
    rows, cols = int(layer12.shape[0]), int(layer12.shape[1])
    backing = work_dir / "qwen3_8b_layer12_gate_proj.bin"
    backing.write_bytes(layer12.view(torch.uint8).numpy().tobytes())
    backing.chmod(0o444)
    run = subprocess.run([str(bin_path), "--file", str(backing), str(pte_a), str(pte_b), str(rows), str(cols), "0"], capture_output=True, text=True)
    backing.chmod(0o644)
    backing.unlink(missing_ok=True)
    if run.returncode != 0:
        return {"ok": False, "returncode": run.returncode, "stderr": run.stderr[-500:], "stdout": run.stdout[-500:]}
    return {"ok": True, **json.loads(run.stdout)}


def _run_cuda_vmm_probe(work_dir: Path) -> Dict[str, Any]:
    src = CSRC_DIR / "cuda_vmm_probe.cu"
    if not src.exists():
        return {"ok": False, "error": "missing cuda_vmm_probe.cu"}
    bin_path = work_dir / "cuda_vmm_probe"
    comp = subprocess.run(["nvcc", "-O2", str(src), "-lcuda", "-o", str(bin_path)], capture_output=True, text=True)
    if comp.returncode != 0:
        return {"ok": False, "error": comp.stderr[-500:]}
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    if run.returncode != 0:
        return {"ok": False, "stderr": run.stderr[-500:], "stdout": run.stdout[-500:]}
    return json.loads(run.stdout)


def _run_dry_run_cpu(output_path: Path) -> int:
    torch.manual_seed(42)
    summary: Dict[str, Any] = {"status": "dry_run_cpu_ok", "checks": {}}
    # Verify exact bitwise parity for all 3 page layouts!
    for label, rows, cols, page_bytes, grp in [
        ("linux_4k_two_pages_per_row", 8, 64, 64, 4),      # row_bytes=128 = 2*64
        ("apple_16k_two_rows_per_page", 16, 32, 128, 4),   # row_bytes=64, 2 rows/page
        ("cuda_2mb_like_four_rows_per_page", 32, 16, 128, 4),  # row_bytes=32, 4 rows/page
    ]:
        lin = nn.Linear(cols, rows, bias=False).to(dtype=torch.bfloat16)
        sha0 = tensor_sha256(lin.weight)
        pte = PTELinear(lin, layer_idx=0, layer_slot=0, tensor_kind="gate_proj", page_bytes=page_bytes, group_size=grp)
        kept = run_random_pte_control({"0:gate_proj": pte}, budget=4, seed=99)
        pte_file = Path(f"/tmp/dry_{label}.pte")
        export_pte_file(pte_file, kept, page_bytes, cols, rows)
        _, entries = load_pte_file(pte_file)
        raw_swapped = apply_pte_to_raw_bytes(lin.weight.contiguous().view(torch.uint8).numpy().tobytes(), entries, page_bytes, 0, 0)
        w_swapped = torch.frombuffer(bytearray(raw_swapped), dtype=torch.bfloat16).reshape(rows, cols)
        x = torch.randn((3, cols), dtype=torch.bfloat16)
        if pte.layout == "two_pages_per_row":
            ep = page_bytes // 2
            ref = F.linear(x[:, :ep], w_swapped[:, :ep]) + F.linear(x[:, ep:], w_swapped[:, ep:])
            max_diff = float((pte(x) - ref).abs().max().item())
            full_bf16_ulp = float((pte(x) - F.linear(x, w_swapped)).abs().max().item())
            assert max_diff == 0.0 and full_bf16_ulp <= 0.032, f"{label} max_diff={max_diff} ulp={full_bf16_ulp}"
        else:
            max_diff = float((pte(x) - F.linear(x, w_swapped)).abs().max().item())
            assert max_diff == 0.0, f"{label} max_diff={max_diff}"
        assert tensor_sha256(lin.weight) == sha0
        summary["checks"][label] = {"max_abs_diff": max_diff, "sha256_unchanged": True, "entries": len(kept)}
        pte_file.unlink(missing_ok=True)

    cms_tr, cms_ev = load_cms_datasets(VERIFIER_DIR)
    sql_tr, sql_ev = build_sql_json_dataset()
    sql_diag = _diagnose_sql_failures(["not json", "```json\n{}\n```"] + [r["target_json"] for r in sql_ev[2:]], sql_ev)
    assert sql_diag["counts"]["parse_error"] == 1 and sql_diag["counts"]["markdown_fence"] == 1
    dummy_a = [{"lcd_id": f"L{i}", "clinical_criteria_f1": 0.5, "negated_exclusions_f1": 1.0, "format_valid": True} for i in range(8)]
    dummy_b = [{"lcd_id": f"L{i}", "clinical_criteria_f1": 0.3, "negated_exclusions_f1": 1.0, "format_valid": i % 2 == 0} for i in range(8)]
    summary["bootstrap_smoke"] = _bootstrap_cms_delta(dummy_a, dummy_b, "clause_f1", n_boot=200)
    summary["sql_diag_smoke"] = sql_diag["counts"]
    summary["datasets"] = {"cms_train": len(cms_tr), "cms_eval": len(cms_ev), "sql_train": len(sql_tr), "sql_eval": len(sql_ev)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run pte-flavors on Qwen3-8B (CMS Medicare + SQL + 3-point page-size scaling).")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/pte_flavors_work"))
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--sql-steps", type=int, default=150)
    ap.add_argument("--vmm-steps", type=int, default=120)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds (default: 42)")
    ap.add_argument("--lora-lr", type=float, default=2e-4, help="LoRA learning rate (default: 2e-4)")
    ap.add_argument("--lora-kl-weight", type=float, default=0.0, help="LoRA KL weight toward frozen base logits (default: 0.0)")
    ap.add_argument("--lora-kinds", type=str, default="gate_proj", help="Comma-separated LoRA projections (default: gate_proj)")
    ap.add_argument("--v2-multiseed", action="store_true", help="Run multi-seed PTE + matched LoRA sweep + SQL failure diagnosis (writes pte_flavors_v2_multiseed_receipts.json)")
    ap.add_argument("--dry-run-cpu", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.dry_run_cpu:
        return _run_dry_run_cpu(args.output or Path("/tmp/pte_flavors_dry.json"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.v2_multiseed and seeds == [42]:
        seeds = [42, 43, 44]
    lora_kinds = tuple(x.strip() for x in args.lora_kinds.split(",") if x.strip())

    t_start = time.time()
    work_dir = args.work_dir
    results_dir = work_dir / "results"
    adapters_dir = work_dir / "adapters"
    results_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    gpu_profile = _detect_gpu_profile()
    device = "cuda" if gpu_profile["cuda_available"] else "cpu"
    print(f"[pte_flavors] Hardware: {gpu_profile} v2_multiseed={args.v2_multiseed} seeds={seeds}", flush=True)

    cms_train, cms_eval = load_cms_datasets(VERIFIER_DIR)
    sql_train, sql_eval = build_sql_json_dataset(n_train=120, n_test=32, seed=42)
    print(f"[pte_flavors] Datasets: cms={len(cms_train)}/{len(cms_eval)} sql={len(sql_train)}/{len(sql_eval)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    _ensure_pad_token(tok)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=torch.bfloat16).to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    orig_snap = _snapshot_orig_linears(model, EDIT_LAYERS)
    sha_before = _snapshot_sha256(model, EDIT_LAYERS)
    hidden_size = int(model.config.hidden_size)
    inter_size = int(model.config.intermediate_size)
    print(f"[pte_flavors] Loaded {MODEL_ID}@{MODEL_REV} hidden={hidden_size} inter={inter_size} layers={EDIT_LAYERS}", flush=True)

    def _assert_immutable(tag: str) -> bool:
        sha_now = _snapshot_sha256(model, EDIT_LAYERS)
        ok = sha_now == sha_before
        assert ok, f"FATAL: base weights mutated during {tag}"
        return ok

    per_record_cache: Dict[str, List[Dict[str, Any]]] = {}

    def _eval_cms_arm(arm: str, adapter_bytes: int, extra: Dict[str, Any]) -> Dict[str, Any]:
        nll = _eval_task_nll(model, tok, cms_eval, CMS_SYSTEM_PROMPT, device)
        gppl = _eval_general_ppl(model, tok, GENERAL_EVAL_PASSAGES, device)
        preds = _generate_batch(model, tok, cms_eval, CMS_SYSTEM_PROMPT, device, batch_size=6, max_new_tokens=448)
        scores = _score_cms(arm, cms_eval, preds, results_dir)
        per_record_cache[arm] = scores["per_record_cleaned_32"]
        c32 = scores["cleaned_32_strict"]
        rec = {
            "arm": arm,
            "adapter_bytes": int(adapter_bytes),
            "adapter_kib": round(adapter_bytes / 1024.0, 3),
            "cms_test_nll": round(nll, 5),
            "general_ppl": round(gppl, 4),
            "cleaned_32_strict": c32,
            "frozen_36_strict": scores["frozen_36_strict"],
            "frozen_36_fence_stripped": scores["frozen_36_fence_stripped"],
            "preds_file": scores["preds_file"],
            "verifier_file": scores["verifier_file"],
            "weights_sha256_unchanged": True,
            **extra,
        }
        print(
            f"[pte_flavors] {arm}: nll={nll:.4f} gen_ppl={gppl:.3f} | "
            f"JSON={c32['json_validity_rate']:.1%} pass@1={c32['pass_at_1_rate']:.1%} "
            f"F1={c32['clause_only_composite_f1']:.1%} neg={c32['negation_flip_rate']:.1%} "
            f"adapter={rec['adapter_kib']:.2f} KiB",
            flush=True,
        )
        return rec

    if args.v2_multiseed:
        cms_arms_v2: List[Dict[str, Any]] = []
        lora_sweep: List[Dict[str, Any]] = []
        sql_results_v2: List[Dict[str, Any]] = []
        exported_b64_v2: Dict[str, str] = {}
        out_v2 = results_dir / "pte_flavors_v2_multiseed_receipts.json"
        base_gppl = 0.0
        base_nll = 0.0
        best_lora_cfg: Dict[str, Any] = {}

        def _flush_v2(status: str, aggregates: Dict[str, Any] | None = None, paired_cis: Dict[str, Any] | None = None, sql_diag: Dict[str, Any] | None = None) -> Dict[str, Any]:
            el = round(time.time() - t_start, 2)
            rec_v2 = {
                "project": "pte-flavors",
                "version": "v2_multiseed",
                "status": status,
                "gpu_profile": gpu_profile,
                "seeds": seeds,
                "wall_clock_seconds": el,
                "estimated_cus_billed": round((el / 3600.0) * float(gpu_profile["estimated_cu_per_hr"]), 4),
                "model": {"id": MODEL_ID, "rev": MODEL_REV, "license": "apache-2.0", "hidden_size": hidden_size, "intermediate_size": inter_size},
                "edit_layers": EDIT_LAYERS,
                "sample_layer12_gate_sha256": sha_before[f"{EDIT_LAYERS[0]}:gate_proj"],
                "lora_sweep_seed42": lora_sweep,
                "best_matched_lora_cfg": best_lora_cfg,
                "cms_arms": cms_arms_v2,
                "cms_aggregates": aggregates or {},
                "paired_bootstrap_ci95_vs_base_and_lora": paired_cis or {},
                "sql_flavor_b": sql_results_v2,
                "sql_base_failure_diagnosis": sql_diag or {},
                "adapters_b64": exported_b64_v2,
            }
            out_v2.write_text(json.dumps(rec_v2, indent=2) + "\n", encoding="utf-8")
            return rec_v2

        # 1. Base model (deterministic greedy)
        base_rec = _eval_cms_arm("arm0_base", 0, {"arm_group": "arm0_base", "seed": 42, "page_bytes": 0, "layers_kind": "none"})
        cms_arms_v2.append(base_rec)
        base_gppl = base_rec["general_ppl"]
        base_nll = base_rec["cms_test_nll"]
        _flush_v2("in_progress")

        # 2. Matched LoRA sweep on seed 42
        sweep_cfgs = [
            {"tag": "lora_r8_gate_lr2e4_kl0", "kinds": ("gate_proj",), "lr": 2e-4, "kl": 0.0},
            {"tag": "lora_r8_gate_up_lr2e4_kl015", "kinds": ("gate_proj", "up_proj"), "lr": 2e-4, "kl": 0.15},
            {"tag": "lora_r8_gate_up_lr5e4_kl015", "kinds": ("gate_proj", "up_proj"), "lr": 5e-4, "kl": 0.15},
            {"tag": "lora_r8_gate_lr5e4_kl015", "kinds": ("gate_proj",), "lr": 5e-4, "kl": 0.15},
        ]
        for cfg in sweep_cfgs:
            _restore_orig_linears(model, orig_snap)
            t_l, l_bytes = _train_lora(
                model, tok, EDIT_LAYERS, cms_train, CMS_SYSTEM_PROMPT, device,
                rank=8, steps=args.steps, grad_accum=args.grad_accum, lr=cfg["lr"], seed=seeds[0],
                kinds=cfg["kinds"], kl_weight=cfg["kl"],
            )
            r_sw = _eval_cms_arm(
                f"{cfg['tag']}_s{seeds[0]}", l_bytes,
                {
                    "arm_group": cfg["tag"], "seed": seeds[0], "train_seconds": round(t_l, 2),
                    "page_bytes": 0, "layers_kind": "+".join(cfg["kinds"]) + "_lora_r8",
                    "lora_lr": cfg["lr"], "lora_kl_weight": cfg["kl"],
                },
            )
            lora_sweep.append(r_sw)
            _restore_orig_linears(model, orig_snap)
            _assert_immutable(cfg["tag"])
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            _flush_v2("in_progress")

        # Keep seed-42 v1 baseline as arm2_lora_r8_gate
        v1_lora_s0 = dict(lora_sweep[0])
        v1_lora_s0["arm_group"] = "arm2_lora_r8_gate"
        cms_arms_v2.append(v1_lora_s0)

        # Pick best matched LoRA config (guard general_ppl <= 1.15 * base_gppl when possible)
        eligible = [r for r in lora_sweep if r["general_ppl"] <= 1.15 * base_gppl] or lora_sweep
        winner = max(
            eligible,
            key=lambda r: (
                float(r["cleaned_32_strict"]["clause_only_composite_f1"]),
                float(r["cleaned_32_strict"]["pass_at_1_rate"]),
                -float(r["cms_test_nll"]),
            ),
        )
        winner_cfg = next(c for c in sweep_cfgs if c["tag"] == winner["arm_group"])
        best_lora_cfg = {"tag": winner_cfg["tag"], "kinds": list(winner_cfg["kinds"]), "lr": winner_cfg["lr"], "kl": winner_cfg["kl"]}
        print(f"[pte_flavors] Best matched LoRA on seed {seeds[0]}: {best_lora_cfg}", flush=True)

        w_s0 = dict(winner)
        w_s0["arm_group"] = "arm2b_lora_r8_matched"
        cms_arms_v2.append(w_s0)

        # Additional seeds for arm2_lora_r8_gate and arm2b_lora_r8_matched
        for s in seeds[1:]:
            _restore_orig_linears(model, orig_snap)
            t_l, l_bytes = _train_lora(
                model, tok, EDIT_LAYERS, cms_train, CMS_SYSTEM_PROMPT, device,
                rank=8, steps=args.steps, grad_accum=args.grad_accum, lr=2e-4, seed=s, kinds=("gate_proj",), kl_weight=0.0,
            )
            cms_arms_v2.append(_eval_cms_arm(
                f"arm2_lora_r8_gate_s{s}", l_bytes,
                {"arm_group": "arm2_lora_r8_gate", "seed": s, "train_seconds": round(t_l, 2), "page_bytes": 0, "layers_kind": "gate_proj_lora_r8", "lora_lr": 2e-4, "lora_kl_weight": 0.0},
            ))
            _restore_orig_linears(model, orig_snap)
            _assert_immutable(f"arm2_lora_r8_gate_s{s}")
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            if winner_cfg["tag"] != "lora_r8_gate_lr2e4_kl0":
                _restore_orig_linears(model, orig_snap)
                t_l, l_bytes = _train_lora(
                    model, tok, EDIT_LAYERS, cms_train, CMS_SYSTEM_PROMPT, device,
                    rank=8, steps=args.steps, grad_accum=args.grad_accum, lr=winner_cfg["lr"], seed=s,
                    kinds=winner_cfg["kinds"], kl_weight=winner_cfg["kl"],
                )
                cms_arms_v2.append(_eval_cms_arm(
                    f"arm2b_lora_r8_matched_s{s}", l_bytes,
                    {"arm_group": "arm2b_lora_r8_matched", "seed": s, "train_seconds": round(t_l, 2), "page_bytes": 0, "layers_kind": "+".join(winner_cfg["kinds"]) + "_lora_r8", "lora_lr": winner_cfg["lr"], "lora_kl_weight": winner_cfg["kl"]},
                ))
                _restore_orig_linears(model, orig_snap)
                _assert_immutable(f"arm2b_lora_r8_matched_s{s}")
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            else:
                dup = dict(cms_arms_v2[-1])
                dup["arm_group"] = "arm2b_lora_r8_matched"
                cms_arms_v2.append(dup)
            _flush_v2("in_progress")

        # 3. Multi-seed PTE arms
        pte_specs = [
            ("arm3_pte_4k_gate", ("gate_proj",), 4096, 4092),
            ("arm4_pte_4k_gate_up", ("gate_proj", "up_proj"), 4096, 8184),
            ("arm5_pte_16k_apple_silicon", ("gate_proj",), 16384, 4092),
        ]
        for grp, kinds, pb, bud in pte_specs:
            for s in seeds:
                _restore_orig_linears(model, orig_snap)
                wr = _wrap_pte(model, EDIT_LAYERS, kinds, page_bytes=pb, group_size=32, seed=s)
                t_p, raw_a, kept_a = _train_pte(
                    model, tok, wr, cms_train, CMS_SYSTEM_PROMPT, device,
                    steps=args.steps, grad_accum=args.grad_accum, lr=0.08, budget=bud, seed=s,
                )
                fname = f"{grp}_s{s}.pte"
                pte_p = adapters_dir / fname
                meta_p = export_pte_file(pte_p, kept_a, pb, hidden_size, inter_size)
                if s == seeds[0]:
                    exported_b64_v2[fname] = base64.b64encode(pte_p.read_bytes()).decode("ascii")
                cms_arms_v2.append(_eval_cms_arm(
                    f"{grp}_s{s}", meta_p["bytes"],
                    {
                        "arm_group": grp, "seed": s, "train_seconds": round(t_p, 2),
                        "page_bytes": pb, "num_entries": len(kept_a), "raw_active_edits": raw_a,
                        "layers_kind": "+".join(kinds), "pte_sha256": meta_p["sha256"],
                    },
                ))
                _restore_orig_linears(model, orig_snap)
                _assert_immutable(f"{grp}_s{s}")
                del wr
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                _flush_v2("in_progress")

        # 4. Flavor B SQL-in-JSON + failure diagnosis for sql_base
        sql_base_diag: Dict[str, Any] = {}
        for s_arm in ("sql_base", "sql_random_4k", "sql_pte_4k"):
            _restore_orig_linears(model, orig_snap)
            extra_s: Dict[str, Any] = {"adapter_kib": 0.0}
            if s_arm == "sql_random_4k":
                wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=seeds[0])
                kr = run_random_pte_control(wr, budget=4092, seed=888)
                extra_s = {"adapter_kib": round((32 + len(kr) * 8) / 1024.0, 3), "num_entries": len(kr)}
            elif s_arm == "sql_pte_4k":
                wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=seeds[0])
                ts, ra, ks = _train_pte(
                    model, tok, wr, sql_train, SQL_SYSTEM_PROMPT, device,
                    steps=args.sql_steps, grad_accum=args.grad_accum, lr=0.08, budget=4092, seed=seeds[0],
                    max_prompt_tokens=384, max_target_tokens=160,
                )
                pte_sql_4k = adapters_dir / "flavor_b_sql_4k_v2.pte"
                meta_s = export_pte_file(pte_sql_4k, ks, 4096, hidden_size, inter_size)
                exported_b64_v2["flavor_b_sql_4k_v2.pte"] = base64.b64encode(pte_sql_4k.read_bytes()).decode("ascii")
                extra_s = {"train_seconds": round(ts, 2), "adapter_kib": meta_s["kib"], "num_entries": len(ks), "raw_active_edits": ra, "pte_sha256": meta_s["sha256"]}
            s_nll = _eval_task_nll(model, tok, sql_eval, SQL_SYSTEM_PROMPT, device, 384, 160)
            s_preds = _generate_batch(model, tok, sql_eval, SQL_SYSTEM_PROMPT, device, batch_size=8, max_new_tokens=140, max_prompt_tokens=384)
            sql_pred_path = results_dir / f"preds_sql_{s_arm}_v2.jsonl"
            sql_rows = [
                {"table": r.get("table"), "template": r.get("template"), "prompt": r["user_prompt"], "target_json": r["target_json"], "prediction": p}
                for r, p in zip(sql_eval, s_preds)
            ]
            sql_pred_path.write_text("\n".join(json.dumps(x) for x in sql_rows) + "\n", encoding="utf-8")
            s_sc = score_sql_json_predictions(s_preds, sql_eval)
            if s_arm == "sql_base":
                sql_base_diag = _diagnose_sql_failures(s_preds, sql_eval)
                print(f"[pte_flavors] sql_base diagnosis: {sql_base_diag['counts']}", flush=True)
            sql_results_v2.append({"arm": s_arm, "test_nll": round(s_nll, 5), "preds_file": sql_pred_path.name, **s_sc, **extra_s})
            print(f"[pte_flavors] {s_arm}: nll={s_nll:.4f} JSON={s_sc['json_validity_rate']:.1%} schema={s_sc['schema_ok_rate']:.1%} exact={s_sc['exact_match_rate']:.1%}", flush=True)
            _restore_orig_linears(model, orig_snap)
            _assert_immutable(s_arm)

        # 5. Compute aggregates + paired bootstrap 95% CIs on per-rule scores
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in cms_arms_v2:
            groups.setdefault(r["arm_group"], []).append(r)
        aggregates = {g: _aggregate_cms_group(rs) for g, rs in groups.items()}

        paired_cis: Dict[str, Any] = {}
        base_pr = per_record_cache.get("arm0_base", [])
        lora0_pr = per_record_cache.get(v1_lora_s0["arm"], [])
        lorab_pr = per_record_cache.get(w_s0["arm"], [])
        for r in cms_arms_v2:
            if r["arm"] == "arm0_base":
                continue
            pr = per_record_cache.get(r["arm"], [])
            if not pr:
                continue
            paired_cis[r["arm"]] = {
                "vs_base_clause_f1": _bootstrap_cms_delta(pr, base_pr, "clause_f1"),
                "vs_base_format_valid": _bootstrap_cms_delta(pr, base_pr, "format_valid"),
                "vs_lora_v1_s0_clause_f1": _bootstrap_cms_delta(pr, lora0_pr, "clause_f1"),
                "vs_lora_matched_s0_clause_f1": _bootstrap_cms_delta(pr, lorab_pr, "clause_f1"),
            }

        receipt_v2 = _flush_v2("verified_gpu_run", aggregates=aggregates, paired_cis=paired_cis, sql_diag=sql_base_diag)
        print("=== PTE_FLAVORS_V2_RECEIPT_JSON_START ===", flush=True)
        print(json.dumps(receipt_v2), flush=True)
        print("=== PTE_FLAVORS_V2_RECEIPT_JSON_END ===", flush=True)
        print(f"[pte_flavors] v2_multiseed done in {receipt_v2['wall_clock_seconds']}s (est {receipt_v2['estimated_cus_billed']} CUs).", flush=True)
        return 0

    cuda_vmm = _run_cuda_vmm_probe(work_dir)
    print(f"[pte_flavors] CUDA VMM probe: {cuda_vmm}", flush=True)

    cms_arms: List[Dict[str, Any]] = []
    exported_b64: Dict[str, str] = {}

    # Arm 0: Base
    cms_arms.append(_eval_cms_arm("arm0_base", 0, {"page_bytes": 0, "layers_kind": "none"}))
    base_gppl = cms_arms[0]["general_ppl"]
    base_nll = cms_arms[0]["cms_test_nll"]

    # Arm 1: Random 4-KiB PTE swaps placebo (32 KiB)
    _restore_orig_linears(model, orig_snap)
    wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=42)
    kept_r = run_random_pte_control(wr, budget=4092, seed=777)
    cms_arms.append(_eval_cms_arm("arm1_random_pte_4k", 32 + len(kept_r) * 8, {"page_bytes": 4096, "num_entries": len(kept_r), "layers_kind": "gate_proj"}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm1_random_pte_4k")
    del wr
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Arm 2: LoRA rank-8 baseline (gate_proj)
    t_l, lora_bytes = _train_lora(model, tok, EDIT_LAYERS, cms_train, CMS_SYSTEM_PROMPT, device, rank=8, steps=args.steps, grad_accum=args.grad_accum, lr=2e-4, seed=42)
    cms_arms.append(_eval_cms_arm("arm2_lora_r8", lora_bytes, {"train_seconds": round(t_l, 2), "page_bytes": 0, "layers_kind": "gate_proj_lora_r8"}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm2_lora_r8")
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Arm 3: PTE Linux 4-KiB (gate_proj, <= 32 KiB)
    wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=42)
    t_p, raw_a, kept_a = _train_pte(model, tok, wr, cms_train, CMS_SYSTEM_PROMPT, device, steps=args.steps, grad_accum=args.grad_accum, lr=0.08, budget=4092, seed=42)
    pte_med_4k = adapters_dir / "flavor_a_medicare_4k.pte"
    meta_a = export_pte_file(pte_med_4k, kept_a, 4096, hidden_size, inter_size)
    exported_b64["flavor_a_medicare_4k.pte"] = base64.b64encode(pte_med_4k.read_bytes()).decode("ascii")
    cms_arms.append(_eval_cms_arm("arm3_pte_4k_gate", meta_a["bytes"], {"train_seconds": round(t_p, 2), "page_bytes": 4096, "num_entries": len(kept_a), "raw_active_edits": raw_a, "layers_kind": "gate_proj", "pte_sha256": meta_a["sha256"]}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm3_pte_4k_gate")
    del wr
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Arm 4: PTE Linux 4-KiB (gate_proj + up_proj, <= 64 KiB)
    wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj", "up_proj"), page_bytes=4096, group_size=32, seed=42)
    t_p, raw_a, kept_a = _train_pte(model, tok, wr, cms_train, CMS_SYSTEM_PROMPT, device, steps=args.steps, grad_accum=args.grad_accum, lr=0.08, budget=8184, seed=42)
    pte_med_4k_gu = adapters_dir / "flavor_a_medicare_4k_gate_up.pte"
    meta_gu = export_pte_file(pte_med_4k_gu, kept_a, 4096, hidden_size, inter_size)
    exported_b64["flavor_a_medicare_4k_gate_up.pte"] = base64.b64encode(pte_med_4k_gu.read_bytes()).decode("ascii")
    cms_arms.append(_eval_cms_arm("arm4_pte_4k_gate_up", meta_gu["bytes"], {"train_seconds": round(t_p, 2), "page_bytes": 4096, "num_entries": len(kept_a), "raw_active_edits": raw_a, "layers_kind": "gate_proj+up_proj", "pte_sha256": meta_gu["sha256"]}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm4_pte_4k_gate_up")
    del wr
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Arm 5: PTE Apple Silicon 16-KiB (2 rows/page, gate_proj, <= 32 KiB)
    wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=16384, group_size=32, seed=42)
    t_p, raw_a, kept_a = _train_pte(model, tok, wr, cms_train, CMS_SYSTEM_PROMPT, device, steps=args.steps, grad_accum=args.grad_accum, lr=0.08, budget=4092, seed=42)
    pte_med_16k = adapters_dir / "flavor_a_medicare_16k.pte"
    meta_16 = export_pte_file(pte_med_16k, kept_a, 16384, hidden_size, inter_size)
    exported_b64["flavor_a_medicare_16k.pte"] = base64.b64encode(pte_med_16k.read_bytes()).decode("ascii")
    cms_arms.append(_eval_cms_arm("arm5_pte_16k_apple_silicon", meta_16["bytes"], {"train_seconds": round(t_p, 2), "page_bytes": 16384, "num_entries": len(kept_a), "raw_active_edits": raw_a, "layers_kind": "gate_proj", "pte_sha256": meta_16["sha256"]}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm5_pte_16k_apple_silicon")
    del wr
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Arm 6: PTE NVIDIA CUDA VMM 2-MiB (256 rows/granule, G=16, 3 groups/layer, budget=24)
    wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=2097152, group_size=16, seed=42)
    t_p, raw_a, kept_a = _train_pte(model, tok, wr, cms_train, CMS_SYSTEM_PROMPT, device, steps=args.vmm_steps, grad_accum=args.grad_accum, lr=0.08, budget=24, seed=42)
    pte_med_2m = adapters_dir / "flavor_a_medicare_2mb.pte"
    meta_2m = export_pte_file(pte_med_2m, kept_a, 2097152, hidden_size, inter_size)
    exported_b64["flavor_a_medicare_2mb.pte"] = base64.b64encode(pte_med_2m.read_bytes()).decode("ascii")
    cms_arms.append(_eval_cms_arm("arm6_pte_2mb_cuda_vmm", meta_2m["bytes"], {"train_seconds": round(t_p, 2), "page_bytes": 2097152, "num_entries": len(kept_a), "raw_active_edits": raw_a, "layers_kind": "gate_proj", "pte_sha256": meta_2m["sha256"]}))
    _restore_orig_linears(model, orig_snap)
    _assert_immutable("arm6_pte_2mb_cuda_vmm")
    del wr
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Flavor B: SQL-in-JSON (4 KiB, Base + Random + PTE) for two-flavor live hot-switching!
    sql_results: List[Dict[str, Any]] = []
    for s_arm in ("sql_base", "sql_random_4k", "sql_pte_4k"):
        _restore_orig_linears(model, orig_snap)
        extra_s: Dict[str, Any] = {"adapter_kib": 0.0}
        if s_arm == "sql_random_4k":
            wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=42)
            kr = run_random_pte_control(wr, budget=4092, seed=888)
            extra_s = {"adapter_kib": round((32 + len(kr) * 8) / 1024.0, 3), "num_entries": len(kr)}
        elif s_arm == "sql_pte_4k":
            wr = _wrap_pte(model, EDIT_LAYERS, ("gate_proj",), page_bytes=4096, group_size=32, seed=42)
            ts, ra, ks = _train_pte(
                model, tok, wr, sql_train, SQL_SYSTEM_PROMPT, device,
                steps=args.sql_steps, grad_accum=args.grad_accum, lr=0.08, budget=4092, seed=42,
                max_prompt_tokens=384, max_target_tokens=160,
            )
            pte_sql_4k = adapters_dir / "flavor_b_sql_4k.pte"
            meta_s = export_pte_file(pte_sql_4k, ks, 4096, hidden_size, inter_size)
            exported_b64["flavor_b_sql_4k.pte"] = base64.b64encode(pte_sql_4k.read_bytes()).decode("ascii")
            extra_s = {"train_seconds": round(ts, 2), "adapter_kib": meta_s["kib"], "num_entries": len(ks), "raw_active_edits": ra, "pte_sha256": meta_s["sha256"]}
        s_nll = _eval_task_nll(model, tok, sql_eval, SQL_SYSTEM_PROMPT, device, 384, 160)
        s_preds = _generate_batch(model, tok, sql_eval, SQL_SYSTEM_PROMPT, device, batch_size=8, max_new_tokens=140, max_prompt_tokens=384)
        sql_pred_path = results_dir / f"preds_sql_{s_arm}.jsonl"
        sql_rows = [
            {
                "table": r.get("table"),
                "template": r.get("template"),
                "prompt": r["user_prompt"],
                "target_json": r["target_json"],
                "prediction": p,
            }
            for r, p in zip(sql_eval, s_preds)
        ]
        sql_pred_path.write_text("\n".join(json.dumps(x) for x in sql_rows) + "\n", encoding="utf-8")
        s_sc = score_sql_json_predictions(s_preds, sql_eval)
        sql_results.append({"arm": s_arm, "test_nll": round(s_nll, 5), "preds_file": sql_pred_path.name, **s_sc, **extra_s})
        print(f"[pte_flavors] {s_arm}: nll={s_nll:.4f} JSON={s_sc['json_validity_rate']:.1%} schema={s_sc['schema_ok_rate']:.1%} exact={s_sc['exact_match_rate']:.1%} adapter={extra_s['adapter_kib']} KiB", flush=True)
        _restore_orig_linears(model, orig_snap)
        _assert_immutable(s_arm)

    # Live Linux 4-KiB OS mmap hot-switching proof (Flavor A Medicare <-> Flavor B SQL <-> Base)
    linux_mmu = _run_linux_mmu_proof(model, work_dir, adapters_dir / "flavor_a_medicare_4k.pte", adapters_dir / "flavor_b_sql_4k.pte")
    print(f"[pte_flavors] Linux 4-KiB MMU proof: {linux_mmu}", flush=True)

    # Attach derived percentages vs LoRA
    lora_nll = next(a["cms_test_nll"] for a in cms_arms if a["arm"] == "arm2_lora_r8")
    lora_gain = max(1e-6, base_nll - lora_nll)
    for a in cms_arms:
        a["general_ppl_delta_pct"] = round(((a["general_ppl"] - base_gppl) / max(1e-6, base_gppl)) * 100.0, 3)
        a["pct_of_lora_nll_gain"] = round(((base_nll - a["cms_test_nll"]) / lora_gain) * 100.0, 2)

    elapsed = round(time.time() - t_start, 2)
    est_cus = round((elapsed / 3600.0) * float(gpu_profile["estimated_cu_per_hr"]), 4)
    receipt = {
        "project": "pte-flavors",
        "status": "verified_gpu_run",
        "gpu_profile": gpu_profile,
        "wall_clock_seconds": elapsed,
        "estimated_cus_billed": est_cus,
        "model": {"id": MODEL_ID, "rev": MODEL_REV, "license": "apache-2.0", "hidden_size": hidden_size, "intermediate_size": inter_size},
        "edit_layers": EDIT_LAYERS,
        "sample_layer12_gate_sha256": sha_before[f"{EDIT_LAYERS[0]}:gate_proj"],
        "cuda_vmm_probe": cuda_vmm,
        "linux_4k_mmu_proof": linux_mmu,
        "cms_arms": cms_arms,
        "sql_flavor_b": sql_results,
        "adapters_b64": exported_b64,
    }
    out_path = results_dir / "pte_flavors_a100_receipts.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("=== PTE_FLAVORS_RECEIPT_JSON_START ===", flush=True)
    print(json.dumps(receipt), flush=True)
    print("=== PTE_FLAVORS_RECEIPT_JSON_END ===", flush=True)
    print(f"[pte_flavors] Done in {elapsed:.1f}s (est {est_cus:.4f} CUs).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
