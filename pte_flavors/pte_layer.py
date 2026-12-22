"""Cleanroom MIT implementation of differentiable OS page-table swap tuning.

Supports arbitrary hardware page sizes (4 KiB Linux, 16 KiB Apple Silicon, 2 MiB CUDA VMM)
on strictly frozen BF16 Linear projections (`requires_grad=False`, SHA-256 immutable).
Inspired by Alexey Fateev (@superalesha, alesha-pro/weird-silicon/02-pte-tuning).
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BF16_BYTES = 2
PTE_MAGIC = b"PTEADPT1"
HEADER_FMT = "<8sIIIIII"  # magic(8), version(4), mode(4), page_bytes(4), num_entries(4), hidden_size(4), intermediate_size(4)
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_FMT = "<HBBHH"  # layer_slot(2), tensor_kind(1), flags(1), page_a(2), page_b(2) = 8 bytes
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
assert HEADER_SIZE == 32
assert ENTRY_SIZE == 8

TENSOR_KIND_TO_ID = {"gate_proj": 0, "up_proj": 1}


def tensor_sha256(t: torch.Tensor) -> str:
    """Exact SHA-256 of raw BF16 tensor bytes on CPU."""
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_group_indices(
    page_vectors: torch.Tensor,
    group_size: int,
    strategy: str = "norm_diverse",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition N pages into [N // group_size, group_size] disjoint groups.

    Returns `(idx [num_groups, group_size], inv_idx [N])`.
    """
    n_pages = int(page_vectors.shape[0])
    if group_size <= 0 or n_pages % group_size != 0:
        raise ValueError(f"n_pages={n_pages} must be divisible by positive group_size={group_size}")
    num_groups = n_pages // group_size
    if strategy == "contiguous":
        perm = torch.arange(n_pages, dtype=torch.long)
    elif strategy == "norm_diverse":
        norms = page_vectors.float().norm(dim=-1).cpu()
        order = torch.argsort(norms)
        perm = order.view(group_size, num_groups).t().contiguous().view(-1)
    elif strategy == "random":
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_pages, generator=gen)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    idx = perm.view(num_groups, group_size)
    inv_idx = torch.empty(n_pages, dtype=torch.long)
    inv_idx[perm] = torch.arange(n_pages, dtype=torch.long)
    return idx, inv_idx


def _make_swap_basis(group_size: int, device: torch.device) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    pairs = [(u, v) for u in range(group_size) for v in range(u + 1, group_size)]
    num_opts = 1 + len(pairs)
    basis = torch.zeros((num_opts, group_size, group_size), device=device, dtype=torch.float32)
    basis[0] = torch.eye(group_size, device=device, dtype=torch.float32)
    for k, (u, v) in enumerate(pairs, start=1):
        basis[k] = torch.eye(group_size, device=device, dtype=torch.float32)
        basis[k, u, u] = 0.0
        basis[k, v, v] = 0.0
        basis[k, u, v] = 1.0
        basis[k, v, u] = 1.0
    return pairs, basis


class PTELinear(nn.Module):
    """Frozen BF16 nn.Linear wrapped with differentiable discrete page-pair swap routing.

    Supports:
    - `two_pages_per_row`: `row_bytes == 2 * page_bytes` (e.g. Qwen3-8B `4096`-dim BF16 on Linux `4 KiB`).
    - `multi_rows_per_page`: `page_bytes % row_bytes == 0` (e.g. Qwen3-8B on Apple Silicon `16 KiB` = 2 rows/page,
      or NVIDIA CUDA VMM `2 MiB` = 256 rows/granule).
    """

    def __init__(
        self,
        orig_linear: nn.Linear,
        layer_idx: int,
        layer_slot: int = 0,
        tensor_kind: str = "gate_proj",
        page_bytes: int = 4096,
        group_size: int = 32,
        strategy: str = "norm_diverse",
        alpha_init: float = 1.5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if orig_linear.bias is not None:
            raise ValueError("PTELinear expects bias=None projection")
        if orig_linear.weight.dtype != torch.bfloat16:
            raise ValueError(f"PTELinear requires bfloat16 weights, got {orig_linear.weight.dtype}")
        if tensor_kind not in TENSOR_KIND_TO_ID:
            raise ValueError(f"Unsupported tensor_kind={tensor_kind}")
        page_bytes_i = int(page_bytes)
        if page_bytes_i <= 0 or (page_bytes_i & (page_bytes_i - 1)) != 0:
            raise ValueError(f"page_bytes must be a positive power of two, got {page_bytes}")

        self.layer_idx = int(layer_idx)
        self.layer_slot = int(layer_slot)
        self.tensor_kind = tensor_kind
        self.tensor_kind_id = TENSOR_KIND_TO_ID[tensor_kind]
        self.page_bytes = page_bytes_i
        self.elems_per_page = self.page_bytes // BF16_BYTES
        self.group_size = int(group_size)
        self.out_features, self.in_features = orig_linear.weight.shape

        self.register_buffer("weight", orig_linear.weight.detach())
        self.weight.requires_grad_(False)

        self.tau = 1.0
        self.gumbel_scale = 0.0
        self.hard_eval = False
        self.identity_mode = False
        self.pruned_targets: Optional[Tuple[torch.Tensor, ...]] = None

        row_bytes = self.in_features * BF16_BYTES
        dev = self.weight.device
        self.swap_pairs, swap_basis = _make_swap_basis(self.group_size, dev)
        self.num_opts = 1 + len(self.swap_pairs)
        self.register_buffer("swap_basis", swap_basis)

        if row_bytes == 2 * self.page_bytes:
            self.layout = "two_pages_per_row"
            self.pages_per_layer = self.out_features * 2
            self.rows_per_page = 0.5
            w_l = self.weight[:, : self.elems_per_page]
            w_r = self.weight[:, self.elems_per_page :]
            idx_l, inv_l = build_group_indices(w_l, self.group_size, strategy, seed + layer_idx * 2)
            idx_r, inv_r = build_group_indices(w_r, self.group_size, strategy, seed + layer_idx * 2 + 1)
            self.register_buffer("idx_l", idx_l.to(dev))
            self.register_buffer("inv_l", inv_l.to(dev))
            self.register_buffer("idx_r", idx_r.to(dev))
            self.register_buffer("inv_r", inv_r.to(dev))
            self.num_groups_per_half = self.out_features // self.group_size
            init_vec = torch.zeros((self.num_groups_per_half, self.num_opts), device=dev, dtype=torch.float32)
            init_vec[:, 0] = float(alpha_init)
            self.logits_l = nn.Parameter(init_vec.clone())
            self.logits_r = nn.Parameter(init_vec.clone())
        elif self.page_bytes % row_bytes == 0:
            self.layout = "multi_rows_per_page"
            self.rows_per_page = self.page_bytes // row_bytes
            if self.out_features % self.rows_per_page != 0:
                raise ValueError(
                    f"out_features={self.out_features} not divisible by rows_per_page={self.rows_per_page}"
                )
            self.pages_per_layer = self.out_features // self.rows_per_page
            w_pages = self.weight.view(self.pages_per_layer, self.elems_per_page)
            idx_p, inv_p = build_group_indices(w_pages, self.group_size, strategy, seed + layer_idx * 3 + self.tensor_kind_id)
            self.register_buffer("idx_p", idx_p.to(dev))
            self.register_buffer("inv_p", inv_p.to(dev))
            self.num_groups = self.pages_per_layer // self.group_size
            init_vec = torch.zeros((self.num_groups, self.num_opts), device=dev, dtype=torch.float32)
            init_vec[:, 0] = float(alpha_init)
            self.logits_p = nn.Parameter(init_vec.clone())
        else:
            raise ValueError(
                f"Incompatible geometry: row_bytes={row_bytes}, page_bytes={self.page_bytes}, "
                "expected row_bytes == 2*page_bytes or page_bytes % row_bytes == 0"
            )

        if self.pages_per_layer > 65535:
            raise ValueError(f"pages_per_layer={self.pages_per_layer} exceeds uint16 limit")

    def _routing_matrix(self, logits: torch.Tensor, pruned_opt: Optional[torch.Tensor] = None) -> torch.Tensor:
        if pruned_opt is not None:
            return self.swap_basis[pruned_opt].to(dtype=self.weight.dtype)
        if self.hard_eval or not self.training:
            opt = logits.argmax(dim=-1)
            return self.swap_basis[opt].to(dtype=self.weight.dtype)
        noisy = logits
        if self.gumbel_scale > 0.0:
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            noisy = logits + self.gumbel_scale * gumbel
        probs = F.softmax(noisy / self.tau, dim=-1)
        opt = noisy.argmax(dim=-1)
        probs_hard = F.one_hot(opt, num_classes=self.num_opts).to(dtype=probs.dtype)
        probs_ste = probs_hard - probs.detach() + probs
        return torch.einsum("go,oij->gij", probs_ste, self.swap_basis).to(dtype=self.weight.dtype)

    def expected_active_edits(self) -> torch.Tensor:
        def _cnt(logits: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(logits / self.tau, dim=-1)
            return (1.0 - probs[:, 0]).sum()

        if self.layout == "two_pages_per_row":
            return _cnt(self.logits_l) + _cnt(self.logits_r)
        return _cnt(self.logits_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity_mode:
            return F.linear(x, self.weight)
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]

        if self.layout == "two_pages_per_row":
            x_l = x2d[:, : self.elems_per_page]
            x_r = x2d[:, self.elems_per_page :]
            w_l = self.weight[:, : self.elems_per_page]
            w_r = self.weight[:, self.elems_per_page :]
            h_l = F.linear(x_l, w_l)
            h_r = F.linear(x_r, w_r)

            pl = self._routing_matrix(self.logits_l, None if self.pruned_targets is None else self.pruned_targets[0])
            pr = self._routing_matrix(self.logits_r, None if self.pruned_targets is None else self.pruned_targets[1])
            hl_out = torch.einsum("ngj,gkj->ngk", h_l[:, self.idx_l], pl).reshape(n_tok, self.out_features)[:, self.inv_l]
            hr_out = torch.einsum("ngj,gkj->ngk", h_r[:, self.idx_r], pr).reshape(n_tok, self.out_features)[:, self.inv_r]
            return (hl_out + hr_out).reshape(*orig_shape, self.out_features)

        h = F.linear(x2d, self.weight)
        h_pages = h.view(n_tok, self.pages_per_layer, int(self.rows_per_page))
        pp = self._routing_matrix(self.logits_p, None if self.pruned_targets is None else self.pruned_targets[0])
        h_out = torch.einsum("ngjr,gkj->ngkr", h_pages[:, self.idx_p, :], pp).reshape(
            n_tok, self.pages_per_layer, int(self.rows_per_page)
        )
        return h_out[:, self.inv_p, :].reshape(*orig_shape, self.out_features)

    @torch.no_grad()
    def count_hard_edits(self) -> int:
        if self.layout == "two_pages_per_row":
            return int((self.logits_l.argmax(dim=-1) > 0).sum().item() + (self.logits_r.argmax(dim=-1) > 0).sum().item())
        return int((self.logits_p.argmax(dim=-1) > 0).sum().item())

    @torch.no_grad()
    def extract_candidates(self) -> List[Tuple[float, str, int, int, int, int, int, int]]:
        """Return list of `(margin, key, layer_slot, tensor_kind_id, half_id, group_idx, page_a, page_b)`."""
        key = f"{self.layer_idx}:{self.tensor_kind}"
        edits: List[Tuple[float, str, int, int, int, int, int, int]] = []

        def _scan(logits: torch.Tensor, idx: torch.Tensor, half_id: int, stride: int, offset: int) -> None:
            l_cpu = logits.detach().float().cpu()
            idx_cpu = idx.detach().cpu()
            am = l_cpu.argmax(dim=-1)
            nz = (am > 0).nonzero(as_tuple=False).view(-1).tolist()
            for g in nz:
                opt = int(am[g].item())
                u, v = self.swap_pairs[opt - 1]
                margin = float((l_cpu[g, opt] - l_cpu[g, 0]).item())
                page_a = int(idx_cpu[g, u].item()) * stride + offset
                page_b = int(idx_cpu[g, v].item()) * stride + offset
                edits.append((margin, key, self.layer_slot, self.tensor_kind_id, half_id, g, page_a, page_b))

        if self.layout == "two_pages_per_row":
            _scan(self.logits_l, self.idx_l, 0, 2, 0)
            _scan(self.logits_r, self.idx_r, 1, 2, 1)
        else:
            _scan(self.logits_p, self.idx_p, 0, 1, 0)
        return edits

    @torch.no_grad()
    def apply_pruned_edits(self, kept_edits: Sequence[Tuple]) -> None:
        key = f"{self.layer_idx}:{self.tensor_kind}"
        dev = self.weight.device
        seen_groups: set[Tuple[int, int]] = set()
        if self.layout == "two_pages_per_row":
            tl = torch.zeros((self.num_groups_per_half,), dtype=torch.long, device=dev)
            tr = torch.zeros((self.num_groups_per_half,), dtype=torch.long, device=dev)
            opt_lookup = {tuple(p): k for k, p in enumerate(self.swap_pairs, start=1)}
            for e in kept_edits:
                _, e_key, _, _, half_id, g, page_a, page_b = e
                if e_key != key:
                    continue
                if half_id not in (0, 1):
                    raise ValueError(f"Invalid half_id={half_id} for two_pages_per_row layout")
                if page_a == page_b:
                    raise ValueError(f"Self-swap not allowed: page_a == page_b == {page_a}")
                if (page_a % 2) != half_id or (page_b % 2) != half_id:
                    raise ValueError(
                        f"Pages ({page_a}, {page_b}) do not match half_id={half_id} parity"
                    )
                gk = (int(half_id), int(g))
                if gk in seen_groups:
                    raise ValueError(f"Duplicate group edit for {key} half={half_id} group={g}")
                seen_groups.add(gk)
                stride, off = (2, 0) if half_id == 0 else (2, 1)
                row_a, row_b = (page_a - off) // stride, (page_b - off) // stride
                grp = (self.idx_l if half_id == 0 else self.idx_r)[g].tolist()
                u, v = grp.index(row_a), grp.index(row_b)
                if u > v:
                    u, v = v, u
                opt = opt_lookup[(u, v)]
                if half_id == 0:
                    tl[g] = opt
                else:
                    tr[g] = opt
            self.pruned_targets = (tl, tr)
            self.hard_eval = True
            return

        tp = torch.zeros((self.num_groups,), dtype=torch.long, device=dev)
        opt_lookup = {tuple(p): k for k, p in enumerate(self.swap_pairs, start=1)}
        for e in kept_edits:
            _, e_key, _, _, _, g, page_a, page_b = e
            if e_key != key:
                continue
            if page_a == page_b:
                raise ValueError(f"Self-swap not allowed: page_a == page_b == {page_a}")
            gk = (0, int(g))
            if gk in seen_groups:
                raise ValueError(f"Duplicate group edit for {key} group={g}")
            seen_groups.add(gk)
            grp = self.idx_p[g].tolist()
            u, v = grp.index(page_a), grp.index(page_b)
            if u > v:
                u, v = v, u
            tp[g] = opt_lookup[(u, v)]
        self.pruned_targets = (tp,)
        self.hard_eval = True


class LoRALinear(nn.Module):
    """Frozen BF16 base weight + trainable FP32 LoRA A/B adapter."""

    def __init__(self, orig_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.out_features, self.in_features = orig_linear.weight.shape
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.register_buffer("weight", orig_linear.weight.detach())
        self.weight.requires_grad_(False)
        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=torch.float32))
        self.identity_mode = False
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight)
        if self.identity_mode:
            return base
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base + delta.to(dtype=base.dtype)

    def adapter_bytes_bf16(self) -> int:
        return (self.lora_A.numel() + self.lora_B.numel()) * BF16_BYTES


def set_pte_identity(modules: Mapping[str, PTELinear], enabled: bool) -> None:
    for m in modules.values():
        m.identity_mode = enabled


def set_pte_hard(modules: Mapping[str, PTELinear], enabled: bool) -> None:
    for m in modules.values():
        m.hard_eval = enabled


def prune_to_budget(modules: Mapping[str, PTELinear], budget: int) -> List[Tuple]:
    if int(budget) < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    all_edits: List[Tuple] = []
    for m in modules.values():
        all_edits.extend(m.extract_candidates())
    all_edits.sort(key=lambda e: e[0], reverse=True)
    kept = all_edits[: int(budget)]
    for m in modules.values():
        m.apply_pruned_edits(kept)
    return kept


def run_random_pte_control(modules: Mapping[str, PTELinear], budget: int, seed: int = 777) -> List[Tuple]:
    """Select random disjoint pairwise page swaps within groups up to `budget`."""
    if int(budget) < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    rng = random.Random(seed)
    cands: List[Tuple] = []
    for key, m in sorted(modules.items()):
        if m.layout == "two_pages_per_row":
            for half_id, stride, off, idx_t in (
                (0, 2, 0, m.idx_l.detach().cpu()),
                (1, 2, 1, m.idx_r.detach().cpu()),
            ):
                for g in range(idx_t.shape[0]):
                    u, v = rng.choice(m.swap_pairs)
                    pa = int(idx_t[g, u].item()) * stride + off
                    pb = int(idx_t[g, v].item()) * stride + off
                    cands.append((1.0, key, m.layer_slot, m.tensor_kind_id, half_id, g, pa, pb))
        else:
            idx_t = m.idx_p.detach().cpu()
            for g in range(idx_t.shape[0]):
                u, v = rng.choice(m.swap_pairs)
                pa = int(idx_t[g, u].item())
                pb = int(idx_t[g, v].item())
                cands.append((1.0, key, m.layer_slot, m.tensor_kind_id, 0, g, pa, pb))
    rng.shuffle(cands)
    kept = cands[: min(int(budget), len(cands))]
    for m in modules.values():
        m.apply_pruned_edits(kept)
    return kept


def export_pte_file(
    path: Path,
    kept_edits: Sequence[Tuple],
    page_bytes: int,
    hidden_size: int,
    intermediate_size: int,
) -> Dict[str, object]:
    """Write binary `PTEADPT1` v1 file (32-byte header + 8 bytes per swap pair)."""
    header = struct.pack(
        HEADER_FMT,
        PTE_MAGIC,
        1,  # version
        1,  # mode=swap
        int(page_bytes),
        len(kept_edits),
        int(hidden_size),
        int(intermediate_size),
    )
    chunks = [header]
    for e in kept_edits:
        _, _, layer_slot, tensor_kind_id, _, _, page_a, page_b = e
        chunks.append(struct.pack(ENTRY_FMT, int(layer_slot), int(tensor_kind_id), 0, int(page_a), int(page_b)))
    raw = b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {
        "path": str(path),
        "bytes": len(raw),
        "kib": round(len(raw) / 1024.0, 3),
        "num_entries": len(kept_edits),
        "page_bytes": int(page_bytes),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load_pte_file(path: Path) -> Tuple[Dict[str, int], List[Tuple[int, int, int, int]]]:
    """Return `(header_dict, [(layer_slot, tensor_kind_id, page_a, page_b), ...])`."""
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError("Truncated .pte header")
    magic, version, mode, page_bytes, num_entries, hidden_size, intermediate_size = struct.unpack(
        HEADER_FMT, raw[:HEADER_SIZE]
    )
    if magic != PTE_MAGIC or version != 1 or mode != 1:
        raise ValueError(f"Unsupported .pte header: magic={magic!r} version={version} mode={mode}")
    if page_bytes <= 0 or (page_bytes & (page_bytes - 1)) != 0:
        raise ValueError(f"page_bytes must be a positive power of two, got {page_bytes}")
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError(f"Invalid dimensions: hidden_size={hidden_size} intermediate_size={intermediate_size}")
    expected_len = HEADER_SIZE + num_entries * ENTRY_SIZE
    if len(raw) != expected_len:
        raise ValueError(f"Length mismatch: got {len(raw)}, expected {expected_len}")
    valid_kinds = set(TENSOR_KIND_TO_ID.values())
    entries = []
    pos = HEADER_SIZE
    for idx in range(num_entries):
        layer_slot, tensor_kind_id, flags, page_a, page_b = struct.unpack(ENTRY_FMT, raw[pos : pos + ENTRY_SIZE])
        if flags != 0:
            raise ValueError(f"Unsupported entry flags={flags} at index {idx}")
        if tensor_kind_id not in valid_kinds:
            raise ValueError(f"Unsupported tensor_kind_id={tensor_kind_id} at index {idx}")
        if page_a == page_b:
            raise ValueError(f"Self-swap entry page_a == page_b == {page_a} at index {idx}")
        entries.append((layer_slot, tensor_kind_id, page_a, page_b))
        pos += ENTRY_SIZE
    meta = {
        "version": version,
        "mode": mode,
        "page_bytes": page_bytes,
        "num_entries": num_entries,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
    }
    return meta, entries


def apply_pte_to_raw_bytes(
    raw_bytes: bytes,
    entries: Sequence[Tuple[int, int, int, int]],
    page_bytes: int,
    layer_slot: int = 0,
    tensor_kind_id: int = 0,
) -> bytes:
    """Apply `.pte` page swaps directly to raw tensor bytes for exact parity checks."""
    if page_bytes <= 0:
        raise ValueError(f"page_bytes must be > 0, got {page_bytes}")
    if len(raw_bytes) % page_bytes != 0:
        raise ValueError(f"raw_bytes length {len(raw_bytes)} is not a multiple of page_bytes {page_bytes}")
    buf = bytearray(raw_bytes)
    n_pages = len(buf) // page_bytes
    for ls, tk, pa, pb in entries:
        if ls != layer_slot or tk != tensor_kind_id:
            continue
        if pa == pb:
            raise ValueError(f"Self-swap not allowed: page_a == page_b == {pa}")
        if pa >= n_pages or pb >= n_pages:
            raise ValueError(f"Swap out of range: ({pa}, {pb}) for n_pages={n_pages}")
        sa, sb = pa * page_bytes, pb * page_bytes
        tmp = bytes(buf[sa : sa + page_bytes])
        buf[sa : sa + page_bytes] = buf[sb : sb + page_bytes]
        buf[sb : sb + page_bytes] = tmp
    return bytes(buf)
