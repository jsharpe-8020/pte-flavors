import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pte_flavors import (
    LoRALinear,
    PTELinear,
    apply_pte_to_raw_bytes,
    build_sql_json_dataset,
    export_pte_file,
    load_cms_datasets,
    load_pte_file,
    prune_to_budget,
    run_random_pte_control,
    score_sql_json_predictions,
    tensor_sha256,
)


class TestPTEFlavors(unittest.TestCase):
    def test_exact_bitwise_parity_all_3_page_layouts(self) -> None:
        torch.manual_seed(0)
        cases = [
            ("linux_4k_style", 8, 64, 64, 4),
            ("apple_16k_style", 16, 32, 128, 4),
            ("cuda_2mb_style", 32, 16, 128, 4),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, rows, cols, page_bytes, grp in cases:
                lin = nn.Linear(cols, rows, bias=False).to(dtype=torch.bfloat16)
                sha_before = tensor_sha256(lin.weight)
                pte = PTELinear(lin, layer_idx=2, layer_slot=0, tensor_kind="gate_proj", page_bytes=page_bytes, group_size=grp)
                kept = run_random_pte_control({"2:gate_proj": pte}, budget=4, seed=123)
                p = Path(td) / f"{name}.pte"
                export_pte_file(p, kept, page_bytes, cols, rows)
                meta, entries = load_pte_file(p)
                self.assertEqual(meta["page_bytes"], page_bytes)
                self.assertEqual(meta["num_entries"], len(kept))

                raw_swapped = apply_pte_to_raw_bytes(
                    lin.weight.contiguous().view(torch.uint8).numpy().tobytes(), entries, page_bytes, 0, 0
                )
                w_sw = torch.frombuffer(bytearray(raw_swapped), dtype=torch.bfloat16).reshape(rows, cols)
                x = torch.randn((4, cols), dtype=torch.bfloat16)
                if pte.layout == "two_pages_per_row":
                    ep = page_bytes // 2
                    ref = F.linear(x[:, :ep], w_sw[:, :ep]) + F.linear(x[:, ep:], w_sw[:, ep:])
                    self.assertEqual(float((pte(x) - ref).abs().max().item()), 0.0, f"{name} split diff")
                    self.assertLessEqual(float((pte(x) - F.linear(x, w_sw)).abs().max().item()), 0.032, f"{name} bf16 ulp")
                else:
                    diff = float((pte(x) - F.linear(x, w_sw)).abs().max().item())
                    self.assertEqual(diff, 0.0, f"{name} diff={diff}")
                self.assertEqual(tensor_sha256(lin.weight), sha_before)

    def test_gradient_flows_to_logits_and_never_to_weight(self) -> None:
        torch.manual_seed(1)
        lin = nn.Linear(64, 8, bias=False).to(dtype=torch.bfloat16)
        sha0 = tensor_sha256(lin.weight)
        pte = PTELinear(lin, layer_idx=0, page_bytes=64, group_size=4)
        pte.train()
        pte.tau = 0.5
        pte.gumbel_scale = 0.05
        x = torch.randn((2, 64), dtype=torch.bfloat16)
        loss = pte(x).float().pow(2).mean()
        loss.backward()
        self.assertIsNone(pte.weight.grad)
        self.assertFalse(pte.weight.requires_grad)
        self.assertGreater(float(pte.logits_l.grad.norm().item()), 0.0)
        self.assertEqual(tensor_sha256(pte.weight), sha0)

    def test_prune_to_budget_enforces_cap(self) -> None:
        lin = nn.Linear(32, 16, bias=False).to(dtype=torch.bfloat16)
        pte = PTELinear(lin, layer_idx=0, page_bytes=128, group_size=4)
        with torch.no_grad():
            pte.logits_p.zero_()
            pte.logits_p[:, 1] = 3.0  # force swap in every group (4 groups)
        kept = prune_to_budget({"0:gate_proj": pte}, budget=2)
        self.assertEqual(len(kept), 2)

    def test_lora_baseline_keeps_base_immutable(self) -> None:
        lin = nn.Linear(32, 16, bias=False).to(dtype=torch.bfloat16)
        sha0 = tensor_sha256(lin.weight)
        lm = LoRALinear(lin, rank=4, alpha=8.0)
        x = torch.randn((2, 32), dtype=torch.bfloat16)
        lm(x).float().sum().backward()
        self.assertFalse(lm.weight.requires_grad)
        self.assertEqual(tensor_sha256(lm.weight), sha0)
        self.assertEqual(lm.adapter_bytes_bf16(), (4 * 32 + 16 * 4) * 2)

    def test_datasets_and_sql_scorer(self) -> None:
        tr, ev = load_cms_datasets(ROOT / "cms_verifier")
        self.assertEqual(len(tr), 120)
        self.assertEqual(len(ev), 36)
        sql_tr, sql_ev = build_sql_json_dataset(n_train=24, n_test=12, seed=7)
        self.assertEqual(len(sql_tr), 24)
        self.assertEqual(len(sql_ev), 12)
        self.assertTrue({r["table"] for r in sql_tr}.isdisjoint({r["table"] for r in sql_ev}))
        sc = score_sql_json_predictions([r["target_json"] for r in sql_ev], sql_ev)
        self.assertEqual(sc["exact_match_rate"], 1.0)
        self.assertEqual(sc["json_validity_rate"], 1.0)

    def test_dry_run_cpu_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dry.json"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "colab" / "run_pte_flavors.py"), "--dry-run-cpu", "--output", str(out)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "dry_run_cpu_ok")


    def test_extract_receipt_blocks_path_traversal(self) -> None:
        import json, shutil, subprocess, sys, tempfile
        from pathlib import Path
        orig_script = Path(__file__).resolve().parent.parent / "scripts" / "extract_receipt.py"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_root = td_path / "repo"
            (fake_root / "scripts").mkdir(parents=True)
            copied_script = fake_root / "scripts" / "extract_receipt.py"
            shutil.copy2(orig_script, copied_script)
            abs_target = td_path / "abs_evil.pte"
            rel_target = td_path / "rel_evil.pte"
            for bad_name in ("../../rel_evil.pte", str(abs_target), "sub/evil.pte"):
                payload = json.dumps({"adapters_b64": {bad_name: "AA=="}})
                nb = {"cells": [{"outputs": [{"output_type": "stream", "text": [
                    "=== PTE_FLAVORS_RECEIPT_JSON_START ===\n",
                    payload + "\n",
                    "=== PTE_FLAVORS_RECEIPT_JSON_END ===\n",
                ]}]}]}
                nb_path = td_path / "bad.ipynb"
                nb_path.write_text(json.dumps(nb), encoding="utf-8")
                res = subprocess.run([sys.executable, str(copied_script), "--ipynb", str(nb_path)], capture_output=True, text=True)
                self.assertNotEqual(res.returncode, 0, f"Expected traversal rejection for {bad_name}")
                self.assertFalse(rel_target.exists(), f"Traversal escaped to {rel_target}")
                self.assertFalse(abs_target.exists(), f"Absolute path wrote {abs_target}")


if __name__ == "__main__":
    unittest.main()
