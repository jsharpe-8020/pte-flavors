#!/usr/bin/env python3
"""Extract results/pte_flavors_a100_receipts.json and adapters/*.pte from a finished Colab .ipynb."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "=== PTE_FLAVORS_RECEIPT_JSON_START ==="
END = "=== PTE_FLAVORS_RECEIPT_JSON_END ==="


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipynb", type=Path, required=True)
    args = ap.parse_args()

    nb = json.loads(args.ipynb.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                txt = out.get("text", [])
                chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
    full_log = "".join(chunks)
    if START not in full_log or END not in full_log:
        raise SystemExit(f"Receipt markers not found in {args.ipynb} (log len={len(full_log)})")

    i0 = full_log.index(START) + len(START)
    i1 = full_log.index(END, i0)
    raw_json = full_log[i0:i1].strip()
    data = json.loads(raw_json)

    adapters_dir = (ROOT / "adapters").resolve()
    adapters_dir.mkdir(parents=True, exist_ok=True)
    b64_map = data.pop("adapters_b64", {})
    decoded = []
    for name, b64 in sorted(b64_map.items()):
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or name in (".", "..")
            or Path(name).name != name
        ):
            raise SystemExit(f"Refusing unsafe adapter filename in receipt: {name!r}")
        p = (adapters_dir / name).resolve()
        if not p.is_relative_to(adapters_dir):
            raise SystemExit(f"Refusing adapter path outside adapters/: {name!r}")
        raw = base64.b64decode(b64)
        p.write_bytes(raw)
        decoded.append(f"{name} ({len(raw):,} B)")

    out_json = ROOT / "results" / "pte_flavors_a100_receipts.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    log_path = ROOT / "dist" / "pte_flavors_run_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(full_log, encoding="utf-8")
    print(json.dumps({"receipt": str(out_json), "log": str(log_path), "adapters": decoded}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
