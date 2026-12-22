"""Datasets, prompt renderers, and scorers for pte-flavors (CMS Medicare JSON + SQL-in-JSON + general PPL)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CMS_SYSTEM_PROMPT = (
    "You are a Medicare coverage-policy specialist. Given a CMS Local Coverage "
    "Determination (LCD) excerpt, its linked Billing & Coding Articles, and its latest revision history, "
    "output ONLY a single valid JSON object with exact keys: "
    '"lcd_id", "linked_article_ids", "added_icd10", "removed_icd10", '
    '"clinical_criteria_changes", "negated_exclusions", "change_category". '
    "Put up to 4 concise standing clinical eligibility criteria/thresholds in clinical_criteria_changes, "
    "up to 4 explicit coverage exclusions with preserved negative polarity in negated_exclusions, "
    "only ICD-10-CM codes explicitly named as added or removed in the latest revision in added_icd10/removed_icd10, "
    "and classify the latest revision into change_category: code_table_only, prose_clinical, both, or admin_only. "
    "Never include extra keys, markdown fences, or prose outside the JSON object."
)


def format_cms_prompt(row: Mapping[str, Any]) -> str:
    lcd_id = str(row.get("lcd_id") or "").strip()
    title = str(row.get("title") or "Untitled CMS LCD").strip()
    articles = row.get("linked_article_ids") or []
    article_hint = ", ".join(articles) if articles else "None"
    revs = str(row.get("latest_revisions_text") or "").strip()[:1400]
    ind = str(row.get("indication_prose") or "").strip()[:2400]
    return (
        f"LCD ID: {lcd_id}\n"
        f"Title: {title}\n"
        f"Linked Billing & Coding Articles: {article_hint}\n\n"
        f"Latest Revision History:\n{revs}\n\n"
        f"Coverage Indications, Limitations, and/or Medical Necessity:\n{ind}\n\n"
        "Return only the JSON object."
    )


def render_chat_prompt(tokenizer: Any, user_prompt: str, assistant_json: Optional[str] = None, system_prompt: str = CMS_SYSTEM_PROMPT) -> str:
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    kwargs: Dict[str, Any] = {"tokenize": False}
    if assistant_json is not None:
        msgs.append({"role": "assistant", "content": assistant_json})
        kwargs["add_generation_prompt"] = False
    else:
        kwargs["add_generation_prompt"] = True
    try:
        return tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, **kwargs)


def load_cms_datasets(verifier_dir: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Return `(train_rows_120, gold_eval_rows_36)` formatted for chat SFT / eval."""

    def _load(p: Path) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            gt = raw.get("ground_truth")
            out.append(
                {
                    "lcd_id": str(raw["lcd_id"]),
                    "user_prompt": format_cms_prompt(raw),
                    "target_json": json.dumps(gt, ensure_ascii=False) if gt is not None else "",
                }
            )
        return out

    return _load(verifier_dir / "train_teacher_120.jsonl"), _load(verifier_dir / "gold_eval_36.jsonl")


SQL_SYSTEM_PROMPT = (
    "You convert natural-language analytics questions into a single strict JSON object. "
    'Output ONLY JSON with exact keys: "mode", "table", "sql", "read_only". '
    '"mode" must be "SQL", "read_only" must be true, and "sql" must be a valid read-only SELECT statement.'
)

_TRAIN_TABLES = [
    ("orders", "customer_id", "amount_usd", "region", "WEST"),
    ("sessions", "user_id", "duration_sec", "device", "mobile"),
    ("claims", "provider_id", "paid_usd", "payer", "MEDICARE"),
    ("tickets", "agent_id", "handle_min", "queue", "billing"),
    ("events", "account_id", "latency_ms", "cluster", "us-west"),
    ("payments", "merchant_id", "fee_usd", "tier", "enterprise"),
    ("alerts", "service_id", "severity_num", "env", "prod"),
    ("visits", "clinic_id", "wait_min", "specialty", "cardio"),
]

_TEST_TABLES = [
    ("invoices", "plan", "total_due", "status", "OPEN"),
    ("shipments", "carrier", "weight_kg", "hub", "AMS"),
    ("encounters", "department", "los_hours", "wing", "NORTH"),
    ("bookings", "channel", "price_usd", "season", "PEAK"),
]


def _make_sql_items(tables: Sequence[Tuple[str, str, str, str, str]], count: int, rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    templates = [
        ("avg_top", "Find average {val} grouped by {grp} in {tbl}, returning the top {lim}.",
         "SELECT {grp}, AVG({val}) AS avg_{val} FROM {tbl} GROUP BY {grp} ORDER BY avg_{val} DESC LIMIT {lim};"),
        ("sum_eq", "Compute total {val} per {grp} in {tbl} where {flt} = '{fval}'.",
         "SELECT {grp}, SUM({val}) AS total_{val} FROM {tbl} WHERE {flt} = '{fval}' GROUP BY {grp};"),
        ("cnt_eq", "Count rows per {grp} in {tbl} for {flt} = '{fval}', top {lim}.",
         "SELECT {grp}, COUNT(*) AS row_count FROM {tbl} WHERE {flt} = '{fval}' GROUP BY {grp} ORDER BY row_count DESC LIMIT {lim};"),
    ]
    for i in range(count):
        tbl, grp, val, flt, fval = tables[i % len(tables)]
        kind, p_tpl, s_tpl = templates[(i // len(tables)) % len(templates)]
        lim = rng.choice([5, 10, 15, 20])
        prompt = p_tpl.format(tbl=tbl, grp=grp, val=val, flt=flt, fval=fval, lim=lim)
        sql = s_tpl.format(tbl=tbl, grp=grp, val=val, flt=flt, fval=fval, lim=lim)
        gt = {"mode": "SQL", "table": tbl, "sql": sql, "read_only": True}
        items.append({"id": f"{kind}_{i}", "table": tbl, "user_prompt": prompt, "target_json": json.dumps(gt)})
    return items


def build_sql_json_dataset(n_train: int = 120, n_test: int = 32, seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    return _make_sql_items(_TRAIN_TABLES, n_train, rng), _make_sql_items(_TEST_TABLES, n_test, rng)


def score_sql_json_predictions(preds: Sequence[str], targets: Sequence[Mapping[str, str]]) -> Dict[str, float]:
    n = max(1, len(targets))
    valid_json = 0
    schema_ok = 0
    exact_match = 0
    for pred_raw, tgt in zip(preds, targets):
        text = str(pred_raw or "").strip()
        obj = None
        try:
            obj = json.loads(text)
        except Exception:
            first = text.splitlines()[0].strip() if text else ""
            try:
                obj = json.loads(first)
            except Exception:
                continue
        if isinstance(obj, dict):
            valid_json += 1
        gt = json.loads(tgt["target_json"])
        if (
            isinstance(obj, dict)
            and set(obj.keys()) == {"mode", "table", "sql", "read_only"}
            and obj.get("mode") == "SQL"
            and obj.get("read_only") is True
            and obj.get("table") == gt.get("table")
            and isinstance(obj.get("sql"), str)
            and obj["sql"].strip().upper().startswith("SELECT ")
        ):
            schema_ok += 1
        if isinstance(obj, dict) and obj == gt:
            exact_match += 1
    return {
        "count": len(targets),
        "json_validity_rate": round(valid_json / n, 4),
        "schema_ok_rate": round(schema_ok / n, 4),
        "exact_match_rate": round(exact_match / n, 4),
    }


GENERAL_CALIB_PASSAGES: List[str] = [
    "Photosynthesis converts light energy into chemical energy inside chloroplasts, producing glucose and oxygen from carbon dioxide and water.",
    "HTTP/2 multiplexes multiple streams over a single TCP connection using binary framing, eliminating head-of-line blocking at the application layer.",
    "The Panama Canal uses a series of locks to raise ships twenty-six meters above sea level to Gatun Lake before lowering them to the opposite ocean.",
    "Double-entry bookkeeping records every financial transaction as equal debits and credits across asset, liability, equity, revenue, and expense accounts.",
    "Glacial moraines form along the margins and terminus of moving ice sheets, depositing unsorted clay, gravel, and boulders as the climate warms.",
    "A hash table provides amortized constant-time lookups by mapping arbitrary keys to array slots through a deterministic digest and collision policy.",
    "Sourdough fermentation relies on wild yeasts for leavening and lactic acid bacteria to lower dough pH, extending shelf life and deepening crust aroma.",
    "Plate tectonics explains mountain building, earthquakes, and volcanic arcs through the slow convection-driven motion of rigid lithospheric slabs.",
    "Public-key cryptography separates encryption and decryption keys using computationally hard problems such as integer factorization or elliptic curves.",
    "Bivalve mollusks filter suspended plankton through gills lined with cilia, playing an important role in clearing coastal estuaries and cycling nutrients.",
    "Aircraft wings generate lift primarily by deflecting incoming airflow downward, creating lower pressure above the cambered upper surface.",
    "Compounding interest grows a principal exponentially when earned returns are reinvested during each period rather than paid out as simple cash flows.",
    "Roman concrete combined volcanic ash with slaked lime and seawater, triggering crystalline mineral growth that helped harbors survive two millennia.",
    "Sorting algorithms like mergesort achieve guaranteed O(n log n) worst-case runtime by dividing arrays recursively and merging ordered sublists.",
    "Circadian rhythms align hormone release, body temperature, and sleep architecture with the roughly twenty-four-hour solar light-dark cycle.",
    "Barometric pressure drops ahead of approaching extratropical cyclones as warm moist air rises and condenses into widespread cloud decks.",
]

GENERAL_EVAL_PASSAGES: List[str] = [
    "Virtual memory allows operating systems to map non-contiguous physical frames into each process's linear address space via multi-level page tables.",
    "Coral reefs support roughly a quarter of all marine species despite covering less than one percent of the ocean floor, buffering coastlines from storms.",
    "The Fourier transform decomposes time-domain signals into constituent sine and cosine frequencies, underpinning audio compression and radar imaging.",
    "Renaissance perspective painting introduced vanishing points and horizon lines so flat wooden panels could convey mathematically consistent depth.",
    "Kidney nephrons filter blood plasma through the glomerulus and selectively reabsorb water, glucose, and electrolytes along convoluted tubules.",
    "B-trees keep database indexes balanced across disk blocks with high fanout, bounding point lookups and range scans to a handful of I/O reads.",
    "Suspension bridges transfer deck loads through vertical hanger cables up to main parabolic cables anchored into bedrock at each abutment.",
    "Enzyme catalysts lower the activation energy barrier of biochemical reactions without being consumed, dramatically accelerating cellular metabolism.",
    "Trade winds blow steadily toward the equator from subtropical high-pressure belts, deflecting westward because of Earth's Coriolis acceleration.",
    "Standardized shipping containers cut maritime loading costs by orders of magnitude in the twentieth century by enabling seamless rail-to-ship transfers.",
    "Write-ahead logging guarantees database durability after crashes by flushing sequential mutation records to disk before updating in-place data pages.",
    "Honeybees communicate the direction and distance of nectar patches through a figure-eight waggle dance oriented relative to the sun's azimuth.",
    "Solar photovoltaic cells separate electron-hole pairs across a doped silicon p-n junction when incident photons exceed the material's bandgap energy.",
    "Acoustic guitars amplify string vibrations through a thin spruce soundboard coupled to the resonant air cavity inside the hollow wooden body.",
    "Immunoglobulins recognize specific antigens via hypervariable complementarity-determining regions at the tips of their Y-shaped protein arms.",
    "Tidal forces arise from the gravitational gradient across a body's diameter, producing two opposite ocean bulges along the Earth-Moon axis.",
]
