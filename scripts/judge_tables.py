#!/usr/bin/env python3
"""Judge scores by LLM and by prompting configuration: Tables 6 and 7 of the paper.

Reads the GPT-4o judge scores, one row per judged output, of the core dataset
(``eval_judge_results/gpt-4o/single_summary.csv``, ``--core``) and of the
WOP 2026 dataset (``eval_judge_results_wop2026/gpt-4o/single_summary.csv``,
``--wop2026``), as written by ``eval_judge/run_evaluation.py``, and prints for
both datasets:

    Table 6  per generating LLM, the mean (sample SD, n - 1 in the denominator)
             of the five judge scores: syntactic correctness, semantic accuracy,
             logical consistency, functional adequacy and overall; n = 65 judged
             outputs per LLM on the core dataset (5 configurations x 13 items)
             and 40 on the WOP 2026 dataset (5 x 8); LLMs by overall score,
             highest first
    Table 7  per prompting configuration, the mean syntactic, semantic,
             functional and overall score (the paper leaves out logical
             consistency here) over the four LLMs and all items: n = 52 per row
             on the core dataset (4 x 13) and 32 on the WOP 2026 dataset (4 x 8).
             Every LLM has one judged output per configuration and item, so this
             pooled mean is also the mean of the four LLMs' means

BLOOMZ-7B1, judged on the core dataset only, is left out of both tables, as in
the paper: it produces no Turtle. GPT-5.4 has no rows because it was not judged:
the judge, GPT-4o, belongs to the same model family. The Added guidance, Scen.
and CQs columns of Table 7 describe the prompt templates in ``prompts/``; they
are not computed.

Judge scores are integers from 1 to 10; the judge pipeline records 0 when it
gets no usable reply. No output of the four reported LLMs has a 0, and the
script stops if it meets one. Means and variances are computed as exact
fractions and rounded half up to two decimals without binary floating point,
as in the paper (6.225 -> 6.23). ``python -m eval_judge.aggregate_results``
writes ``aggregated/by_model.csv`` and ``by_config.csv`` per dataset with
round() on floats, which gives 6.22, 5.62 and 4.47 for three WOP 2026 cells of
Table 6 (6.23, 5.63 and 4.48 in the paper). Its rows include BLOOMZ-7B1, so its
core-dataset ``by_config.csv`` averages over five LLMs (n = 65) and differs
from Table 7.

    python3 scripts/judge_tables.py
    python3 scripts/judge_tables.py --csv DIR    # also writes DIR/judge_by_model.csv and DIR/judge_by_config.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "eval_judge_results" / "gpt-4o" / "single_summary.csv"
WOP2026 = REPO / "eval_judge_results_wop2026" / "gpt-4o" / "single_summary.csv"

# Score columns of single_summary.csv -> short names (used in the CSV columns).
SCORES = {
    "syntactic_correctness_score": "syntactic",
    "semantic_accuracy_score": "semantic",
    "logical_consistency_score": "logical",
    "functional_adequacy_score": "functional",
    "overall_score": "overall",
}
# Column headings of the two tables; Table 7 has no logical-consistency column.
TABLE6_SCORES = {"syntactic": "Syntactic", "semantic": "Semantic", "logical": "Logical",
                 "functional": "Functional", "overall": "Overall"}
TABLE7_SCORES = {"syntactic": "Syn.", "semantic": "Sem.", "functional": "Func.",
                 "overall": "Overall"}

# Model names of eval_judge_results*/ -> names in the paper.
LLM_NAMES = {
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "mistralai_Mistral-7B-Instruct-v0.3": "Mistral-7B",
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-2-70b-chat-hf": "Llama-2-70B",
    "bigscience_bloomz-7b1": "BLOOMZ-7B1",
}
# Judged, but left out of Tables 6 and 7: BLOOMZ-7B1 produces no Turtle.
EXCLUDED = {"bigscience_bloomz-7b1"}

# Prompting configurations in the order of Table 7, with what each prompt
# template in prompts/ supplies: added guidance ("" = none), scenario, CQs.
CONFIGS = {
    "cq-only": ("", "no", "yes"),
    "scenario-cq": ("", "yes", "yes"),
    "scenario-cq-reasoning": ("reasoning steps", "yes", "yes"),
    "scenario-cq-constraints": ("constraints, self-check", "yes", "yes"),
    "scenario-only": ("", "yes", "no"),
}


def load(path: Path) -> list[dict]:
    """All judged outputs of a single_summary.csv: model, config, item, judge, scores as int.

    Stops on a model not in LLM_NAMES, on an output judged twice and, for an
    LLM that enters the tables, on a score outside 1-10.
    """
    if not path.is_file():
        sys.exit(f"no such file: {path}")
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            key = (r["model"], r["config"], r["scenario_id"])
            where = f"{path}, line {reader.line_num} ({' / '.join(key)})"
            if key[0] not in LLM_NAMES:
                sys.exit(f"{where}: model not in the paper's tables "
                         f"({', '.join(LLM_NAMES)})")
            if key in seen:
                sys.exit(f"{where}: output judged twice")
            seen.add(key)
            rec = {"model": key[0], "config": key[1], "item": key[2],
                   "judge": r.get("judge_model", "")}
            for col, name in SCORES.items():
                try:
                    rec[name] = int(r[col])
                except ValueError:
                    sys.exit(f"{where}: {col} = {r[col]!r} is not an integer score")
                if key[0] not in EXCLUDED and not 1 <= rec[name] <= 10:
                    sys.exit(f"{where}: {col} = {rec[name]}; judge scores run from 1 to 10 "
                             "(0 = no usable judge reply)")
            rows.append(rec)
    return rows


def mean_var(values: list[int]) -> tuple[Fraction, Fraction | None]:
    """Exact mean and sample variance (n - 1 in the denominator; None for n = 1)."""
    n, s, ss = len(values), sum(values), sum(v * v for v in values)
    return Fraction(s, n), (Fraction(n * ss - s * s, n * (n - 1)) if n > 1 else None)


def half_up(x: Fraction, places: int = 2) -> Decimal:
    """x >= 0 rounded half up to `places` decimals, exactly: 6.225 -> 6.23."""
    scale = 10 ** places
    return Decimal(math.floor(x * scale + Fraction(1, 2))).scaleb(-places)


def sqrt_half_up(x: Fraction, places: int = 2) -> Decimal:
    """sqrt(x), x >= 0, rounded half up to `places` decimals, exactly.

    floor(scale * sqrt(x) + 1/2) = (floor(2 * scale * sqrt(x)) + 1) // 2, and
    floor(2 * scale * sqrt(x)) = isqrt(floor(4 * scale**2 * x)): integers only.
    """
    scale = 10 ** places
    return Decimal((math.isqrt(math.floor(4 * scale * scale * x)) + 1) // 2).scaleb(-places)


def groups(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def table6(rows: list[dict]) -> list[dict]:
    """Table 6, one dataset: per LLM, n and the mean and SD of every judge score."""
    by_model = groups(rows, "model")

    def order(model: str) -> tuple:  # exact overall mean, highest first; then name
        rs = by_model[model]
        return -Fraction(sum(r["overall"] for r in rs), len(rs)), LLM_NAMES.get(model, model)

    table = []
    for model in sorted(by_model, key=order):
        rs = by_model[model]
        rec = {"model": model, "llm": LLM_NAMES.get(model, model), "n": len(rs)}
        for name in TABLE6_SCORES:
            mean, var = mean_var([r[name] for r in rs])
            rec[f"{name}_mean"] = half_up(mean)
            rec[f"{name}_sd"] = None if var is None else sqrt_half_up(var)
        table.append(rec)
    return table


def table7(rows: list[dict]) -> list[dict]:
    """Table 7, one dataset: per configuration, n and the mean of the judge scores shown."""
    by_config = groups(rows, "config")
    # The configurations of the paper in its order, then any other alphabetically.
    order = [c for c in CONFIGS if c in by_config] + sorted(set(by_config) - set(CONFIGS))
    table = []
    for config in order:
        rs = by_config[config]
        guidance, scenario, cqs = CONFIGS.get(config, ("?", "?", "?"))
        rec = {"config": config, "added_guidance": guidance, "scenario": scenario, "cqs": cqs,
               "n": len(rs)}
        for name in TABLE7_SCORES:
            rec[f"{name}_mean"] = half_up(mean_var([r[name] for r in rs])[0])
        table.append(rec)
    return table


def n_label(table: list[dict], unit: str) -> str:
    ns = sorted({rec["n"] for rec in table})
    return f"n={ns[0]} per {unit}" if len(ns) == 1 else f"n={ns[0]} to {ns[-1]} per {unit}"


def render(header: list[str], blocks: list[tuple[str, list[list[str]]]], left: int) -> list[str]:
    """Plain-text table: the first `left` columns flush left, the others flush right."""
    widths = [max(len(r[i]) for r in [header] + [r for _, rs in blocks for r in rs])
              for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) if i < left else c.rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths))).rstrip()

    lines = [line(header)]
    for title, rs in blocks:
        lines.append(title)
        lines.extend(line(r) for r in rs)
    return lines


def show(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def write_csv(path: Path, table: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"written: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", type=Path, default=CORE,
                    help="single_summary.csv of the core dataset (default: %(default)s)")
    ap.add_argument("--wop2026", type=Path, default=WOP2026,
                    help="single_summary.csv of the WOP 2026 dataset (default: %(default)s)")
    ap.add_argument("--csv", type=Path, default=None, metavar="DIR",
                    help="also write judge_by_model.csv (Table 6) and judge_by_config.csv "
                         "(Table 7), both datasets, to DIR")
    args = ap.parse_args()

    # (key in the CSV files, heading in the tables, name in a sentence, input file)
    datasets = [("core", "Core dataset", "core dataset", args.core),
                ("wop2026", "WOP 2026 dataset", "WOP 2026 dataset", args.wop2026)]
    t6: dict[str, list[dict]] = {}
    t7: dict[str, list[dict]] = {}
    left_out = []
    for key, heading, name, path in datasets:
        rows = load(path)
        kept = [r for r in rows if r["model"] not in EXCLUDED]
        if not kept:
            sys.exit(f"{path}: no judged outputs of the LLMs that enter the tables")
        judges = ", ".join(sorted({r["judge"] for r in rows}))
        print(f"{heading}: {show(path)} ({len(rows)} judged outputs, judge {judges})")
        for model, n in sorted(Counter(r["model"] for r in rows if r["model"] in EXCLUDED).items()):
            left_out.append(f"{LLM_NAMES.get(model, model)} ({n} judged outputs of the {name})")
        t6[key], t7[key] = table6(kept), table7(kept)

    print("\nTable 6. Judge scores by generating LLM on a 1-10 scale, mean (SD)\n")
    blocks = []
    for key, heading, _, _ in datasets:
        lines = []
        for rec in t6[key]:
            cells = [rec["llm"]]
            for s in TABLE6_SCORES:
                sd = rec[f"{s}_sd"]
                cells.append(f"{rec[f'{s}_mean']} ({'-' if sd is None else sd})")
            lines.append(cells)
        blocks.append((f"{heading} ({n_label(t6[key], 'LLM')})", lines))
    print("\n".join(render(["LLM"] + list(TABLE6_SCORES.values()), blocks, left=1)))

    print("\nTable 7. Judge scores by prompting configuration, with the inputs that each "
          "configuration supplies\n")
    blocks = []
    for key, heading, _, _ in datasets:
        lines = []
        for rec in t7[key]:
            # As in the paper: "---" for no added guidance, an empty cell for an input not supplied.
            cells = [rec["config"], rec["added_guidance"] or "---",
                     "" if rec["scenario"] == "no" else rec["scenario"],
                     "" if rec["cqs"] == "no" else rec["cqs"]]
            lines.append(cells + [str(rec[f"{s}_mean"]) for s in TABLE7_SCORES])
        blocks.append((f"{heading} ({n_label(t7[key], 'row')})", lines))
    print("\n".join(render(["Configuration", "Added guidance", "Scen.", "CQs"]
                           + list(TABLE7_SCORES.values()), blocks, left=4)))

    if left_out:
        print("\nLeft out of both tables: " + "; ".join(left_out) + ".")

    if args.csv:
        print()
        write_csv(args.csv / "judge_by_model.csv",
                  [{"dataset": key, **rec} for key, *_ in datasets for rec in t6[key]])
        write_csv(args.csv / "judge_by_config.csv",
                  [{"dataset": key, **rec} for key, *_ in datasets for rec in t7[key]])


if __name__ == "__main__":
    main()
