#!/usr/bin/env python3
"""Recompute the functional-evaluation scores (paper, Sec. 3.4 and Table 5).

eval/functional_eval_detail.csv and eval/functional_eval_ranking.csv had no
producer in the repository. This script is that producer.

Per ODP (one row per id / model / config):

    numb                 superfluous elements (manual annotation, see
                         eval_results/odp_eval/bigscience_bloomz-7b1/manualeval.csv)
    numbnoscen           ... of which not justified by the scenario
    cq_pass_rate         CQ verification rate in [0, 1]

    superfluous_penalty = 1.0 * numbnoscen + 0.3 * (numb - numbnoscen)
    manual_score        = 1 / (1 + 0.5 * superfluous_penalty)
    functional_score    = 0.5 * manual_score + 0.5 * cq_pass_rate

The ranking averages these per (model, config).

Unparseable outputs (paper, Sec. 3.4, rule adopted on 21 December 2026): an
output that does not parse to a non-empty graph receives manual_score = 0, just
as it counts as 0 in the consistency score of the structural evaluation. Parse
status is read from the structural records eval_results/odp_eval/<model>/<config>/<id>.json.
The rule applies to the ranking (the mean manual score per model and
configuration); the per-ODP detail CSV keeps the manual score derived from the
annotations, so that --compare still checks the committed files. Pass
--no-unparseable-rule to reproduce the committed ranking, which predates the rule.

The cq_pass_rate column of the detail CSV is an offline SPARQL check, not the CQ
verification rate of the paper. The paper's rate is the share of CQs that
GPT-4o-mini labelled Yes; --paper uses those four rates (the labels behind them
are not in the repository) and prints Table 5 of the paper.

Usage:
    python3 scripts/functional_score.py --paper              # Table 5 of the paper
    python3 scripts/functional_score.py --paper --paper-csv eval/functional_scores_paper.csv
    python3 scripts/functional_score.py --compare --no-unparseable-rule   # check the committed CSVs
    python3 scripts/functional_score.py --out eval           # rewrite them
    python3 scripts/functional_score.py --cq-rate llama70b=0.916 --cq-rate gemini=0.935 ...
        # model-level score with an externally measured CQ verification rate
        # (e.g. the Yes/No labels of the LLM-based CQ verification)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DETAIL = "functional_eval_detail.csv"
RANKING = "functional_eval_ranking.csv"
RECORDS = REPO / "eval_results" / "odp_eval"
W_UNSUPPORTED, W_SCENARIO_JUSTIFIED, SCALE = 1.0, 0.3, 0.5

# Short names of the detail CSV -> directory names of the structural records.
MODEL_DIRS = {"gemini": "gemini-3.1-pro-preview", "gpt": "gpt-5.4",
              "llama8b": "meta-llama_Llama-3.1-8B-Instruct", "llama70b": "meta-llama_Llama-2-70b-chat-hf"}
CONFIG_DIRS = {"scenario cq reasoning": "scenario-cq-reasoning", "scenario cq constraints": "scenario-cq-constraints",
               "scenario cq": "scenario-cq", "cq": "cq-only"}
# The detail CSV calls the Cultural Heritage Survey item 2025-155-01; its outputs are 2026-155-01.
ID_ALIASES = {"2025-155-01": "2026-155-01"}
# CQ verification rates of the paper (share of CQs labelled Yes by GPT-4o-mini, Table 5).
PAPER_CQ_RATES = {"gemini": 0.935, "gpt": 0.738, "llama8b": 0.750, "llama70b": 0.916}


def parsed(model: str, config: str, id_: str, records: Path = RECORDS) -> bool:
    """True if the structural record shows a parse to a non-empty graph."""
    rid = ID_ALIASES.get(id_, id_)
    p = records / MODEL_DIRS.get(model, model) / CONFIG_DIRS.get(config, config) / f"{rid}.json"
    if not p.exists():
        raise FileNotFoundError(f"no structural record for {model} / {config} / {id_}: {p}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    om = rec.get("ontometrics") or {}
    return not ("error" in rec or not om or "error" in om) and (om.get("triples_count") or 0) > 0


def score(numb: float, numbnoscen: float, cq_rate: float) -> tuple[float, float, float]:
    penalty = W_UNSUPPORTED * numbnoscen + W_SCENARIO_JUSTIFIED * (numb - numbnoscen)
    manual = 1.0 / (1.0 + SCALE * penalty)
    return penalty, manual, 0.5 * manual + 0.5 * cq_rate


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def recompute(rows: list[dict], unparseable_rule: bool = True,
              records: Path = RECORDS) -> tuple[list[dict], list[dict]]:
    detail = []
    for r in rows:
        numb, nn, cq = float(r["numb"]), float(r["numbnoscen"]), float(r["cq_pass_rate"])
        pen, man, fun = score(numb, nn, cq)
        detail.append({"id": r["id"], "model": r["model"], "config": r["config"],
                       "numb": r["numb"], "numbnoscen": r["numbnoscen"],
                       "superfluous_penalty": round(pen, 4), "manual_score": round(man, 4),
                       "cq_pass_rate": r["cq_pass_rate"], "functional_score": round(fun, 4)})
    groups = defaultdict(list)
    for r in detail:
        groups[(r["model"], r["config"])].append(r)
    ranking = []
    for (model, config), rs in groups.items():
        mean = lambda k: sum(float(x[k]) for x in rs) / len(rs)  # noqa: E731
        if unparseable_rule:
            ok = [parsed(model, config, x["id"], records) for x in rs]
            manual = [float(x["manual_score"]) if o else 0.0 for x, o in zip(rs, ok)]
            n_unparseable = ok.count(False)
        else:
            manual = [float(x["manual_score"]) for x in rs]
            n_unparseable = None
        avg_manual = sum(manual) / len(manual)
        avg_cq = mean("cq_pass_rate")
        row = {"model": model, "config": config,
               "avg_numb": round(mean("numb"), 2), "avg_numbnoscen": round(mean("numbnoscen"), 2),
               "avg_manual_score": round(avg_manual, 4),
               "avg_cq_pass_rate": round(avg_cq, 4),
               "avg_functional_score": round(0.5 * avg_manual + 0.5 * avg_cq, 4)}
        if unparseable_rule:
            row["n_items"], row["n_unparseable"] = len(rs), n_unparseable
        ranking.append(row)
    ranking.sort(key=lambda r: r["avg_functional_score"], reverse=True)
    return detail, ranking


def paper_table(ranking: list[dict]) -> list[dict]:
    """Table 5 of the paper: mean manual score (unparseable outputs = 0) combined
    with the CQ verification rate of the LLM-based CQ verification."""
    rows = []
    for r in ranking:
        rate = PAPER_CQ_RATES[r["model"]]
        rows.append({"model": MODEL_DIRS[r["model"]], "config": CONFIG_DIRS[r["config"]],
                     "n_items": r["n_items"], "n_unparseable": r["n_unparseable"],
                     "superfluous_total": round(r["avg_numb"] * r["n_items"]),
                     "unsupported_total": round(r["avg_numbnoscen"] * r["n_items"]),
                     "mean_manual_score": r["avg_manual_score"],
                     "cq_verification_rate": rate,
                     "functional_score": round(0.5 * r["avg_manual_score"] + 0.5 * rate, 3)})
    rows.sort(key=lambda r: r["functional_score"], reverse=True)
    return rows


def compare(new: list[dict], old: list[dict], keys: list[str], cols: list[str], tol: float) -> int:
    index = {tuple(r[k] for k in keys): r for r in old}
    bad = 0
    for r in new:
        o = index.get(tuple(str(r[k]) for k in keys))
        if o is None:
            print(f"  missing row {[r[k] for k in keys]}")
            bad += 1
            continue
        for c in cols:
            if abs(float(r[c]) - float(o[c])) > tol:
                print(f"  {[r[k] for k in keys]} {c}: recomputed {r[c]} vs committed {o[c]}")
                bad += 1
    return bad


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detail", type=Path, default=REPO / "eval" / DETAIL, help="input with numb, numbnoscen, cq_pass_rate")
    p.add_argument("--out", type=Path, help="directory to write the two CSVs to")
    p.add_argument("--compare", action="store_true", help="compare with the CSVs next to --detail")
    p.add_argument("--cq-rate", action="append", default=[], metavar="MODEL=RATE",
                   help="model-level CQ verification rate to combine with the mean manual score")
    p.add_argument("--records", type=Path, default=RECORDS,
                   help="structural records that give the parse status of each output (default: %(default)s)")
    p.add_argument("--no-unparseable-rule", action="store_true",
                   help="keep the annotation-based manual score of unparseable outputs (reproduces the committed ranking)")
    p.add_argument("--paper", action="store_true",
                   help="print Table 5 of the paper (unparseable outputs = 0, CQ verification rates of the paper)")
    p.add_argument("--paper-csv", type=Path, help="with --paper, also write Table 5 to this CSV")
    a = p.parse_args()

    rule = not a.no_unparseable_rule
    if a.paper and not rule:
        p.error("--paper applies the unparseable-output rule; drop --no-unparseable-rule")
    detail, ranking = recompute(load(a.detail), unparseable_rule=rule, records=a.records)
    status = 0
    if a.paper:
        table = paper_table(ranking)
        for r in table:
            print(f"{r['model']:34s} {r['config']:24s} parsed {r['n_items'] - r['n_unparseable']:2d}/{r['n_items']}"
                  f"  superfluous {r['superfluous_total']:3d} (unsupported {r['unsupported_total']:3d})"
                  f"  manual {r['mean_manual_score']:.4f}  CQ verif. {r['cq_verification_rate']:.3f}"
                  f"  functional {r['functional_score']:.3f}")
        if a.paper_csv:
            write(a.paper_csv, table)
            print(f"wrote {a.paper_csv}")
    if a.compare:
        d_bad = compare(detail, load(a.detail), ["id", "model", "config"],
                        ["superfluous_penalty", "manual_score", "functional_score"], 1e-4)
        r_bad = compare(ranking, load(a.detail.parent / RANKING), ["model", "config"],
                        ["avg_manual_score", "avg_cq_pass_rate", "avg_functional_score"], 1e-3)
        print(f"detail: {len(detail)} rows, {d_bad} mismatches; ranking: {len(ranking)} rows, {r_bad} mismatches")
        status = int(bool(d_bad or r_bad))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        write(a.out / DETAIL, detail)
        write(a.out / RANKING, ranking)
        print(f"wrote {a.out / DETAIL} and {a.out / RANKING}")
    for spec in a.cq_rate:
        model, rate = spec.split("=")
        for r in ranking:
            if r["model"] == model:
                fs = 0.5 * r["avg_manual_score"] + 0.5 * float(rate)
                print(f"{model:10s} {r['config']:26s} manual={r['avg_manual_score']:.4f} cq={float(rate):.3f} functional={fs:.3f}")
    if not (a.compare or a.out or a.cq_rate or a.paper):
        for r in ranking:
            print(r)
    return status


if __name__ == "__main__":
    sys.exit(main())
