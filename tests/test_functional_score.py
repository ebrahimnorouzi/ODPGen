"""Tests for scripts/functional_score.py (Table 5): the scoring formula and the CQ
verification rate computed from the per-CQ GPT-4o-mini verdicts in
eval/cq_verification/cq_alt_results.json."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "functional_score.py"

spec = importlib.util.spec_from_file_location("functional_score", SCRIPT)
fs = importlib.util.module_from_spec(spec)
sys.modules["functional_score"] = fs
spec.loader.exec_module(fs)

GEMINI = ("gemini-3.1-pro-preview", "scenario-cq-reasoning")
LLAMA70B = ("meta-llama_Llama-2-70b-chat-hf", "cq-only")
GPT = ("gpt-5.4", "scenario-cq-constraints")
LLAMA8B = ("meta-llama_Llama-3.1-8B-Instruct", "scenario-cq")
# Table 5 as published: (CQ verification rate, functional score).
PUBLISHED = {GEMINI: (0.935, 0.854), LLAMA70B: (0.916, 0.819), GPT: (0.738, 0.800), LLAMA8B: (0.750, 0.663)}


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def entry(odp_id: str, statuses: list[str], model: str = "m", config: str = "c") -> dict:
    return {"model": model, "config": config, "odp_id": odp_id,
            "details": {"yesno": [{"status": s} for s in statuses]}}


@pytest.fixture(scope="module")
def committed_rates():
    return fs.cq_verification_rates()


def test_score_formula_on_known_inputs():
    assert fs.score(0, 0, 1.0) == pytest.approx((0.0, 1.0, 1.0))
    # 1 unsupported + 2 scenario-justified elements: penalty 1.6, manual 1 / 1.8
    penalty, manual, functional = fs.score(3, 1, 0.5)
    assert penalty == pytest.approx(1.6)
    assert manual == pytest.approx(1 / 1.8)
    assert functional == pytest.approx(0.5 / 1.8 + 0.25)


def test_rate_is_mean_of_per_output_shares(tmp_path):
    verdicts = write_json(tmp_path / "v.json", [entry("a", ["pass", "fail"]),
                                                entry("b", ["pass", "pass", "pass"]),
                                                entry("c", [])])  # no verdicts: not in the mean
    scenarios = write_json(tmp_path / "s.json", [])
    r = fs.cq_verification_rates(verdicts, records=None, scenarios=scenarios)[("m", "c")]
    assert r["rate"] == pytest.approx(0.75)  # (1/2 + 3/3) / 2, not 4/5
    assert (r["n_items"], r["n_cqs"], r["n_yes"], r["n_scenario_cqs"]) == (2, 5, 4, None)


def test_judged_cqs_are_matched_against_scenario_cqs(tmp_path):
    verdicts = write_json(tmp_path / "v.json", [entry("x", ["pass", "pass"])])
    write_json(tmp_path / "rec" / "m" / "c" / "x.json", {"cqs": ["Who owns it.?", "Use clear names.?"]})
    scenarios = write_json(tmp_path / "s.json", [{"scenario_id": "x", "cq_list": ["Who owns it."]}])
    r = fs.cq_verification_rates(verdicts, records=tmp_path / "rec", scenarios=scenarios)[("m", "c")]
    assert r["n_scenario_cqs"] == 1


def test_stored_output_rates_follow_from_verdicts():
    for e in json.loads(fs.CQ_VERDICTS.read_text(encoding="utf-8")):
        v = e["details"]["yesno"]
        if v:
            assert e["yesno_rate"] == round(sum(x["status"] == "pass" for x in v) / len(v), 3)
            assert all(x["status"] == ("pass" if x["answer"] == "Yes" else "fail") for x in v)


def test_committed_verdict_counts(committed_rates):
    counts = {k: (r["n_items"], r["n_cqs"], r["n_yes"]) for k, r in committed_rates.items() if k in PUBLISHED}
    assert counts == {GEMINI: (14, 175, 135), LLAMA70B: (12, 72, 66), GPT: (14, 84, 62), LLAMA8B: (12, 84, 63)}


def test_rates_against_table5(committed_rates):
    for key, (published, _) in PUBLISHED.items():
        rate = committed_rates[key]["rate"]
        if key == LLAMA70B:
            # 66/72 over 12 outputs gives 0.9167. The published 0.916 averaged the
            # per-output rates after rounding them to 3 decimals (mean 0.9165).
            assert round(rate, 3) == 0.917
            stored = [e["yesno_rate"] for e in json.loads(fs.CQ_VERDICTS.read_text(encoding="utf-8"))
                      if (e["model"], e["config"]) == key]
            assert sum(stored) / len(stored) == pytest.approx(0.9165)
        else:
            assert rate == pytest.approx(published, abs=5e-4)


def test_only_gemini_was_judged_on_scenario_cqs(committed_rates):
    judged = {k: (committed_rates[k]["n_scenario_cqs"], committed_rates[k]["n_cqs"]) for k in PUBLISHED}
    assert judged == {GEMINI: (175, 175), LLAMA70B: (0, 72), GPT: (0, 84), LLAMA8B: (0, 84)}


def test_paper_table_matches_committed_csv_and_formula(committed_rates):
    _, ranking = fs.recompute(fs.load(REPO / "eval" / fs.DETAIL))
    table = {(r["model"], r["config"]): r for r in fs.paper_table(ranking, committed_rates)}
    assert {k: table[k]["functional_score"] for k in PUBLISHED} == {
        GEMINI: 0.855, LLAMA70B: 0.820, GPT: 0.800, LLAMA8B: 0.663}
    for key, (rate, functional) in PUBLISHED.items():
        # With the published (3-decimal) rate, the same formula gives the published score.
        assert round(0.5 * table[key]["mean_manual_score"] + 0.5 * rate, 3) == functional
    with (REPO / "eval" / "functional_scores_paper.csv").open(encoding="utf-8", newline="") as f:
        committed = list(csv.DictReader(f))
    assert committed == [{k: str(v) for k, v in r.items()} for r in fs.paper_table(ranking, committed_rates)]
