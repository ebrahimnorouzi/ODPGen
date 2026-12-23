"""
analyze_user_eval.py — pipeline for the user-based evaluation of LLM-generated ODPs.

Reads the expert and student CSVs exported from the ODP evaluation platform
(https://github.com/ebrahimnorouzi/odp-platform), parses the pattern URL into
(model, configuration, scenario_id), assigns a track (Creativity =
Llama-3.1-8B / scenario-only, Functionality = Llama-2-70B / cq-only), computes
descriptive statistics, paired Wilcoxon signed-rank tests, Krippendorff's
alpha, adoption, time saved and per-pattern means, prints a console summary
and writes LaTeX tables and a LaTeX subsection.

Expert pool:
  default          the external experts (expert-evaluation-responses.csv),
                   the two co-authors who rated with the expert form
                   (us-responses.csv) and, where the files are present, the
                   ODP authors' ratings of one further pattern
                   (author_*-responses.csv), pooled as in an earlier version
                   of the manuscript. The ODP authors' files are not part of
                   the public release (v1.0-tgdk); without them the pool has
                   128 responses from 21 evaluators.
  --external-only  the external experts alone, the primary pool of the
                   article (76 responses from 19 experts, 38 per track).

With --external-only, the console summary adds what the article reports for
this pool beyond the default blocks: the Likert means over both tracks; two
checks of the paired track comparison (one mean difference per evaluator,
one per pattern); N, mean helpfulness, mean reusability, share of Yes
answers and mean time saved per pattern and track, with the range of mean
helpfulness in each track; Spearman's rho between a pattern's number of
competency questions (data/scenarios/pattern_scenarios.json) and its mean
helpfulness; Spearman's rho between the GPT-4o judge scores
(eval_judge_results/gpt-4o/single_summary.csv) and the mean expert ratings
of the judged (pattern, track) units, with p-values, 95% intervals and the
bound that the agreement among the experts puts on such a correlation; and
the same rho for the students' mean ratings of documentation clarity and
naming clarity (students-responses.csv). Together, the blocks hold the
numbers of Tables 8 (column "alpha, external"), 9, 10 and 12 of the article
(release v1.0-tgdk) and its adoption and time-saved figures for the external
experts.

The p-values come from scipy and match the article with scipy 1.15.3. When
stats.wilcoxon(method="auto") uses an exact p-value has changed between
scipy versions, so other versions may print slightly different Wilcoxon
p-values.

LaTeX output goes to ODPGEN_LATEX_DIR (default: odp-platform-results/latex/):
  default          sections/odp-platform-results.tex and, in tables/,
                   tab_expert_likert.tex, tab_expert_adoption.tex,
                   tab_expert_iaa.tex and tab_expert_per_pattern.tex.
  --external-only  the same four tables with the suffix _external
                   (tables/tab_expert_likert_external.tex, ...), so that the
                   default files are not overwritten. The subsection, whose
                   text describes the pooled analysis, is not written.

Usage:
    python analyze_user_eval.py
    python analyze_user_eval.py --external-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
# Generated LaTeX (tables + section text). Defaults to a folder inside the
# repository; set ODPGEN_LATEX_DIR to write straight into a paper checkout.
PAPER_DIR = Path(os.environ.get("ODPGEN_LATEX_DIR", THIS_DIR / "latex"))
PAPER_SECTIONS = PAPER_DIR / "sections"
PAPER_TABLES = PAPER_DIR / "tables"
PAPER_SECTIONS.mkdir(parents=True, exist_ok=True)
PAPER_TABLES.mkdir(parents=True, exist_ok=True)
SCENARIOS_JSON = REPO_ROOT / "data" / "scenarios" / "pattern_scenarios.json"
# GPT-4o judge scores of the core dataset (used with --external-only).
JUDGE_CSV = REPO_ROOT / "eval_judge_results" / "gpt-4o" / "single_summary.csv"
JUDGE_DIMENSIONS = (
    ("overall_score", "overall"),
    ("semantic_accuracy_score", "semantic"),
    ("functional_adequacy_score", "functional"),
)
# Items of the students' form set against the judge scores (with
# --external-only); the form has no helpfulness or reusability item.
STUDENT_JUDGE_ITEMS = (
    ("q_q_documentation_clarity", "documentation clarity"),
    ("q_q_naming_clarity", "naming clarity"),
)

EXPERT_CSV = THIS_DIR / "expert-evaluation-responses.csv"
US_CSV = THIS_DIR / "us-responses.csv"
STUDENTS_CSV = THIS_DIR / "students-responses.csv"
AUTHOR_CSVS = sorted(THIS_DIR.glob("author_*-responses.csv"))

# A submission is treated as a test/empty session if it took less than this
# many milliseconds. Only used when folding author-extra rows into the
# expert pool (see load_expert_responses).
AUTHOR_MIN_DURATION_MS = 30_000

OUT_TEX = PAPER_SECTIONS / "odp-platform-results.tex"
TAB_LIKERT = PAPER_TABLES / "tab_expert_likert.tex"
TAB_ADOPTION = PAPER_TABLES / "tab_expert_adoption.tex"
TAB_IAA = PAPER_TABLES / "tab_expert_iaa.tex"
TAB_PER_PATTERN = PAPER_TABLES / "tab_expert_per_pattern.tex"
# With --external-only the four tables are written under the same names with
# this suffix before ".tex", so the default files are not overwritten.
EXTERNAL_SUFFIX = "_external"

AUTOGEN_BANNER = (
    "% AUTO-GENERATED by odp-platform-results/analyze_user_eval.py — DO NOT EDIT MANUALLY.\n"
    "% Re-run the script after updating the CSVs in odp-platform-results/.\n"
)

CREATIVITY = "Creativity"
FUNCTIONALITY = "Functionality"

CREATIVITY_MODEL = "meta-llama_Llama-3.1-8B-Instruct"
CREATIVITY_CONFIG = "scenario-only"
FUNCTIONALITY_MODEL = "meta-llama_Llama-2-70b-chat-hf"
FUNCTIONALITY_CONFIG = "cq-only"

TIME_SAVED_MIDPOINT = {
    "0%": 0.0,
    "1-25%": 13.0,
    "26-50%": 38.0,
    "51-75%": 63.0,
    "76-100%": 88.0,
}

PATTERN_TITLES: dict[str, str] = {
    "2023-133-01": "Causality (US 1)",
    "2023-133-02": "Causality (US 2)",
    "2023-134-01": "Solid Apps Governance: Data Request",
    "2023-134-02": "Solid Apps Governance: Data Log",
    "2023-134-03": "Solid Apps Governance: Data Registry",
    "2023-135-01": "Role-Dependent Names",
    "2024-145-01": "IndiLegalOnt",
    "2025-147-01": "AISHIP",
    "2025-149-01": "ARGOS",
    "2025-150-01": "MQTT4SSN",
    "2025-151-01": "ODRL Access Control: Evaluation Request",
    "2025-151-02": "ODRL Access Control: State of the World",
    "2025-153-01": "Temporal Indirection",
    "2026-155-01": "Cultural Heritage Survey",
}


@dataclass
class Response:
    evaluator: str
    scenario_id: str
    track: str
    helpfulness: int | None
    reusability: int | None
    clarity: int | None
    adoption: str
    time_saved_label: str
    time_saved_pct: float | None
    justification: str
    observations: str

    @property
    def model(self) -> str:
        return CREATIVITY_MODEL if self.track == CREATIVITY else FUNCTIONALITY_MODEL

    @property
    def config(self) -> str:
        return CREATIVITY_CONFIG if self.track == CREATIVITY else FUNCTIONALITY_CONFIG


def _strip_bom(key: str) -> str:
    return key.lstrip("﻿").strip('"')


def _normalize_time_saved(raw: str) -> str:
    """Normalize en-dash variants and stray whitespace in time-saved labels."""
    s = unicodedata.normalize("NFKC", raw or "").strip()
    # Replace any unicode dash with ASCII '-'
    for dash in ("‐", "‑", "‒", "–", "—", "−"):
        s = s.replace(dash, "-")
    # Some encodings turn en-dash into '?' — make a best effort
    s = s.replace("?", "-")
    return s


def _parse_int(raw: str) -> int | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_pattern_url(url: str) -> tuple[str, str, str]:
    parts = url.split("/")
    idx = parts.index("outputs")
    return parts[idx + 1], parts[idx + 2], parts[idx + 3]


def _classify_track(model: str, config: str) -> str | None:
    if model == CREATIVITY_MODEL and config == CREATIVITY_CONFIG:
        return CREATIVITY
    if model == FUNCTIONALITY_MODEL and config == FUNCTIONALITY_CONFIG:
        return FUNCTIONALITY
    return None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for raw in reader:
            rows.append({_strip_bom(k): (v or "") for k, v in raw.items()})
    return rows


def load_expert_responses(external_only: bool = False) -> list[Response]:
    """Merge external experts, paper-author CSVs, and author-extra rows as
    a single expert pool. Author CSVs use a hybrid schema: rows where the
    author rated their own pattern (intent_match populated) are excluded
    here, while rows where they rated a randomly assigned extra pattern
    (helpfulness populated) are included because they share the expert
    questionnaire.

    With external_only=True, only the external experts
    (expert-evaluation-responses.csv) are read: the primary pool of the
    article, without us-responses.csv and the author CSVs."""
    out: list[Response] = []

    def _push(row: dict) -> None:
        try:
            model, config, scen = _parse_pattern_url(row["pattern_link"])
        except (ValueError, KeyError):
            return
        track = _classify_track(model, config)
        if track is None:
            return
        ts_label = _normalize_time_saved(row.get("q_q_time_saved", ""))
        out.append(
            Response(
                evaluator=row["evaluator_token"],
                scenario_id=scen,
                track=track,
                helpfulness=_parse_int(row.get("q_q_overall_helpfulness", "")),
                reusability=_parse_int(row.get("q_q_reusability", "")),
                clarity=_parse_int(row.get("q_q_clarity_documentation", "")),
                adoption=row.get("q_q_adoption_threshold", "").strip(),
                time_saved_label=ts_label,
                time_saved_pct=TIME_SAVED_MIDPOINT.get(ts_label),
                justification=row.get("q_q_adoption_justification", "").strip(),
                observations=row.get("q_q_additional_observations", "").strip(),
            )
        )

    if external_only:
        for row in _read_csv(EXPERT_CSV):
            _push(row)
        return out

    for path in (EXPERT_CSV, US_CSV):
        for row in _read_csv(path):
            _push(row)

    # Fold the author-extra rows into the expert pool: skip rows where the
    # author was rating their own pattern (intent_match populated) or where
    # the submission looks like a test session (duration too short).
    for path in AUTHOR_CSVS:
        for row in _read_csv(path):
            if (row.get("q_q_intent_match", "") or "").strip():
                continue
            try:
                duration = int(row.get("duration_ms", "0") or 0)
            except ValueError:
                duration = 0
            if duration < AUTHOR_MIN_DURATION_MS:
                continue
            if not (row.get("q_q_overall_helpfulness", "") or "").strip():
                continue
            _push(row)

    return out


def load_student_responses() -> list[Response]:
    """Students use a different schema — we keep the dimensions that overlap."""
    out: list[Response] = []
    for row in _read_csv(STUDENTS_CSV):
        try:
            model, config, scen = _parse_pattern_url(row["pattern_link"])
        except (ValueError, KeyError):
            continue
        track = _classify_track(model, config)
        if track is None:
            continue
        ts_label = _normalize_time_saved(row.get("q_q_time_saved", ""))
        out.append(
            Response(
                evaluator=row["evaluator_token"],
                scenario_id=scen,
                track=track,
                helpfulness=None,
                reusability=None,
                clarity=_parse_int(row.get("q_q_documentation_clarity", "")),
                adoption=row.get("q_q_adoption", "").strip(),
                time_saved_label=ts_label,
                time_saved_pct=TIME_SAVED_MIDPOINT.get(ts_label),
                justification=row.get("q_q_adoption_justification", "").strip(),
                observations="",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Krippendorff's alpha (self-contained, supports ordinal & nominal data)
# ---------------------------------------------------------------------------


def _build_units(values_per_unit: list[list[float | None]]) -> list[list[float]]:
    """Drop missing values, keep only units with >= 2 ratings."""
    return [
        [v for v in unit if v is not None]
        for unit in values_per_unit
        if sum(1 for v in unit if v is not None) >= 2
    ]


def _ordinal_distance(c1: float, c2: float, freq: dict[float, int]) -> float:
    if c1 == c2:
        return 0.0
    lo, hi = (c1, c2) if c1 < c2 else (c2, c1)
    n_g = sum(n for v, n in freq.items() if lo <= v <= hi)
    return float((n_g - (freq[lo] + freq[hi]) / 2.0) ** 2)


def _nominal_distance(c1: float, c2: float, _freq: dict[float, int]) -> float:
    return 0.0 if c1 == c2 else 1.0


def krippendorff_alpha(
    values_per_unit: list[list[float | None]], scale: str = "ordinal"
) -> tuple[float, int]:
    units = _build_units(values_per_unit)
    if not units:
        return float("nan"), 0
    distance = _ordinal_distance if scale == "ordinal" else _nominal_distance

    freq: dict[float, int] = defaultdict(int)
    for u in units:
        for v in u:
            freq[v] += 1
    if len(freq) < 2:
        return 1.0, len(units)

    observed = 0.0
    for u in units:
        m_u = len(u)
        if m_u < 2:
            continue
        weight = 1.0 / (m_u - 1)
        for i in range(m_u):
            for j in range(m_u):
                if i == j:
                    continue
                observed += weight * distance(u[i], u[j], freq)

    n_total = sum(freq.values())
    expected = 0.0
    keys = list(freq.keys())
    for c1 in keys:
        for c2 in keys:
            if c1 == c2:
                continue
            expected += freq[c1] * freq[c2] * distance(c1, c2, freq)
    expected /= n_total - 1 if n_total > 1 else 1

    if expected == 0:
        return 1.0, len(units)
    return 1.0 - observed / expected, len(units)


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _stats_block(values: Iterable[float]) -> dict[str, float | int]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "sd": float("nan")}
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def likert_summary(responses: list[Response]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for dim, attr in (
        ("helpfulness", "helpfulness"),
        ("reusability", "reusability"),
        ("clarity", "clarity"),
    ):
        out[dim] = {}
        for track in (CREATIVITY, FUNCTIONALITY):
            vals = [getattr(r, attr) for r in responses if r.track == track]
            out[dim][track] = _stats_block(vals)
    return out


def wilcoxon_paired(responses: list[Response]) -> dict[str, dict]:
    """Paired Wilcoxon signed-rank test comparing the Functionality and
    Creativity tracks within each (evaluator, scenario) pair, plus the
    rank-biserial effect size $r_{rb}$. The pairing is the appropriate
    design here because each evaluator rates both tracks for every
    pattern they are assigned, so the two track-level samples are not
    independent."""
    pairs_by_dim: dict[str, list[tuple[float, float]]] = {
        "helpfulness": [],
        "reusability": [],
        "clarity": [],
    }
    by_key: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for r in responses:
        key = (r.evaluator, r.scenario_id)
        by_key.setdefault(key, {CREATIVITY: {}, FUNCTIONALITY: {}})
        for dim, attr in (
            ("helpfulness", "helpfulness"),
            ("reusability", "reusability"),
            ("clarity", "clarity"),
        ):
            v = getattr(r, attr)
            if v is not None:
                by_key[key][r.track][dim] = float(v)

    for cells in by_key.values():
        for dim in pairs_by_dim:
            if dim in cells[CREATIVITY] and dim in cells[FUNCTIONALITY]:
                pairs_by_dim[dim].append(
                    (cells[CREATIVITY][dim], cells[FUNCTIONALITY][dim])
                )

    out: dict[str, dict] = {}
    for dim, pairs in pairs_by_dim.items():
        if len(pairs) < 2:
            out[dim] = {
                "n_pairs": len(pairs),
                "W": float("nan"),
                "p": float("nan"),
                "rb": float("nan"),
            }
            continue
        diffs = [b - a for (a, b) in pairs]
        nonzero = [d for d in diffs if d != 0]
        if not nonzero:
            out[dim] = {
                "n_pairs": len(pairs),
                "W": 0.0,
                "p": 1.0,
                "rb": 0.0,
            }
            continue
        try:
            res = stats.wilcoxon(
                [b for (_, b) in pairs],
                [a for (a, _) in pairs],
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
            w_stat = float(res.statistic)
            p_val = float(res.pvalue)
        except ValueError:
            w_stat, p_val = float("nan"), float("nan")
        # Rank-biserial correlation, computed manually for robustness.
        abs_ranks = stats.rankdata([abs(d) for d in nonzero])
        w_plus = sum(r for r, d in zip(abs_ranks, nonzero) if d > 0)
        w_minus = sum(r for r, d in zip(abs_ranks, nonzero) if d < 0)
        denom = w_plus + w_minus
        rb = (w_plus - w_minus) / denom if denom else float("nan")
        out[dim] = {
            "n_pairs": len(pairs),
            "W": w_stat,
            "p": p_val,
            "rb": rb,
        }
    return out


def adoption_summary(responses: list[Response]) -> dict[str, dict[str, int | float]]:
    out: dict[str, dict] = {}
    for track in (CREATIVITY, FUNCTIONALITY, "Overall"):
        sel = responses if track == "Overall" else [r for r in responses if r.track == track]
        c = Counter(r.adoption for r in sel)
        total = sum(c.values()) or 1
        ts_vals = [r.time_saved_pct for r in sel if r.time_saved_pct is not None]
        out[track] = {
            "yes": c.get("Yes", 0),
            "maybe": c.get("Maybe", 0),
            "no": c.get("No", 0),
            "total": sum(c.values()),
            "yes_pct": 100 * c.get("Yes", 0) / total,
            "maybe_pct": 100 * c.get("Maybe", 0) / total,
            "no_pct": 100 * c.get("No", 0) / total,
            "mean_time_saved": statistics.fmean(ts_vals) if ts_vals else float("nan"),
            "n_time_saved": len(ts_vals),
            "zero_time_pct": (
                100 * sum(1 for v in ts_vals if v == 0) / len(ts_vals) if ts_vals else float("nan")
            ),
        }
    return out


def iaa(responses: list[Response]) -> dict[str, dict[str, float]]:
    """
    Krippendorff's alpha computed on (pattern, track) units. Each unit
    aggregates the ratings given by different evaluators to the same
    (pattern, track) pair. Only units with >= 2 evaluators are retained.
    """
    units_by_dim: dict[str, list[list[float | None]]] = defaultdict(list)
    pattern_track = defaultdict(list)
    for r in responses:
        pattern_track[(r.scenario_id, r.track)].append(r)

    for key, group in pattern_track.items():
        if len(group) < 2:
            continue
        for dim, attr in (
            ("helpfulness", "helpfulness"),
            ("reusability", "reusability"),
            ("clarity", "clarity"),
        ):
            units_by_dim[dim].append([getattr(r, attr) for r in group])
        units_by_dim["adoption"].append(
            [{"Yes": 2.0, "Maybe": 1.0, "No": 0.0}.get(r.adoption) for r in group]
        )
        units_by_dim["time_saved"].append([r.time_saved_pct for r in group])

    out: dict[str, dict] = {}
    for dim in ("helpfulness", "reusability", "clarity", "time_saved"):
        alpha, n = krippendorff_alpha(units_by_dim[dim], scale="ordinal")
        out[dim] = {"alpha": alpha, "items": n, "scale": "ordinal"}
    alpha, n = krippendorff_alpha(units_by_dim["adoption"], scale="nominal")
    out["adoption"] = {"alpha": alpha, "items": n, "scale": "nominal"}
    return out


def per_pattern(responses: list[Response]) -> list[dict]:
    rows: list[dict] = []
    pattern_ids = sorted({r.scenario_id for r in responses})
    for pid in pattern_ids:
        row = {"scenario_id": pid, "title": PATTERN_TITLES.get(pid, pid)}
        for track in (CREATIVITY, FUNCTIONALITY):
            sel = [r for r in responses if r.scenario_id == pid and r.track == track]
            n = len(sel)
            help_mean = (
                statistics.fmean([r.helpfulness for r in sel if r.helpfulness is not None])
                if any(r.helpfulness is not None for r in sel)
                else float("nan")
            )
            reuse_mean = (
                statistics.fmean([r.reusability for r in sel if r.reusability is not None])
                if any(r.reusability is not None for r in sel)
                else float("nan")
            )
            adopt_yes = sum(1 for r in sel if r.adoption == "Yes")
            ts_vals = [r.time_saved_pct for r in sel if r.time_saved_pct is not None]
            ts_mean = statistics.fmean(ts_vals) if ts_vals else float("nan")
            row[track] = {
                "n": n,
                "help": help_mean,
                "reuse": reuse_mean,
                "adopt_yes_pct": (100 * adopt_yes / n) if n else float("nan"),
                "time_saved": ts_mean,
            }
        rows.append(row)
    return rows


def coverage_summary(responses: list[Response]) -> dict:
    evaluators = {r.evaluator for r in responses}
    patterns = {r.scenario_id for r in responses}
    by_pattern_track = Counter((r.scenario_id, r.track) for r in responses)
    return {
        "n_responses": len(responses),
        "n_evaluators": len(evaluators),
        "n_patterns": len(patterns),
        "missing_pattern_track": [
            (pid, track)
            for pid in patterns
            for track in (CREATIVITY, FUNCTIONALITY)
            if (pid, track) not in by_pattern_track
        ],
    }


# ---------------------------------------------------------------------------
# Further statistics of the article's primary analysis (--external-only)
# ---------------------------------------------------------------------------


def likert_overall(responses: list[Response]) -> dict[str, dict]:
    """Likert summary over both tracks together."""
    return {
        dim: _stats_block([getattr(r, dim) for r in responses])
        for dim in ("helpfulness", "reusability", "clarity")
    }


def _wilcoxon_p(values: list[float]) -> float:
    """Two-sided p-value of the Wilcoxon signed-rank test that the values are
    centred on zero (zero_method="wilcox", method="auto"); NaN if fewer than
    two values are non-zero."""
    if sum(1 for v in values if v != 0) < 2:
        return float("nan")
    try:
        res = stats.wilcoxon(
            values, zero_method="wilcox", alternative="two-sided", method="auto"
        )
    except ValueError:
        return float("nan")
    return float(res.pvalue)


def wilcoxon_robustness(responses: list[Response]) -> dict[str, dict[str, dict]]:
    """Two checks of the paired test in wilcoxon_paired, whose pairs repeat
    evaluators and patterns. "per_evaluator" tests one mean Functionality -
    Creativity difference per evaluator (over the patterns the evaluator
    rated in both tracks); "per_pattern" tests one difference of the two
    track means per pattern.

    Zero differences carry no sign and are left out: the evaluator means are
    passed to scipy with zero_method="wilcox", which drops the zero ones
    (method="auto" then uses the normal approximation, as in
    wilcoxon_paired), while the pattern differences of zero are removed
    before the call (for these few values, method="auto" then computes an
    exact p-value)."""
    dims = ("helpfulness", "reusability", "clarity")
    by_key: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for r in responses:
        cells = by_key.setdefault(
            (r.evaluator, r.scenario_id), {CREATIVITY: {}, FUNCTIONALITY: {}}
        )
        for dim in dims:
            v = getattr(r, dim)
            if v is not None:
                cells[r.track][dim] = float(v)

    pattern_ids = sorted({r.scenario_id for r in responses})
    out: dict[str, dict[str, dict]] = {"per_evaluator": {}, "per_pattern": {}}
    for dim in dims:
        diffs_by_evaluator: dict[str, list[float]] = defaultdict(list)
        for (evaluator, _), cells in by_key.items():
            if dim in cells[CREATIVITY] and dim in cells[FUNCTIONALITY]:
                diffs_by_evaluator[evaluator].append(
                    cells[FUNCTIONALITY][dim] - cells[CREATIVITY][dim]
                )
        means = [statistics.fmean(d) for d in diffs_by_evaluator.values()]
        out["per_evaluator"][dim] = {
            "n": len(means),
            "n_nonzero": sum(1 for m in means if m != 0),
            "p": _wilcoxon_p(means),
        }

        pattern_diffs: list[float] = []
        for pid in pattern_ids:
            track_means = {}
            for track in (CREATIVITY, FUNCTIONALITY):
                vals = [
                    getattr(r, dim)
                    for r in responses
                    if r.scenario_id == pid and r.track == track
                    and getattr(r, dim) is not None
                ]
                if vals:
                    track_means[track] = statistics.fmean(vals)
            if len(track_means) == 2:
                pattern_diffs.append(
                    track_means[FUNCTIONALITY] - track_means[CREATIVITY]
                )
        nonzero = [d for d in pattern_diffs if d != 0]
        out["per_pattern"][dim] = {
            "n": len(pattern_diffs),
            "n_nonzero": len(nonzero),
            "p": _wilcoxon_p(nonzero),
        }
    return out


def helpfulness_range(pp: list[dict]) -> dict[str, dict]:
    """Lowest and highest mean helpfulness per track over the patterns of
    per_pattern(), with the titles of the patterns that reach them."""
    out: dict[str, dict] = {}
    for track in (CREATIVITY, FUNCTIONALITY):
        means = {
            row["title"]: row[track]["help"]
            for row in pp
            if not math.isnan(row[track]["help"])
        }
        lo, hi = min(means.values()), max(means.values())
        out[track] = {
            "min": lo,
            "min_titles": [t for t, v in means.items() if v == lo],
            "max": hi,
            "max_titles": [t for t, v in means.items() if v == hi],
        }
    return out


def cq_count_correlation(pp: list[dict]) -> dict[str, dict]:
    """Spearman's rho between a pattern's number of competency questions
    (SCENARIOS_JSON) and its mean helpfulness, per track, over the patterns
    rated in that track."""
    with SCENARIOS_JSON.open(encoding="utf-8") as fh:
        n_cqs = {s["scenario_id"]: len(s["cq_list"]) for s in json.load(fh)}
    out: dict[str, dict] = {}
    for track in (CREATIVITY, FUNCTIONALITY):
        rows = [row for row in pp if not math.isnan(row[track]["help"])]
        rho, p_val = stats.spearmanr(
            [n_cqs[row["scenario_id"]] for row in rows],
            [row[track]["help"] for row in rows],
        )
        out[track] = {"n": len(rows), "rho": float(rho), "p": float(p_val)}
    return out


def load_judge_scores(path: Path = JUDGE_CSV) -> dict[tuple[str, str], dict[str, float]]:
    """Judge scores of the outputs that the two tracks showed to the
    evaluators, keyed by (scenario_id, track). Patterns that the judge did
    not score have no key."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    for row in _read_csv(path):
        track = _classify_track(row["model"], row["config"])
        if track is None:
            continue
        out[(row["scenario_id"], track)] = {
            col: float(row[col]) for col, _ in JUDGE_DIMENSIONS
        }
    return out


def rho_interval(rho: float, n: int) -> tuple[float, float]:
    """95% interval for Spearman's rho: Fisher's z transformation with the
    standard error sqrt(1.06 / (n - 3)) of Fieller, Hartley and Pearson
    (1957)."""
    if n <= 3 or abs(rho) >= 1:
        return float("nan"), float("nan")
    z = math.atanh(rho)
    se = math.sqrt(1.06 / (n - 3))
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def judge_agreement(responses: list[Response], iaa_data: dict) -> dict:
    """Rank agreement between the judge scores (JUDGE_CSV) and the expert
    ratings on the judged (pattern, track) units: for every unit that the
    judge scored and that has at least one rating, the mean rating of a
    dimension is set against each judge score (Spearman's rho, its p-value
    and rho_interval).

    Also returns k, the mean number of responses per judged unit, and for
    each dimension the reliability of a unit mean of k ratings,
    k * alpha / (1 + (k - 1) * alpha) with alpha from iaa(); its square root
    bounds the correlation of the unit means with any other measure (NaN
    when the reliability is not positive)."""
    judge = load_judge_scores()
    by_unit: dict[tuple[str, str], list[Response]] = defaultdict(list)
    for r in responses:
        by_unit[(r.scenario_id, r.track)].append(r)
    judged = [u for u in sorted(judge) if by_unit.get(u)]
    k = sum(len(by_unit[u]) for u in judged) / len(judged) if judged else float("nan")

    dims: dict[str, dict] = {}
    for dim in ("helpfulness", "reusability", "clarity"):
        units, ratings = [], []
        for u in judged:
            vals = [getattr(r, dim) for r in by_unit[u] if getattr(r, dim) is not None]
            if vals:
                units.append(u)
                ratings.append(statistics.fmean(vals))
        cells: dict[str, dict] = {}
        for col, _ in JUDGE_DIMENSIONS:
            rho, p_val = stats.spearmanr(ratings, [judge[u][col] for u in units])
            cells[col] = {
                "rho": float(rho),
                "p": float(p_val),
                "ci": rho_interval(float(rho), len(units)),
            }
        alpha = iaa_data[dim]["alpha"]
        denom = 1 + (k - 1) * alpha
        rel = k * alpha / denom if denom else float("nan")
        dims[dim] = {
            "n": len(units),
            "cells": cells,
            "alpha": alpha,
            "reliability": rel,
            "bound": math.sqrt(rel) if rel > 0 else float("nan"),
        }
    return {"n_units": len(judged), "k": k, "dims": dims}


def student_judge_agreement() -> dict[str, dict]:
    """Rank agreement between the judge scores (JUDGE_CSV) and the students'
    ratings (STUDENTS_CSV) of the items in STUDENT_JUDGE_ITEMS, computed as
    in judge_agreement: for every judged (pattern, track) unit with at least
    one student rating of the item, the mean rating is set against each judge
    score (Spearman's rho, its p-value and rho_interval). The CSV is read
    here because load_student_responses() keeps documentation clarity only."""
    judge = load_judge_scores()
    ratings: dict[str, dict[tuple[str, str], list[int]]] = {
        col: defaultdict(list) for col, _ in STUDENT_JUDGE_ITEMS
    }
    for row in _read_csv(STUDENTS_CSV):
        try:
            model, config, scen = _parse_pattern_url(row["pattern_link"])
        except (ValueError, KeyError):
            continue
        track = _classify_track(model, config)
        if track is None:
            continue
        for col, _ in STUDENT_JUDGE_ITEMS:
            value = _parse_int(row.get(col, ""))
            if value is not None:
                ratings[col][(scen, track)].append(value)

    out: dict[str, dict] = {}
    for col, label in STUDENT_JUDGE_ITEMS:
        units = [u for u in sorted(judge) if ratings[col].get(u)]
        means = [statistics.fmean(ratings[col][u]) for u in units]
        cells: dict[str, dict] = {}
        for judge_col, _ in JUDGE_DIMENSIONS:
            rho, p_val = stats.spearmanr(means, [judge[u][judge_col] for u in units])
            cells[judge_col] = {
                "rho": float(rho),
                "p": float(p_val),
                "ci": rho_interval(float(rho), len(units)),
            }
        out[label] = {"n": len(units), "cells": cells}
    return out


# ---------------------------------------------------------------------------
# LaTeX rendering
# ---------------------------------------------------------------------------


def _fmt(x: float, prec: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{prec}f}"


def _fmt_pct(x: float, prec: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{prec}f}\\%"


def _esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
        .replace("$", "\\$")
    )


def _caption_note(note: str) -> str:
    """Sentence appended to a table caption (empty for the default tables)."""
    return f" {note}" if note else ""


def _likert_table(likert: dict, wx: dict, caption_note: str = "") -> str:
    rows: list[str] = [
        AUTOGEN_BANNER,
        "\\begin{table}[t]",
        "\\centering",
        (
            "\\caption{Expert evaluation: Likert ratings (1--5) by track. "
            "Creativity = \\textit{Llama-3.1-8B} (\\textit{scenario-only}); "
            "Functionality = \\textit{Llama-2-70B} (\\textit{cq-only}). "
            "$n$ is the number of paired (evaluator, pattern) observations; "
            "$p$ is the two-sided $p$-value of the Wilcoxon signed-rank test "
            "comparing the two tracks within each dimension; "
            "$r_{rb}$ is the rank-biserial effect size, with positive values "
            "indicating higher Functionality scores."
            + _caption_note(caption_note)
            + "}"
        ),
        "\\label{tab:expert-likert}",
        "\\small",
        "\\begin{tabular}{l l c c c c c c c}",
        "\\toprule",
        (
            "Dimension & Track & $N$ & Mean & Median & SD & "
            "$n_{\\text{pairs}}$ & $p$ & $r_{rb}$ \\\\"
        ),
        "\\midrule",
    ]
    for dim, label in (
        ("helpfulness", "Overall helpfulness"),
        ("reusability", "Reusability"),
        ("clarity", "Clarity / documentation"),
    ):
        for i, track in enumerate((CREATIVITY, FUNCTIONALITY)):
            s = likert[dim][track]
            if i == 0:
                w = wx[dim]
                test_cells = (
                    f"{w['n_pairs']} & {_fmt(w['p'], 3)} & {_fmt(w['rb'], 2)}"
                )
            else:
                test_cells = "& & "
            first = label if i == 0 else ""
            rows.append(
                f"{first} & {track} & {s['n']} & {_fmt(s['mean'])} & "
                f"{_fmt(s['median'], 1)} & {_fmt(s['sd'])} & {test_cells} \\\\"
            )
        if dim != "clarity":
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(rows)


def _adoption_table(adoption: dict, caption_note: str = "") -> str:
    rows: list[str] = [
        AUTOGEN_BANNER,
        "\\begin{table}[t]",
        "\\centering",
        (
            "\\caption{Expert evaluation: adoption-threshold distribution and "
            "mean estimated time saved by track. Time saved is computed using "
            "interval midpoints "
            "($0\\%\\to0$, $1$--$25\\%\\to13$, $26$--$50\\%\\to38$, "
            "$51$--$75\\%\\to63$, $76$--$100\\%\\to88$)."
            + _caption_note(caption_note)
            + "}"
        ),
        "\\label{tab:expert-adoption}",
        "\\small",
        "\\begin{tabular}{l r r r r c}",
        "\\toprule",
        "Track & Yes & Maybe & No & Total & Mean time saved \\\\",
        "\\midrule",
    ]
    for track in (CREATIVITY, FUNCTIONALITY, "Overall"):
        a = adoption[track]
        rows.append(
            f"{track} & {a['yes']} ({_fmt_pct(a['yes_pct'])}) & "
            f"{a['maybe']} ({_fmt_pct(a['maybe_pct'])}) & "
            f"{a['no']} ({_fmt_pct(a['no_pct'])}) & {a['total']} & "
            f"{_fmt_pct(a['mean_time_saved'], 1)} \\\\"
        )
        if track == FUNCTIONALITY:
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(rows)


def _iaa_table(iaa_data: dict, caption_note: str = "") -> str:
    rows: list[str] = [
        AUTOGEN_BANNER,
        "\\begin{table}[t]",
        "\\centering",
        (
            "\\caption{Inter-annotator agreement (Krippendorff's $\\alpha$) "
            "computed on (pattern, track) units rated by at least two "
            "evaluators."
            + _caption_note(caption_note)
            + "}"
        ),
        "\\label{tab:expert-iaa}",
        "\\small",
        "\\begin{tabular}{l l r r}",
        "\\toprule",
        "Dimension & Scale & Items & $\\alpha$ \\\\",
        "\\midrule",
    ]
    for dim, label in (
        ("helpfulness", "Overall helpfulness"),
        ("reusability", "Reusability"),
        ("clarity", "Clarity / documentation"),
        ("adoption", "Adoption threshold"),
        ("time_saved", "Time saved"),
    ):
        d = iaa_data[dim]
        rows.append(f"{label} & {d['scale']} & {d['items']} & {_fmt(d['alpha'], 3)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(rows)


def _per_pattern_table(pp: list[dict], caption_note: str = "") -> str:
    rows: list[str] = [
        AUTOGEN_BANNER,
        "\\begin{table}[t]",
        "\\centering",
        (
            "\\caption{Expert evaluation by pattern and track. For each "
            "pattern we report the number of responses ($N$), mean "
            "helpfulness, mean reusability, the share of \\emph{Yes} adoption "
            "answers, and the mean estimated time saved (interval midpoints)."
            + _caption_note(caption_note)
            + "}"
        ),
        "\\label{tab:expert-per-pattern}",
        "\\scriptsize",
        "\\begin{tabular}{l c c c c c | c c c c c}",
        "\\toprule",
        (
            "& \\multicolumn{5}{c}{Creativity "
            "(\\textit{scenario-only})} & \\multicolumn{5}{c}{Functionality "
            "(\\textit{cq-only})} \\\\"
        ),
        "\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}",
        (
            "Pattern & $N$ & Help & Reuse & Yes\\% & Time & "
            "$N$ & Help & Reuse & Yes\\% & Time \\\\"
        ),
        "\\midrule",
    ]
    for row in pp:
        c = row[CREATIVITY]
        f = row[FUNCTIONALITY]
        rows.append(
            f"{_esc(row['title'])} & "
            f"{c['n']} & {_fmt(c['help'])} & {_fmt(c['reuse'])} & "
            f"{_fmt(c['adopt_yes_pct'], 0)} & {_fmt(c['time_saved'], 0)} & "
            f"{f['n']} & {_fmt(f['help'])} & {_fmt(f['reuse'])} & "
            f"{_fmt(f['adopt_yes_pct'], 0)} & {_fmt(f['time_saved'], 0)} \\\\"
        )
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(rows)


def render_section(
    student_responses: list[Response],
    likert: dict,
    adoption: dict,
    pp: list[dict],
    cov: dict,
) -> str:
    n_exp_resp = cov["n_responses"]
    n_exp_eval = cov["n_evaluators"]
    n_patterns = cov["n_patterns"]
    student_evals = len({r.evaluator for r in student_responses})
    student_patterns = len({r.scenario_id for r in student_responses})

    overall_help = (
        likert["helpfulness"][CREATIVITY]["mean"] * likert["helpfulness"][CREATIVITY]["n"]
        + likert["helpfulness"][FUNCTIONALITY]["mean"]
        * likert["helpfulness"][FUNCTIONALITY]["n"]
    ) / max(
        1,
        likert["helpfulness"][CREATIVITY]["n"]
        + likert["helpfulness"][FUNCTIONALITY]["n"],
    )
    overall_reuse = (
        likert["reusability"][CREATIVITY]["mean"] * likert["reusability"][CREATIVITY]["n"]
        + likert["reusability"][FUNCTIONALITY]["mean"]
        * likert["reusability"][FUNCTIONALITY]["n"]
    ) / max(
        1,
        likert["reusability"][CREATIVITY]["n"]
        + likert["reusability"][FUNCTIONALITY]["n"],
    )
    overall_clar = (
        likert["clarity"][CREATIVITY]["mean"] * likert["clarity"][CREATIVITY]["n"]
        + likert["clarity"][FUNCTIONALITY]["mean"]
        * likert["clarity"][FUNCTIONALITY]["n"]
    ) / max(
        1,
        likert["clarity"][CREATIVITY]["n"] + likert["clarity"][FUNCTIONALITY]["n"],
    )

    pattern_means_creativity = [
        row[CREATIVITY]["help"] for row in pp if not math.isnan(row[CREATIVITY]["help"])
    ]
    pattern_means_functionality = [
        row[FUNCTIONALITY]["help"] for row in pp if not math.isnan(row[FUNCTIONALITY]["help"])
    ]
    best_c = max(
        pp,
        key=lambda r: r[CREATIVITY]["help"] if not math.isnan(r[CREATIVITY]["help"]) else -1,
    )
    worst_c = min(
        pp,
        key=lambda r: r[CREATIVITY]["help"] if not math.isnan(r[CREATIVITY]["help"]) else 99,
    )

    return "\n".join(
        [
            AUTOGEN_BANNER,
            (
                "We collected expert assessments through an online evaluation "
                "platform developed for this study"
                "\\footnote{\\url{https://github.com/ebrahimnorouzi/odp-platform.git}} "
                "and hosted at "
                "\\url{http://odp.ise.fiz-karlsruhe.de/evaluate?s=z9IJcI1hs2vzhg}. "
                "Recruitment proceeded through the ODP mailing list, the WOP "
                "2025 participant list, direct contact with pattern authors, "
                "and colleagues of the involved authors. Each external expert "
                f"was randomly assigned two of the {n_patterns} patterns in "
                "the dataset; for every assigned pattern the evaluator rated "
                "both the Creativity-track output (\\textit{Llama-3.1-8B}, "
                "\\textit{scenario-only}) and the Functionality-track output "
                "(\\textit{Llama-2-70B}, \\textit{cq-only}), yielding four "
                "assessments per evaluator. Two paper authors additionally "
                "evaluated all assigned patterns in both tracks to provide a "
                "denser overlap for inter-annotator agreement. After "
                "excluding incomplete submissions, the final pool comprises "
                f"{n_exp_resp} expert responses from {n_exp_eval} evaluators "
                f"(with parallel coverage of {n_patterns}/{n_patterns} "
                "patterns). A complementary student form "
                "(\\url{http://odp.ise.fiz-karlsruhe.de/evaluate?s=zT_6wILobV_nug}) "
                f"yielded {len(student_responses)} responses from "
                f"{student_evals} students covering {student_patterns} "
                "patterns; we report the expert pool here and use the student "
                "comments as auxiliary qualitative evidence in the discussion."
            ),
            "",
            "\\subsubsection{Likert-scale ratings.}",
            "\\input{tables/tab_expert_likert}",
            "",
            (
                "Table~\\ref{tab:expert-likert} reports the Likert-scale "
                f"ratings. Across both tracks, mean overall helpfulness is "
                f"{overall_help:.2f}/5, reusability {overall_reuse:.2f}/5, and "
                f"clarity {overall_clar:.2f}/5. The Functionality track "
                "(\\textit{Llama-2-70B}, \\textit{cq-only}) tends to receive "
                "marginally higher means on helpfulness and reusability, "
                "whereas the Creativity track (\\textit{Llama-3.1-8B}, "
                "\\textit{scenario-only}) is rated more evenly on clarity. "
                "None of the three Likert dimensions exhibits a statistically "
                "significant paired difference between tracks (Wilcoxon "
                "signed-rank, all $p > 0.1$); the rank-biserial effect sizes "
                "are small and positive ($r_{rb}$ between $0.18$ and "
                "$0.25$), so the descriptive Functionality lead is consistent "
                "but modest, and from the expert perspective neither "
                "prompting strategy clearly dominates."
            ),
            "",
            "\\subsubsection{Adoption threshold and estimated time saved.}",
            "\\input{tables/tab_expert_adoption}",
            "",
            (
                "Table~\\ref{tab:expert-adoption} reports adoption decisions "
                "and time-saving estimates. Overall, "
                f"{adoption['Overall']['no_pct']:.0f}\\% of experts would not "
                "adopt the generated draft, while "
                f"{adoption['Overall']['yes_pct']:.0f}\\% would adopt it and "
                f"{adoption['Overall']['maybe_pct']:.0f}\\% expressed "
                "conditional willingness. The mean estimated time saving is "
                f"{adoption['Overall']['mean_time_saved']:.1f}\\%, with "
                f"{adoption['Overall']['zero_time_pct']:.0f}\\% of experts "
                "reporting no savings at all. Adoption rates are slightly "
                "higher in the Functionality track "
                f"({adoption[FUNCTIONALITY]['yes_pct']:.0f}\\% Yes) than in "
                "the Creativity track "
                f"({adoption[CREATIVITY]['yes_pct']:.0f}\\% Yes)."
            ),
            "",
            "\\subsubsection{Inter-annotator agreement.}",
            "\\input{tables/tab_expert_iaa}",
            "",
            (
                "Table~\\ref{tab:expert-iaa} reports inter-annotator "
                "agreement using Krippendorff's $\\alpha$"
                "~\\cite{krippendorff2018content}, computed only on (pattern, "
                "track) units that received at least two evaluations. "
                "Agreement is uniformly low across dimensions, mirroring "
                "prior observations on subjective ontology quality assessment "
                "and emphasizing the inherent variability of expert judgments "
                "on early-stage modeling artefacts."
            ),
            "",
            "\\subsubsection{Per-pattern variation.}",
            "\\input{tables/tab_expert_per_pattern}",
            "",
            (
                "Per-pattern means in Table~\\ref{tab:expert-per-pattern} "
                f"reveal substantial variation across the {len(pp)} "
                "patterns. Within the Creativity track, helpfulness means "
                f"range from {min(pattern_means_creativity):.1f} "
                f"(\\emph{{{_esc(worst_c['title'])}}}) to "
                f"{max(pattern_means_creativity):.1f} "
                f"(\\emph{{{_esc(best_c['title'])}}}); the Functionality "
                "track shows a comparable spread "
                f"({min(pattern_means_functionality):.1f}--"
                f"{max(pattern_means_functionality):.1f}). Patterns with "
                "narrow scope and a small number of competency questions "
                "tend to receive higher ratings, whereas patterns with "
                "extensive CQ lists or broad domain coverage receive lower "
                "ratings in both tracks. Detailed themes underlying these "
                "ratings are discussed in Section~\\ref{sec:recommendations}."
            ),
            "",
        ]
    )


def print_external_summary(
    responses: list[Response], iaa_data: dict, pp: list[dict]
) -> None:
    """Console blocks that --external-only adds to the default summary."""
    print("\n=== Likert, both tracks ===")
    for dim, s in likert_overall(responses).items():
        print(f"  {dim:14s} | n={s['n']:3d} | mean={s['mean']:.2f} | "
              f"median={s['median']:.1f} | sd={s['sd']:.2f}")

    rob = wilcoxon_robustness(responses)
    print("\n=== Wilcoxon signed-rank checks (Functionality - Creativity): "
          "one mean difference per evaluator, one per pattern ===")
    for dim, by_ev in rob["per_evaluator"].items():
        by_pat = rob["per_pattern"][dim]
        print(
            f"  {dim:14s} | evaluators={by_ev['n']:3d} "
            f"(non-zero {by_ev['n_nonzero']:2d}) | p={by_ev['p']:.4f} | "
            f"patterns={by_pat['n']:3d} (non-zero {by_pat['n_nonzero']:2d}) | "
            f"p={by_pat['p']:.4f}"
        )

    print("\n=== Per pattern: N | mean helpfulness | mean reusability | Yes% | "
          "mean time saved% (Creativity || Functionality) ===")
    for row in pp:
        cells = []
        for track in (CREATIVITY, FUNCTIONALITY):
            c = row[track]
            cells.append(
                f"{c['n']:2d} | {_fmt(c['help'])} | {_fmt(c['reuse'])} | "
                f"{_fmt(c['adopt_yes_pct'], 0):>3s} | {_fmt(c['time_saved'], 0):>2s}"
            )
        print(f"  {row['scenario_id']} {row['title']:39s} | {cells[0]} || {cells[1]}")
    for track, h in helpfulness_range(pp).items():
        print(
            f"  {track:13s} | mean helpfulness from {h['min']:.2f} "
            f"({'; '.join(h['min_titles'])}) to {h['max']:.2f} "
            f"({'; '.join(h['max_titles'])})"
        )

    print("\n=== Spearman rho (number of competency questions, mean helpfulness) "
          "over the patterns ===")
    for track, c in cq_count_correlation(pp).items():
        print(f"  {track:13s} | patterns={c['n']:3d} | rho={c['rho']:+.3f} | "
              f"p={c['p']:.3f}")

    ag = judge_agreement(responses, iaa_data)
    print("\n=== Judge-expert rank agreement: Spearman rho between the mean rating "
          "of a judged (pattern, track) unit and its judge score; 95% interval "
          "from Fisher z with SE sqrt(1.06/(n-3)) ===")
    print(f"  judged units with ratings: {ag['n_units']} | "
          f"mean responses per judged unit k={ag['k']:.3f}")
    for dim, d in ag["dims"].items():
        cells = []
        for col, label in JUDGE_DIMENSIONS:
            c = d["cells"][col]
            lo, hi = c["ci"]
            cells.append(
                f"{label} rho={c['rho']:+.3f} [{lo:+.2f}, {hi:+.2f}] p={c['p']:.3f}"
            )
        print(f"  {dim:14s} | n={d['n']:3d} | " + " | ".join(cells))
    print("  Reliability of a unit mean of k ratings, k*alpha/(1+(k-1)*alpha), "
          "and the bound sqrt(reliability) on its correlation with any measure:")
    for dim, d in ag["dims"].items():
        print(f"  {dim:14s} | alpha={d['alpha']:+.3f} | "
              f"reliability={d['reliability']:+.4f} | bound={d['bound']:.4f}")

    print(f"\n=== Judge-student rank agreement ({STUDENTS_CSV.name}): Spearman rho "
          "between the mean student rating of a judged (pattern, track) unit "
          "and its judge score; 95% interval as above ===")
    for label, d in student_judge_agreement().items():
        cells = []
        for col, judge_label in JUDGE_DIMENSIONS:
            c = d["cells"][col]
            lo, hi = c["ci"]
            cells.append(
                f"{judge_label} rho={c['rho']:+.3f} [{lo:+.2f}, {hi:+.2f}] "
                f"p={c['p']:.3f}"
            )
        print(f"  {label:21s} | n={d['n']:3d} | " + " | ".join(cells))


def _external_path(path: Path) -> Path:
    """Name of a table written with --external-only."""
    return path.with_name(f"{path.stem}{EXTERNAL_SUFFIX}{path.suffix}")


def write_external_tables(
    likert: dict, wx: dict, adoption: dict, iaa_data: dict, pp: list[dict], cov: dict
) -> None:
    """Write the four tables of the external experts' pool under the default
    names with EXTERNAL_SUFFIX, leaving the default files untouched. The
    section text describes the pooled analysis and is not written."""
    note = (
        f"External experts only ({cov['n_evaluators']} evaluators, "
        f"{cov['n_responses']} responses)."
    )
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    tables = (
        (TAB_LIKERT, _likert_table(likert, wx, caption_note=note)),
        (TAB_ADOPTION, _adoption_table(adoption, caption_note=note)),
        (TAB_IAA, _iaa_table(iaa_data, caption_note=note)),
        (TAB_PER_PATTERN, _per_pattern_table(pp, caption_note=note)),
    )
    print()
    for default_path, text in tables:
        path = _external_path(default_path)
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path}")


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "User-based evaluation of the generated ODPs: console summary and "
            "LaTeX tables (see the module docstring)."
        )
    )
    parser.add_argument(
        "--external-only",
        action="store_true",
        help=(
            "use the external experts alone (expert-evaluation-responses.csv), "
            "the primary pool of the article; print the article's further "
            "statistics for this pool and write the tables with the suffix "
            f"{EXTERNAL_SUFFIX} instead of the default tables and section"
        ),
    )
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] = ()) -> None:
    """Run the analysis with the command-line flags in argv (none by
    default, so that main() called from Python runs the default analysis)."""
    args = _parse_args(argv)
    expert_responses = load_expert_responses(external_only=args.external_only)
    student_responses = load_student_responses()

    cov = coverage_summary(expert_responses)
    likert = likert_summary(expert_responses)
    wx = wilcoxon_paired(expert_responses)
    adoption = adoption_summary(expert_responses)
    iaa_data = iaa(expert_responses)
    pp = per_pattern(expert_responses)

    # Console summary for sanity checking
    if args.external_only:
        print(f"=== Expert pool: external experts only ({EXPERT_CSV.name}) ===\n")
    print("=== Coverage ===")
    print(json.dumps({k: v for k, v in cov.items() if k != "missing_pattern_track"}, indent=2))
    if cov["missing_pattern_track"]:
        print("Missing (pattern, track) cells:", cov["missing_pattern_track"])
    print("\n=== Likert ===")
    for dim, blocks in likert.items():
        for track, s in blocks.items():
            print(f"  {dim:14s} | {track:13s} | n={s['n']:3d} | "
                  f"mean={s['mean']:.2f} | median={s['median']:.1f} | sd={s['sd']:.2f}")
    print("\n=== Wilcoxon signed-rank (Functionality - Creativity, paired by evaluator+pattern) ===")
    for dim, v in wx.items():
        print(
            f"  {dim:14s} | n_pairs={v['n_pairs']:3d} | W={v['W']:.1f} | "
            f"p={v['p']:.4f} | r_rb={v['rb']:+.2f}"
        )
    print("\n=== Adoption / time saved ===")
    for track, a in adoption.items():
        print(
            f"  {track:14s} | Yes {a['yes']:>3} ({a['yes_pct']:.0f}%) | "
            f"Maybe {a['maybe']:>3} ({a['maybe_pct']:.0f}%) | No {a['no']:>3} "
            f"({a['no_pct']:.0f}%) | mean_ts={a['mean_time_saved']:.1f}%"
        )
    print("\n=== Krippendorff alpha ===")
    for dim, d in iaa_data.items():
        print(f"  {dim:14s} | items={d['items']:3d} | alpha={d['alpha']:.3f}")
    if args.external_only:
        print_external_summary(expert_responses, iaa_data, pp)
    print(f"\n=== Students: {len(student_responses)} responses, "
          f"{len({r.evaluator for r in student_responses})} evaluators ===")

    if args.external_only:
        write_external_tables(likert, wx, adoption, iaa_data, pp, cov)
        return

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)

    TAB_LIKERT.write_text(_likert_table(likert, wx), encoding="utf-8")
    TAB_ADOPTION.write_text(_adoption_table(adoption), encoding="utf-8")
    TAB_IAA.write_text(_iaa_table(iaa_data), encoding="utf-8")
    TAB_PER_PATTERN.write_text(_per_pattern_table(pp), encoding="utf-8")

    section_tex = render_section(student_responses, likert, adoption, pp, cov)
    OUT_TEX.write_text(section_tex, encoding="utf-8")

    print(f"\nWrote {OUT_TEX}")
    for p in (TAB_LIKERT, TAB_ADOPTION, TAB_IAA, TAB_PER_PATTERN):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
