#!/usr/bin/env python3
"""Per-model count of cut-off outputs: the "Cut" column of the paper's Table 4.

Walks the outputs written by ``scripts/run_generation.py``
(``ROOT/<model>/<config>/<scenario_id>/raw_response.txt``; default roots
``outputs`` (core dataset) and ``outputs_wop2026`` (WOP 2026 dataset) of this
repository) and prints, per root, one row per generating model (``--by-config``:
per model and prompting configuration) and a TOTAL row:

    n                    raw responses read
    n_cut                responses with a cut-off Turtle block: the detector
                         reports an unclosed code fence, a dropped incomplete
                         final statement, or both
    n_unclosed_fence     responses in which a code fence is opened and never
                         closed
    n_dropped_statement  responses whose extracted Turtle ends in an incomplete
                         statement, which the repair pass drops

The detector is the generation script's own (``extract_ontology`` and
``truncation_signals``), imported from ``scripts/run_generation.py`` rather than
copied, and run on every raw response without a finish reason. The experiment
on the core dataset recorded no finish reasons, so only the two text signals
measure both datasets the same way. The ``truncated`` flag that the WOP 2026
run wrote to metadata.json also counts outputs whose finish reason says they
reached the output cap (70 of 240); the ``n_truncated`` column of
``scripts/structural_table.py`` counts that flag.

The default reproduces both Cut columns of Table 4 and the totals in Table 3
and the text: 160 of the 420 outputs of the core dataset and 49 of the 240
outputs of the WOP 2026 dataset. ``outputs/gpt-5.4`` holds the March 2026
generations that the paper evaluates; ``outputs_gpt54_reruns_16k`` (33 reruns
with a 16,384-token cap, not used in the paper) is counted only if given as a
root.

    python3 scripts/cutoff_counts.py
    python3 scripts/cutoff_counts.py --by-config
    python3 scripts/cutoff_counts.py outputs_wop2026
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
RUN_GENERATION_PATH = SCRIPTS_DIR / "run_generation.py"
DEFAULT_ROOTS = ("outputs", "outputs_wop2026")
RAW_RESPONSE_NAME = "raw_response.txt"
COLUMNS = ("n", "n_cut", "n_unclosed_fence", "n_dropped_statement")


def load_run_generation():
    """Import ``scripts/run_generation.py`` by path, as ``recover_outputs.py`` does.

    Its module-level imports are standard library only and its entry point is
    guarded by ``if __name__ == "__main__"``, so importing it generates nothing
    and needs no API key.
    """
    spec = importlib.util.spec_from_file_location("odpgen_run_generation", RUN_GENERATION_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {RUN_GENERATION_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def count(rg, root: Path, by_config: bool) -> tuple[dict, int]:
    """Counters per (model, config or "ALL"), and the number of cells without a raw response."""
    groups: dict[tuple, Counter] = defaultdict(Counter)
    missing = 0
    for cell in sorted(p for p in root.glob("*/*/*") if p.is_dir()):
        raw_path = cell / RAW_RESPONSE_NAME
        if not raw_path.is_file():
            missing += 1
            continue
        raw = raw_path.read_text(encoding="utf-8", errors="replace")
        signals = rg.extract_ontology(raw, finish_reason=None).truncation_signals
        c = groups[(cell.parent.parent.name, cell.parent.name if by_config else "ALL")]
        c["n"] += 1
        c["n_cut"] += bool(signals)
        c["n_unclosed_fence"] += rg.SIGNAL_UNTERMINATED_FENCE in signals
        c["n_dropped_statement"] += rg.SIGNAL_REPAIR_DROPPED_STATEMENT in signals
    return groups, missing


def label(root: Path) -> str:
    """The root relative to the repository when it lies inside it, else as given."""
    try:
        return root.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return root.as_posix()


def print_table(name: str, groups: dict, by_config: bool, config_order: list[str]) -> None:
    keys = ["model", "config"] if by_config else ["model"]
    order = {c: i for i, c in enumerate(config_order)}
    rows, total = [], Counter()
    for (model, config), c in sorted(groups.items(), key=lambda kv: (
            kv[0][0], order.get(kv[0][1], len(order)), kv[0][1])):
        rows.append(([model, config][:len(keys)], c))
        total.update(c)
    rows.append((["TOTAL"] + [""] * (len(keys) - 1), total))
    widths = [max(len(k), *(len(names[i]) for names, _ in rows)) for i, k in enumerate(keys)]
    num_widths = [max(len(col), *(len(str(c[col])) for _, c in rows)) for col in COLUMNS]
    print(f"== {name}")
    print("  ".join([k.ljust(w) for k, w in zip(keys, widths)]
                    + [col.rjust(w) for col, w in zip(COLUMNS, num_widths)]))
    for names, c in rows:
        print("  ".join([s.ljust(w) for s, w in zip(names, widths)]
                        + [str(c[col]).rjust(w) for col, w in zip(COLUMNS, num_widths)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", type=Path, metavar="ROOT",
                    help="output directory of run_generation.py, laid out as "
                         "ROOT/<model>/<config>/<scenario_id>/ (default: "
                         + " and ".join(DEFAULT_ROOTS) + " of this repository)")
    ap.add_argument("--by-config", action="store_true", help="one row per (model, config)")
    args = ap.parse_args()

    rg = load_run_generation()
    roots = args.roots or [REPO_ROOT / r for r in DEFAULT_ROOTS]
    results = []
    for root in roots:
        groups, missing = count(rg, root, args.by_config)
        if not groups:
            sys.exit(f"no {RAW_RESPONSE_NAME} under {label(root)} "
                     f"(expected ROOT/<model>/<config>/<scenario_id>/{RAW_RESPONSE_NAME})")
        results.append((label(root), groups, missing))

    for i, (name, groups, missing) in enumerate(results):
        if i:
            print()
        print_table(name, groups, args.by_config, list(rg.CONFIG_TEMPLATE))
        if missing:
            print(f"NOTE: directories under {name} without {RAW_RESPONSE_NAME} "
                  f"(not counted): {missing}")


if __name__ == "__main__":
    main()
