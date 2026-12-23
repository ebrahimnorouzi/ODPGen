# GPT-5.4 reruns with a 16,384-token cap (not used in the paper)

This folder holds 33 GPT-5.4 generations of the core dataset that were run again on 23 September 2026 with `max_new_tokens = 16384`. They were run after the evaluation reported in the TGDK article and are **not** part of it.

## Why they exist

The core-dataset generations of March 2026 used an output cap of 1,024 tokens. In 45 of the 70 GPT-5.4 outputs the Turtle block is cut off by that cap (Table 4, column Cut). 33 of these 45, listed in `truncated_cells.txt` at the repository root, were rerun. The reruns show what GPT-5.4 writes for these prompts when the cap does not apply. Each cell has its `prompt.txt`, `raw_response.txt`, `metadata.json` and `ontology.ttl`, in the same layout as `outputs/`.

## What the paper uses

The paper evaluates the original March 2026 outputs, under the same 1,024-token cap as the open models. Release `v1.0-tgdk` restores them in `outputs/gpt-5.4/`:

- `raw_response.txt` and `metadata.json` are the March 2026 files (`max_new_tokens: 1024`).
- `ontology.ttl` is the Turtle recovered from `raw_response.txt` by `scripts/recover_outputs.py --apply --recover-truncated`. The 33 rerun cells' outputs start with the banner `# ODPGEN-RECOVERED-FROM-TRUNCATED-RESPONSE`: the Turtle is complete up to the last full statement, and the trailing axiom(s) are missing. For all 44 recovered files, the triple counts equal those in the evaluation records under `eval_results/odp_eval/gpt-5.4/`.
- `ontology.ttl.orig-empty` marks the 44 cells whose `ontology.ttl` was originally written as a 3-byte placeholder by an earlier version of the extractor.

The rerun files were in `outputs/gpt-5.4/` between commit `6de302d` (8 October 2026) and release `v1.0-tgdk`, and were moved to this folder then. `eval_results_gpt54_released/` holds the structural records of that earlier mix (37 originals and these 33 reruns); the article does not use them.
