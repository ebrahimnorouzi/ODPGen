#!/usr/bin/env python3
"""
cq_alt_eval.py — Two alternative CQ verification approaches vs original.

ORIGINAL  : gpt-4o-mini generates SPARQL, executed against TBox-only → pass if rows > 0
ALT-A     : Blomqvist et al. 2012 — SPARQL + synthetic ABox + expected results → compare
ALT-B     : Yes/No + justification verdict from gpt-4o-mini (no SPARQL execution)

Usage:
    OPENAI_API_KEY=sk-... python3 cq_alt_eval.py
    OPENAI_API_KEY=sk-... python3 cq_alt_eval.py --config cq-only --limit 3

Provenance: this script wrote eval/cq_verification/cq_alt_results.json on
23 April 2026. ALT-B (yesno_rate) gives the CQ verification rates of Table 5,
aggregated by scripts/functional_score.py. Only the paths below were changed
when the script was added to the repository (they pointed to a local copy of
eval_results/odp_eval and to the home directory). Rerunning it calls the OpenAI
API and fetches the current outputs from GitHub, so it will not reproduce the
April 2026 verdicts. The CQs it judges are the `cqs` field of the structural
records, which for most configurations holds prompt instructions rather than
scenario CQs (see eval/README.md).
"""

import os, re, json, time, argparse, urllib.request, traceback
from typing import Optional
import openai
import rdflib
from rdflib import Graph, OWL, RDF, RDFS

# ── Config ────────────────────────────────────────────────────────────────────
_REPO         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ODP_EVAL_DIR  = os.path.join(_REPO, "eval_results", "odp_eval")
GITHUB_RAW    = "https://raw.githubusercontent.com/ebrahimnorouzi/ODPGen/main/outputs"
MODEL         = "gpt-4o-mini"
OUT_JSON      = os.path.join(_REPO, "eval", "cq_verification", "cq_alt_results.json")
OUT_CSV       = os.path.join(_REPO, "eval", "cq_verification", "cq_alt_comparison.csv")

ALL_MODELS  = [
    "gpt-5.4",
    "gemini-3.1-pro-preview",
    "meta-llama_Llama-3.1-8B-Instruct",
    "meta-llama_Llama-2-70b-chat-hf",
    "mistralai_Mistral-7B-Instruct-v0.3",
    # bloomz excluded — all unparseable
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def fetch_ttl(model: str, config: str, odp_id: str) -> Optional[str]:
    url = f"{GITHUB_RAW}/{model}/{config}/{odp_id}/ontology.ttl"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return None

def ontology_summary(ttl: str) -> str:
    g = Graph()
    try:
        g.parse(data=ttl, format="turtle")
    except Exception:
        return "(unparseable)"
    ns_to_pfx = {str(ns): p for p, ns in g.namespaces() if p}
    def qn(uri):
        for ns, pfx in sorted(ns_to_pfx.items(), key=lambda x: -len(x[0])):
            if uri.startswith(ns):
                return f"{pfx}:{uri[len(ns):]}"
        return f"<{uri}>"
    def terms(subj_iter):
        return sorted({qn(str(s)) for s in subj_iter
                       if not str(s).startswith("http://www.w3.org/")})
    classes   = terms(list(g.subjects(RDF.type, OWL.Class)) + list(g.subjects(RDF.type, RDFS.Class)))
    obj_props = terms(g.subjects(RDF.type, OWL.ObjectProperty))
    dat_props = terms(g.subjects(RDF.type, OWL.DatatypeProperty))
    used_pfx  = {t.split(":")[0] for t in classes+obj_props+dat_props
                 if ":" in t and not t.startswith("<")}
    pfx_lines = "\n".join(f"PREFIX {p}: <{ns}>"
                          for ns, p in sorted(ns_to_pfx.items()) if p in used_pfx)
    return (f"PREFIX declarations:\n{pfx_lines}\n\n"
            f"Classes: {', '.join(classes) or 'none'}\n"
            f"Object properties: {', '.join(obj_props) or 'none'}\n"
            f"Datatype properties: {', '.join(dat_props) or 'none'}")

def call_llm(prompt: str, system: str = "", max_tokens: int = 800) -> str:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=msgs, max_tokens=max_tokens, temperature=0)
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(3)
    return "ERROR: failed after 3 attempts"

def prepend_prefixes(sparql: str, g: Graph) -> str:
    ns_map = {str(p): str(ns) for p, ns in g.namespaces() if p}
    declared = set(re.findall(r"PREFIX\s+(\w+)\s*:", sparql, re.IGNORECASE))
    used = set(re.findall(r"\b(\w+):[A-Za-z_]", sparql))
    for pfx in sorted(used - declared - {"http", "https", "xsd"}):
        if pfx in ns_map:
            sparql = f"PREFIX {pfx}: <{ns_map[pfx]}>\n" + sparql
    return sparql

# ── ORIGINAL (reproduced) ─────────────────────────────────────────────────────
def original_verify(cq: str, ttl: str) -> dict:
    """Reproduce original: SPARQL-only, run against TBox, pass = rows > 0."""
    summary = ontology_summary(ttl)
    prompt = (
        "Write a SPARQL SELECT query to answer the competency question against the ontology.\n\n"
        f"=== ONTOLOGY ===\n{summary}\n=== END ===\n\n"
        f"Competency question: {cq}\n\n"
        "STRICT RULES: only use classes/properties listed above. "
        "Output ONLY the raw SPARQL. Use SELECT ... WHERE {{ ... }} LIMIT 10."
    )
    raw = call_llm(prompt, system="Output only a valid SPARQL query.", max_tokens=400)
    raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\n?```$", "", raw).strip()
    sparql = re.sub(r"\bLIMIT\s+(\d+)\s*\.\s*$", r"LIMIT \1", raw).strip()

    g = Graph()
    try:
        g.parse(data=ttl, format="turtle")
    except Exception as e:
        return {"status": "parse_error", "error": str(e), "sparql": sparql}

    sparql_fixed = prepend_prefixes(sparql, g)
    try:
        rows = list(g.query(sparql_fixed))
        status = "pass" if rows else "fail"
        return {"status": status, "result_count": len(rows), "sparql": sparql}
    except Exception as e:
        return {"status": "fail", "sparql_error": str(e), "sparql": sparql}

# ── ALT-A: BLOMQVIST ──────────────────────────────────────────────────────────
def blomqvist_verify(cq: str, ttl: str) -> dict:
    """
    Blomqvist et al. 2012 methodology:
    1. Generate SPARQL from CQ
    2. Generate synthetic ABox test data (Turtle) that should satisfy the CQ
    3. State expected results
    4. Run SPARQL on TBox + ABox
    5. Pass if actual results match expected (non-empty)
    """
    summary = ontology_summary(ttl)

    # Step 1: SPARQL
    sparql_prompt = (
        "Write a SPARQL SELECT query to answer the competency question against the ontology.\n\n"
        f"=== ONTOLOGY ===\n{summary}\n=== END ===\n\n"
        f"Competency question: {cq}\n\n"
        "STRICT RULES: only use classes/properties listed above. "
        "Output ONLY the raw SPARQL. Use SELECT ... WHERE {{ ... }} LIMIT 10."
    )
    raw_sparql = call_llm(sparql_prompt, system="Output only a valid SPARQL query.", max_tokens=400)
    raw_sparql = re.sub(r"^```[a-z]*\n?", "", raw_sparql, flags=re.IGNORECASE)
    raw_sparql = re.sub(r"\n?```$", "", raw_sparql).strip()
    sparql = re.sub(r"\bLIMIT\s+(\d+)\s*\.\s*$", r"LIMIT \1", raw_sparql).strip()

    # Step 2: Synthetic ABox + expected results
    abox_prompt = (
        "You are given an OWL ontology schema and a SPARQL query. "
        "Generate minimal RDF/Turtle test data (ABox instances) such that the SPARQL query returns at least one result.\n\n"
        f"=== ONTOLOGY SCHEMA ===\n{summary}\n=== END SCHEMA ===\n\n"
        f"SPARQL query:\n{sparql}\n\n"
        f"Competency question: {cq}\n\n"
        "Instructions:\n"
        "1. Create 2-4 named individuals using the ontology's classes and properties.\n"
        "2. Use the same namespace prefixes as the ontology.\n"
        "3. The instances must make the SPARQL query return at least one result.\n"
        "4. After the Turtle, on a new line write: EXPECTED: <short description of expected result>\n\n"
        "Output format:\n"
        "```turtle\n"
        "<turtle triples here>\n"
        "```\n"
        "EXPECTED: <what the query should return>"
    )
    abox_raw = call_llm(abox_prompt, max_tokens=600)

    # Extract turtle block
    turtle_match = re.search(r"```(?:turtle|ttl)?\n(.*?)```", abox_raw, re.DOTALL | re.IGNORECASE)
    abox_turtle = turtle_match.group(1).strip() if turtle_match else ""
    expected_match = re.search(r"EXPECTED:\s*(.+)", abox_raw)
    expected = expected_match.group(1).strip() if expected_match else "at least one result"

    if not abox_turtle:
        return {"status": "no_abox", "sparql": sparql, "abox_raw": abox_raw[:200]}

    # Step 3: Merge TBox + ABox and run query
    combined_ttl = ttl + "\n\n" + abox_turtle
    g = Graph()
    try:
        g.parse(data=combined_ttl, format="turtle")
    except Exception:
        # Try parsing ABox separately and merging graphs
        g = Graph()
        try:
            g.parse(data=ttl, format="turtle")
        except Exception as e:
            return {"status": "parse_error", "error": str(e), "sparql": sparql}
        try:
            g2 = Graph()
            g2.parse(data=abox_turtle, format="turtle")
            for triple in g2:
                g.add(triple)
        except Exception as e:
            return {"status": "abox_parse_error", "error": str(e), "sparql": sparql, "abox": abox_turtle[:200]}

    sparql_fixed = prepend_prefixes(sparql, g)
    try:
        rows = list(g.query(sparql_fixed))
        status = "pass" if rows else "fail"
        return {
            "status": status,
            "result_count": len(rows),
            "expected": expected,
            "sparql": sparql,
            "abox_used": abox_turtle[:300],
        }
    except Exception as e:
        return {"status": "fail", "sparql_error": str(e), "sparql": sparql, "abox_used": abox_turtle[:300]}

# ── ALT-B: YES/NO VERDICT ────────────────────────────────────────────────────
def yesno_verify(cq: str, ttl: str) -> dict:
    """
    Yes/No + justification verdict from gpt-4o-mini.
    Model reads TBox and judges whether ontology can model/answer the CQ.
    """
    prompt = (
        "You are an ontology engineering expert.\n\n"
        "Given the OWL ontology below and a competency question (CQ), decide whether "
        "the ontology's schema (TBox) provides sufficient classes and properties to model "
        "and answer the CQ.\n\n"
        "Reasoning rules:\n"
        "- Use the ontology schema to reason over class and property structure.\n"
        "- You may use OWL/RDFS entailments: subclass reasoning, domain/range reasoning, restrictions.\n"
        "- Do NOT require instance data (ABox) to exist — judge schema adequacy only.\n"
        "- Mark as Yes if the schema can express the concepts needed for the CQ.\n"
        "- Mark as No only if key classes or properties are missing.\n\n"
        f"Ontology:\n{ttl[:6000]}\n\n"
        f"Competency question: {cq}\n\n"
        "Output format (follow exactly):\n"
        "Answer: Yes/No\n"
        "Justification: <one sentence>\n"
        "SPARQL: <SELECT query using ontology prefixes/classes>"
    )
    raw = call_llm(prompt, max_tokens=500)

    answer_match = re.search(r"Answer:\s*(Yes|No)", raw, re.IGNORECASE)
    answer = answer_match.group(1).capitalize() if answer_match else "Unknown"
    just_match = re.search(r"Justification:\s*(.+?)(?:\n|SPARQL:)", raw, re.DOTALL)
    justification = just_match.group(1).strip() if just_match else ""
    sparql_match = re.search(r"SPARQL:\s*(SELECT.+)", raw, re.DOTALL | re.IGNORECASE)
    sparql = sparql_match.group(1).strip() if sparql_match else ""

    status = "pass" if answer == "Yes" else "fail"
    return {"status": status, "answer": answer, "justification": justification[:200], "sparql": sparql[:400], "raw": raw[:600]}

# ── Main runner ───────────────────────────────────────────────────────────────
def run_eval(args):
    configs  = [args.config] if args.config else ["cq-only"]
    models   = args.models if args.models else ALL_MODELS
    odp_ids  = sorted([f.replace(".json","")
                       for f in os.listdir(f"{ODP_EVAL_DIR}/gpt-5.4/cq-only")
                       if f.endswith(".json")])
    if args.limit:
        odp_ids = odp_ids[:args.limit]

    all_results = []

    for model in models:
        for config in configs:
            for odp_id in odp_ids:
                json_path = f"{ODP_EVAL_DIR}/{model}/{config}/{odp_id}.json"
                if not os.path.exists(json_path):
                    continue
                with open(json_path) as f:
                    orig_data = json.load(f)

                # Skip unparseable
                if "error" in orig_data.get("ontometrics", {}):
                    print(f"  SKIP (parse error): {model}/{config}/{odp_id}")
                    continue

                # Get CQs from original JSON
                cqs = orig_data.get("cqs", [])
                if not cqs:
                    print(f"  SKIP (no CQs): {model}/{config}/{odp_id}")
                    continue

                # Fetch TTL from GitHub
                print(f"\n[{model}/{config}/{odp_id}] fetching TTL...", end=" ", flush=True)
                ttl = fetch_ttl(model, config, odp_id)
                if not ttl:
                    print("FAILED (no TTL)")
                    continue
                print(f"ok ({len(ttl)} chars)")

                # Original pass rate from existing JSON
                orig_cqv = orig_data.get("cq_verification", {})
                orig_pass = orig_cqv.get("cqs_passed", 0) or 0
                orig_total = orig_cqv.get("cqs_total", 0) or 0
                orig_rate = round(orig_pass / orig_total, 3) if orig_total else None

                # Run alternatives on each CQ
                orig_alt_results, blomqvist_results, yesno_results = [], [], []

                for i, cq in enumerate(cqs):
                    print(f"  CQ {i+1}/{len(cqs)}: {cq[:50]}...", flush=True)

                    # Original (reproduced)
                    print(f"    → original...", end=" ", flush=True)
                    r_orig = original_verify(cq, ttl)
                    orig_alt_results.append(r_orig)
                    print(r_orig["status"])

                    # Alt-A Blomqvist
                    print(f"    → blomqvist...", end=" ", flush=True)
                    r_blom = blomqvist_verify(cq, ttl)
                    blomqvist_results.append(r_blom)
                    print(r_blom["status"])

                    # Alt-B Yes/No
                    print(f"    → yesno...", end=" ", flush=True)
                    r_yn = yesno_verify(cq, ttl)
                    yesno_results.append(r_yn)
                    print(r_yn["status"])

                    time.sleep(0.5)

                def pass_rate(results):
                    passed = sum(1 for r in results if r["status"] == "pass")
                    return round(passed / len(results), 3) if results else None

                entry = {
                    "model": model, "config": config, "odp_id": odp_id,
                    "cqs_count": len(cqs),
                    "original_stored_rate": orig_rate,
                    "original_reproduced_rate": pass_rate(orig_alt_results),
                    "blomqvist_rate": pass_rate(blomqvist_results),
                    "yesno_rate": pass_rate(yesno_results),
                    "details": {
                        "original_reproduced": orig_alt_results,
                        "blomqvist": blomqvist_results,
                        "yesno": yesno_results,
                    }
                }
                all_results.append(entry)
                print(f"  → orig_stored={orig_rate}  orig_repro={pass_rate(orig_alt_results)}  "
                      f"blomqvist={pass_rate(blomqvist_results)}  yesno={pass_rate(yesno_results)}")

    # Save full JSON (append mode merges with existing)
    if args.append and os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            existing = json.load(f)
        # Remove any existing entries for same model/config/id combos
        keys = {(e["model"],e["config"],e["odp_id"]) for e in all_results}
        existing = [e for e in existing if (e["model"],e["config"],e["odp_id"]) not in keys]
        all_results = existing + all_results
    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nFull results → {OUT_JSON}")

    # Save CSV summary
    lines = ["model,config,odp_id,cqs,orig_stored,orig_repro,blomqvist,yesno"]
    for e in all_results:
        lines.append(",".join(str(x) for x in [
            e["model"], e["config"], e["odp_id"], e["cqs_count"],
            e["original_stored_rate"], e["original_reproduced_rate"],
            e["blomqvist_rate"], e["yesno_rate"]
        ]))
    with open(OUT_CSV, "w") as f:
        f.write("\n".join(lines))
    print(f"CSV summary   → {OUT_CSV}")

    # Print aggregate comparison
    print("\n" + "="*80)
    print("AGGREGATE COMPARISON (avg pass rate across all model/config/id combos)")
    print("="*80)
    def agg(key):
        vals = [e[key] for e in all_results if e[key] is not None]
        return round(sum(vals)/len(vals), 3) if vals else "N/A"
    print(f"  Original (stored in JSONs)  : {agg('original_stored_rate')}")
    print(f"  Original (reproduced)       : {agg('original_reproduced_rate')}")
    print(f"  Alt-A Blomqvist (ABox+SPARQL): {agg('blomqvist_rate')}")
    print(f"  Alt-B Yes/No verdict        : {agg('yesno_rate')}")

    print("\nPER-MODEL BREAKDOWN")
    print(f"{'Model':<42} {'orig':>6} {'repro':>6} {'blom':>6} {'yesno':>6}")
    print("-"*65)
    for m in ALL_MODELS:
        rows = [e for e in all_results if e["model"] == m]
        if not rows:
            continue
        def magg(key):
            vals = [e[key] for e in rows if e[key] is not None]
            return f"{sum(vals)/len(vals):.3f}" if vals else "N/A"
        print(f"{m:<42} {magg('original_stored_rate'):>6} {magg('original_reproduced_rate'):>6} "
              f"{magg('blomqvist_rate'):>6} {magg('yesno_rate'):>6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="cq-only",
                        help="Which config to test (default: cq-only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit to first N ODP IDs (for quick testing)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Restrict to specific models (space-separated)")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing results JSON instead of overwriting")
    args = parser.parse_args()
    run_eval(args)
