"""Final time & cost table for the paper (95 evaluation abstracts).

Sources:
  1. extraction_pipeline.ipynb, saved outputs of cells 8 (Gemini) and 10 (MedGemma): the evaluation run that
     produced the reported predictions. LangExtract printed a progress bar per call; its final [mm:ss] value is
     that call's elapsed time (whole seconds). MedGemma retries print "Retrying in X s" before the next attempt.
  2. predictions/timing_95_all_methods.csv, written by cost_time_efficiency_new.ipynb: Rule-Based wall-clock time
     and the Gemini cost estimate per abstract (same prompt, examples, abstracts and prices).

Time = end-to-end per abstract:
  Gemini   = model call + the pipeline's fixed 1.5 s pause after each call (no call needed a retry).
  MedGemma = every attempt (failed + successful) + the back-off waits before each retry.
"""
import json
import re

import pandas as pd

GEMINI_PAUSE_S = 1.5  # time.sleep(1.5) at the end of langextract_pipeline.extract_langextract
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def cell_text(cell):
    parts = []
    for o in cell.get("outputs", []):
        parts.append("".join(o["text"]) if "text" in o else "".join(o.get("data", {}).get("text/plain", [])))
    return ANSI.sub("", "".join(parts))


def parse_log(text):
    """Per abstract (one per 'Processed abstract' line): (attempt seconds, retry wait seconds)."""
    per, attempts, waits = [], [], []
    for m in re.finditer(r"current=[\d,]+ chars[^\[\n\r]*\[(\d+):(\d+)\](WARNING)?"
                         r"|Retrying in ([\d.]+)s"
                         r"|Processed abstract \d+ of \d+", text):
        if m.group(1):
            if not m.group(3):  # '[00:00]WARNING' = start render of a call that then failed; its final value follows
                attempts.append(int(m.group(1)) * 60 + int(m.group(2)))
        elif m.group(4):
            waits.append(float(m.group(4)))
        else:
            per.append((attempts, waits))
            attempts, waits = [], []
    return per


nb = json.load(open("extraction_pipeline.ipynb"))
gem = parse_log(cell_text(nb["cells"][8]))
loc = parse_log(cell_text(nb["cells"][10]))
run = pd.read_csv("predictions/timing_95_all_methods.csv")
assert len(gem) == len(loc) == len(run) == 95
assert all(len(a) == 1 and not w for a, w in gem), "a Gemini call was retried"

gemini_s = pd.Series([a[0] + GEMINI_PAUSE_S for a, _ in gem])
medgemma_s = pd.Series([sum(a) + sum(w) for a, w in loc])
n_retried = sum(len(a) > 1 for a, _ in loc)
rulebased_s = run["rulebased_seconds"]
gemini_cost = run["langextract_cost_usd"]
zero = pd.Series(0.0, index=range(95))


def summarise(name, t, cost):
    return {
        "Method": name,
        "Mean time per abstract (s)": round(t.mean(), 2),
        "Median time per abstract (s)": round(t.median(), 2),
        "Total time, 95 abstracts (min)": round(t.sum() / 60, 1),
        "Cost per abstract (USD)": round(cost.mean(), 4),
        "Total cost, 95 abstracts (USD)": round(cost.sum(), 2),
        "Projected time, 1,000 abstracts (h)": round(t.mean() * 1000 / 3600, 2),
        "Projected cost, 1,000 abstracts (USD)": round(cost.mean() * 1000, 2),
    }


table = pd.DataFrame([
    summarise("Rule-Based", rulebased_s, zero),
    summarise("LangExtract (Gemini 3.7 Flash)", gemini_s, gemini_cost),
    summarise("LangExtract (MedGemma, local)", medgemma_s, zero),
])
table.to_csv("predictions/timing_cost_final_table.csv", index=False)
print(table.set_index("Method").T.to_string())
print(f"\nMedGemma abstracts that needed at least one retry: {n_retried} of 95")
