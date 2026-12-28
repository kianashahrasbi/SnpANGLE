"""Time & cost table for the 48 GWAS Catalog abstracts, computed from the run's log.

Time = end-to-end per abstract (same definition as for the 95 abstracts):
  Gemini     = model call (progress bar) + the pipeline's fixed 1.5 s pause (no call needed a retry).
  MedGemma   = every attempt (failed + successful, progress bars) + the back-off waits before each retry.
  Rule-Based = the run's printed wall-clock time (rb=..., 2 decimals); Rule-Based has no progress bar.

"""
import json
import re

import pandas as pd

GEMINI_PAUSE_S = 1.5        # time.sleep(1.5) at the end of langextract_pipeline.extract_langextract
GEMINI_TOTAL_COST_USD = 0.2136  
ANSI = re.compile(r"\x1b\[[0-9;]*m")
BAR = re.compile(r"current=[\d,]+ chars[^\[\n\r]*\[(\d+):(\d+)\](WARNING)?")
WAIT = re.compile(r"Retrying in ([\d.]+)s")
ABSTRACT_DONE = re.compile(r"^\s*(lung cancer|obesity) pmid=(\d+) rb=([\d.]+)s", re.M)


def cell_text(cell):
    parts = []
    for o in cell.get("outputs", []):
        parts.append("".join(o["text"]) if "text" in o else "".join(o.get("data", {}).get("text/plain", [])))
    return ANSI.sub("", "".join(parts))


def call_times(text):
    """Attempt seconds and retry waits of one LangExtract call's log section."""
    attempts = [int(m.group(1)) * 60 + int(m.group(2)) for m in BAR.finditer(text) if not m.group(3)]
    waits = [float(w) for w in WAIT.findall(text)]
    return attempts, waits


log = cell_text(json.load(open("cost_efficiency_analysis.ipynb"))["cells"][5])

rows, start = [], 0
for done in ABSTRACT_DONE.finditer(log):
    section = log[start:done.start()]         
    start = done.end()
    gem_part, loc_part = section.split("[langextract-local] Ollama model=")
    assert gem_part.count("[langextract] Gemini model=") == 1
    gem_attempts, gem_waits = call_times(gem_part)
    loc_attempts, loc_waits = call_times(loc_part)
    assert len(gem_attempts) == 1 and not gem_waits, f"pmid {done.group(2)}: Gemini call was retried"
    assert 1 <= len(loc_attempts) <= 3 and len(loc_waits) == len(loc_attempts) - 1
    rows.append({
        "scope": done.group(1),
        "PMID": done.group(2),
        "rulebased_s": float(done.group(3)),
        "gemini_s": gem_attempts[0] + GEMINI_PAUSE_S,
        "medgemma_s": sum(loc_attempts) + sum(loc_waits),
        "medgemma_attempts": len(loc_attempts),
    })
d = pd.DataFrame(rows)
assert len(d) == 48
n = len(d)
gemini_cost = pd.Series(GEMINI_TOTAL_COST_USD / n, index=d.index)
zero = pd.Series(0.0, index=d.index)


def summarise(name, t, cost):
    return {
        "Method": name,
        "Mean time per abstract (s)": round(t.mean(), 2),
        "Median time per abstract (s)": round(t.median(), 2),
        f"Total time, {n} abstracts (min)": round(t.sum() / 60, 1),
        "Cost per abstract (USD)": round(cost.mean(), 4),
        f"Total cost, {n} abstracts (USD)": round(cost.sum(), 2),
        "Projected time, 1,000 abstracts (h)": round(t.mean() * 1000 / 3600, 2),
        "Projected cost, 1,000 abstracts (USD)": round(cost.mean() * 1000, 2),
    }


table = pd.DataFrame([
    summarise("Rule-Based", d["rulebased_s"], zero),
    summarise("LangExtract (Gemini 3.7 Flash)", d["gemini_s"], gemini_cost),
    summarise("LangExtract (MedGemma, local)", d["medgemma_s"], zero),
])
table.to_csv("predictions/timing_cost_final_table_48.csv", index=False)
print(table.set_index("Method").T.to_string())
print(f"\nMedGemma abstracts that needed at least one retry: {(d.medgemma_attempts > 1).sum()} of {n}")
