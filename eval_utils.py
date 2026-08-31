import re
from collections import defaultdict
import numpy as np
import pandas as pd

SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def extract_numeric_value(text):
    """Parse a free-text numeric expression into a comparable value."""
    if not isinstance(text, str):
        return None
    text = text.lower().strip()

    # normalize lookalike symbols to plain ASCII: multiplication signs -> 'x',
    # middle dot -> decimal point, unicode minus/en-dash -> '-'
    for old, new in [('×', 'x'), ('*', 'x'), ('·', '.'), ('−', '-'), ('–', '-')]:
        text = text.replace(old, new)
    # convert superscript digits into regular digits
    text = text.translate(SUPERSCRIPTS)

    # scientific notation written as "a x 10^b" or "a x 10(b)" -> a * 10**b
    m = re.search(r'([+-]?\d*\.?\d+)\s*x\s*10\s*(?:\^|\()\s*([+-]?\d+)\)?', text)
    if m:
        return float(m.group(1)) * (10 ** int(m.group(2)))

    # same, but without a caret/paren around the exponent, e.g. "9.10 x 10-8"
    # -- the form left behind when a source's "10<sup>-8</sup>" gets stripped
    # of its markup. Must come before the bare (mantissa-less) power-of-ten
    # case below, or the mantissa here would be silently discarded.
    m = re.search(r'([+-]?\d*\.?\d+)\s*x\s*10\s*-\s*(\d+)\b', text)
    if m:
        return float(m.group(1)) * (10 ** -int(m.group(2)))

    # already in Python/e-notation form, e.g. "1.5e-8"
    m = re.search(r'([+-]?\d*\.?\d+e[-+]?\d+)', text)
    if m:
        return float(m.group(1))

    # bare power of ten, e.g. "10^-5" or "10(-5)" -> 10**b
    m = re.search(r'10\s*(?:\^|\()\s*([+-]?\d+)\)?', text)
    if m:
        return 10 ** int(m.group(1))

    # power of ten written without a caret, e.g. "10 - 5" meaning 10^-5
    m = re.search(r'\b10\s*-\s*(\d+)\b', text)
    if m:
        return 10 ** (-int(m.group(1)))

    # range written as "a < x < b" -> return as (low, high) tuple
    m = re.search(
        r'(\d*\.?\d+(?:e[-+]?\d+)?)\s*<\s*[a-z]?\s*<\s*(\d*\.?\d+(?:e[-+]?\d+)?)', text)
    if m:
        return (float(m.group(1)), float(m.group(2)))

    # range written as "a - b" -> (low, high) tuple;
    # negative lookbehind avoids misreading the '-' in e-notation exponents (e.g. "1e-8")
    m = re.search(r'(?<!e)(?<!e-)(\d*\.?\d+)\s*-\s*(\d*\.?\d+)', text)
    if m:
        return (float(m.group(1)), float(m.group(2)))

    # range written as "a to b" -> (low, high) tuple
    m = re.search(
        r'(\d*\.?\d+(?:e[-+]?\d+)?)\s*to\s*(\d*\.?\d+(?:e[-+]?\d+)?)', text)
    if m:
        return (float(m.group(1)), float(m.group(2)))

    # inequality, e.g. "<0.05" or ">=1.2" -> the bare value, operator discarded
    m = re.search(r'([<>]=?)\s*(\d*\.?\d+(?:e[-+]?\d+)?)', text)
    if m:
        return float(m.group(2))

    # fallback: grab the first plain number found anywhere in the text
    m = re.search(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?', text)
    if m:
        return float(m.group(0))
    # nothing numeric found at all
    return None


def get_scalar_value(value):
    """Collapse extract_numeric_value()'s output to a single float for comparison.
    A range tuple (low, high) becomes its midpoint; a plain float passes through
    unchanged.
    """
    if value is None:
        return None
    if isinstance(value, tuple):
        return (float(value[0]) + float(value[1])) / 2.0
    return float(value)


def clean_values(df, source_col, new_col, dropna=False):
    df = df.copy()

    df[new_col] = (
        df[source_col]
        .apply(extract_numeric_value)
        .apply(get_scalar_value)
    )

    # remove rows where the new column is NaN
    if dropna:
        df = df.dropna(subset=[new_col])

    return df


def normalize_p(p):
    """Strip common prefixes ("p<", "p=") from a p-value string and parse it to a float,
    falling back to extract_numeric_value() (via get_scalar_value() to collapse any
    range into its midpoint) for anything not a plain number."""
    if pd.isna(p):
        return None
    p = str(p).strip().replace("p<", "").replace("p=", "").replace("P<", "").replace("P=", "")
    try:
        return float(p)
    except Exception:
        return get_scalar_value(extract_numeric_value(p))


def normalize_or(orv):
    """Strip common prefixes ("or=") from an OR string and parse it to a float,
    falling back to extract_numeric_value() (via get_scalar_value() to collapse any
    range into its midpoint) for anything not a plain number."""
    if pd.isna(orv):
        return None
    orv = str(orv).strip().replace("or=", "").replace("OR=", "")
    try:
        return float(orv)
    except Exception:
        return get_scalar_value(extract_numeric_value(orv))


def to_int_or_none(val):
    """Parse a raw PatientSize/ControlSize field (e.g. '2,140') into an int,
    stripping thousands separators. Returns None for missing/unparsable values."""
    if val in (None, ""):
        return None
    try:
        return int(str(val).replace(",", "").strip())
    except ValueError:
        return None


def compute_cohort_size(patient_size, control_size):
    """Sum PatientSize + ControlSize into a single CohortSize. Returns '' if
    neither is present, otherwise treats a missing side as 0."""
    p, c = to_int_or_none(patient_size), to_int_or_none(control_size)
    if p is None and c is None:
        return ""
    return (p or 0) + (c or 0)


def equal_numeric(a, b):
    """Compare two numeric-ish values for equality. None == None counts as a match"""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def approx_equal_p(a, b, max_ratio=2.0):
    """Looser P-value comparison for ground truth curated independently of the text
    being scored (e.g. GWAS Catalog values, which are frequently rounded to fewer
    significant digits than a paper's own abstract, or sourced from a full-text table
    rather than the abstract). Unlike equal_numeric(), a match only requires the two
    values to be on the same order of magnitude (ratio <= max_ratio), not bit-identical.
    Not a substitute for equal_numeric() when GT is transcribed verbatim from the same
    text being scored (e.g. the SNPPhenA-based intrinsic eval) -- there, exact match is
    the correct standard and this would only mask real errors."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if a == 0 or b == 0:
        return a == b
    lo, hi = sorted((abs(a), abs(b)))
    return hi / lo <= max_ratio


def normalize_ethnicity(s):
    """Lowercase and collapse whitespace so free-text ethnicity strings compare consistently."""
    if not isinstance(s, str) or not s.strip():
        return None
    return re.sub(r'\s+', ' ', s.strip().lower())


def ethnicity_match(g, p):
    """Credit a match if the prediction matches at least one of the individual ethnicity
    labels annotated in the GT. Matches are whole-word (\\b-bounded), not substring
    containment -- a plain substring check would let a prediction like "Caucasian" wrongly
    match a GT label of "Asian", since "asian" is literally a substring of "caucasian"."""
    ng, np_ = normalize_ethnicity(g), normalize_ethnicity(p)
    if ng is None or np_ is None:
        return False
    labels = [t.strip() for t in ng.split(',') if len(t.strip()) > 2]
    return any(re.search(rf'\b{re.escape(label)}\b', np_) for label in labels)


# One entry per <SNP, P-value, OR> row, grouped by abstract (PMID).
def build_index(df):
    """Group association rows by abstract (PMID) into (snp, pvalue, or, row) tuples,
    ready for match_associations() to compare per-abstract."""
    index = defaultdict(list)
    for _, row in df.iterrows():
        pmid = row["PMID"]
        snp = str(row["SNP"]).strip().lower() if pd.notna(row["SNP"]) else None
        pval = normalize_p(row.get("pvalues"))
        orv = normalize_or(row.get("orvalues"))
        index[pmid].append((snp, pval, orv, row))
    return index


def match_associations(gt_list, pred_list, p_cmp=equal_numeric):
    """Match one abstract's GT associations against its predicted associations at two
    levels: strict (SNP + P + OR) and primary (SNP + P). Matching is greedy first-match —
    each predicted row can be consumed by at most one GT row per level, so duplicate
    predictions don't inflate the match count.

    `p_cmp` controls how P-values are compared (default: exact equality via
    equal_numeric). Pass approx_equal_p to tolerate rounding when GT wasn't transcribed
    verbatim from the text being scored."""

    # --- Strict match: SNP + P + OR ---
    used_pred_strict = set()
    strict_matched = []
    unmatched_gt = []
    used_pred_primary = set()
    primary_matched = []

    for g_snp, g_p, g_or, g_row in gt_list:
        found = False
        for j, (p_snp, p_p, p_or, p_row) in enumerate(pred_list):
            if j in used_pred_strict:
                continue
            if (g_snp == p_snp and
                p_cmp(g_p, p_p) and
                equal_numeric(g_or, p_or)):
                used_pred_strict.add(j)
                strict_matched.append((g_row, p_row))
                found = True
                break
        if not found:
            unmatched_gt.append(g_row)

    unmatched_pred = [pred_list[j][3] for j in range(len(pred_list))
                      if j not in used_pred_strict]

    # --- Primary match: SNP + P ---
    for g_snp, g_p, g_or, g_row in gt_list:
        for j, (p_snp, p_p, p_or, p_row) in enumerate(pred_list):
            if j in used_pred_primary:
                continue
            if g_snp == p_snp and p_cmp(g_p, p_p):
                used_pred_primary.add(j)
                primary_matched.append((g_row, p_row))
                break

    return (primary_matched, strict_matched,
            unmatched_gt, unmatched_pred)


def prf(n_match, n_gt, n_pred):
    p = n_match / n_pred if n_pred > 0 else 0.0
    r = n_match / n_gt if n_gt > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate(gt_df, pred_df, p_cmp=equal_numeric):
    """Run match_associations() per abstract and aggregate into macro (per-abstract mean)
    and micro (global pooled counts) primary/strict precision/recall/F1.

    `p_cmp` is forwarded to match_associations() -- see its docstring."""
    gt_idx = build_index(gt_df)
    pred_idx = build_index(pred_df)
    all_pmids = sorted(set(gt_idx.keys()) | set(pred_idx.keys()))

    rows = []
    macro_primary = []
    macro_strict = []
    m_gt = m_pred = m_match_p = m_match_s = 0

    for pmid in all_pmids:
        gt_list = gt_idx.get(pmid, [])
        pred_list = pred_idx.get(pmid, [])

        (primary_matched, strict_matched,
            unmatched_gt, unmatched_pred) = match_associations(gt_list, pred_list, p_cmp=p_cmp)

        # Primary-level (SNP + P only) unmatched rows, derived from primary_matched rather
        # than re-running match_associations -- needed for qualitative error analysis
        # (build_failure_case_table), since strict-level unmatched_gt/unmatched_pred above
        # also flags rows that only fail on OR, which isn't what "missed"/"extra" means at
        # the paper's primary <SNP, P-value> granularity.
        matched_gt_names_primary = {g.name for g, _ in primary_matched}
        matched_pred_names_primary = {p.name for _, p in primary_matched}
        unmatched_gt_primary = [g_row for (_, _, _, g_row) in gt_list
                                 if g_row.name not in matched_gt_names_primary]
        unmatched_pred_primary = [p_row for (_, _, _, p_row) in pred_list
                                   if p_row.name not in matched_pred_names_primary]

        n_gt = len(gt_list)
        n_pred = len(pred_list)
        n_prim = len(primary_matched)
        n_strict = len(strict_matched)

        primary_p, primary_r, primary_f = prf(n_prim, n_gt, n_pred)
        strict_p, strict_r, strict_f = prf(n_strict, n_gt, n_pred)

        macro_primary.append((primary_p, primary_r, primary_f))
        macro_strict.append((strict_p, strict_r, strict_f))

        m_gt += n_gt
        m_pred += n_pred
        m_match_p += n_prim
        m_match_s += n_strict

        rows.append({
            "PMID": pmid, "gt_assoc": n_gt, "pred_assoc": n_pred,
            "matched_strict": n_strict,
            "unmatched_gt_rows": len(unmatched_gt),
            "unmatched_pred_rows": len(unmatched_pred),
            "precision_strict": round(strict_p, 4),
            "recall_strict": round(strict_r, 4),
            "f1_strict": round(strict_f, 4),
            "unmatched_gt_details": unmatched_gt,
            "unmatched_pred_details": unmatched_pred,
            "unmatched_gt_primary_details": unmatched_gt_primary,
            "unmatched_pred_primary_details": unmatched_pred_primary,
        })

    results_df = pd.DataFrame(rows)

    def avg(scores):
        arr = np.array(scores)
        return {"precision": float(arr[:, 0].mean()), "recall": float(arr[:, 1].mean()), "f1": float(arr[:, 2].mean())}

    macro = {"primary": avg(macro_primary), "strict": avg(macro_strict)}

    primary_p_micro, primary_r_micro, primary_f_micro = prf(m_match_p, m_gt, m_pred)
    strict_p_micro, strict_r_micro, strict_f_micro = prf(m_match_s, m_gt, m_pred)
    micro = {
        "primary": {"precision": primary_p_micro, "recall": primary_r_micro, "f1": primary_f_micro},
        "strict": {"precision": strict_p_micro, "recall": strict_r_micro, "f1": strict_f_micro},
    }

    return results_df, macro, micro


def evaluate_per_class(gt_df, pred_df):
    """Precision/recall/F1 for SNPID, Pvalue, and OR individually, pooled across all
    abstracts. Each GT value can be matched by at most one predicted value."""

    gt_idx    = build_index(gt_df)
    pred_idx  = build_index(pred_df)
    all_pmids = sorted(set(gt_idx.keys()) | set(pred_idx.keys()))

    counts = {
        "SNPID":  {"gt": 0, "pred": 0, "match": 0},
        "Pvalue": {"gt": 0, "pred": 0, "match": 0},
        "OR":     {"gt": 0, "pred": 0, "match": 0},
    }

    def is_present(v):
        """True if v is a real value, not None and not a float NaN."""
        return v is not None and not (isinstance(v, float) and np.isnan(v))

    def match_field(gt_vals, pred_vals, compare_fn):
        used_pred = set()
        matches = 0
        for g_val in gt_vals:
            for j, p_val in enumerate(pred_vals):
                if j in used_pred:
                    continue
                if compare_fn(g_val, p_val):
                    used_pred.add(j)
                    matches += 1
                    break
        return matches

    for pmid in all_pmids:
        gt_list   = gt_idx.get(pmid, [])
        pred_list = pred_idx.get(pmid, [])

        # SNPs
        gt_snps   = [g for g, _, _, _ in gt_list   if is_present(g)]
        pred_snps = [p for p, _, _, _ in pred_list if is_present(p)]
        counts["SNPID"]["gt"]    += len(gt_snps)
        counts["SNPID"]["pred"]  += len(pred_snps)
        counts["SNPID"]["match"] += match_field(gt_snps, pred_snps, lambda a, b: a == b)

        # P-values
        gt_pvals   = [p for _, p, _, _ in gt_list   if is_present(p)]
        pred_pvals = [p for _, p, _, _ in pred_list if is_present(p)]
        counts["Pvalue"]["gt"]    += len(gt_pvals)
        counts["Pvalue"]["pred"]  += len(pred_pvals)
        counts["Pvalue"]["match"] += match_field(gt_pvals, pred_pvals, equal_numeric)

        # ORs
        gt_ors   = [o for _, _, o, _ in gt_list   if is_present(o)]
        pred_ors = [o for _, _, o, _ in pred_list if is_present(o)]
        counts["OR"]["gt"]    += len(gt_ors)
        counts["OR"]["pred"]  += len(pred_ors)
        counts["OR"]["match"] += match_field(gt_ors, pred_ors, equal_numeric)

    class_scores = {}
    for cls, c in counts.items():
        p, r, f1 = prf(c["match"], c["gt"], c["pred"])
        class_scores[cls] = {"precision": p, "recall": r, "f1": f1, "gt": c["gt"], "pred": c["pred"], "match": c["match"]}

    return class_scores


_ALLELE_SUFFIX_RE = re.compile(r'^(rs\d+)[gcta]$')


def _snp_base(snp):
    """Strip a trailing single-nucleotide allele suffix (e.g. 'rs5770917c' -> 'rs5770917'),
    mirroring the paper's own note that authors often append G/C/T/A to an rsID and its
    documented failure case (Table 4: annotators matched 'rs5770917C' while the system
    detected bare 'rs5770917'). Used only to flag likely allele-suffix mismatches in the
    qualitative failure table, not for scoring."""
    if not snp:
        return snp
    m = _ALLELE_SUFFIX_RE.match(snp)
    return m.group(1) if m else snp


def build_failure_case_table(gt_df, pred_df, method_name,
                              gt_evidence_col="SentenceText", gt_abstract_col="AbstractText",
                              pred_evidence_col="EvidenceSentence"):
    """Qualitative per-association failure table at the primary <SNP, P-value> level --
    the modern analogue of the original paper's Table 4 (failed extraction cases).

    One row per false negative (a GT association the method missed) and one row per false
    positive (an association the method reported that isn't in GT), each carrying the
    evidence sentence so the case can be read and categorized by hand. Every FN is also
    auto-tagged with a likely `reason`, using the same distinctions the paper itself drew:
      - "duplicate GT row for an already-matched association" -- not a real extraction
        error: SNPPhenA_mod has one row per *supporting sentence*, so the same <SNP,
        P-value> association can appear several times per abstract, but a correct
        extractor only needs to report it once. Primary-level matching is greedy
        one-to-one, so once the single predicted row satisfies the first duplicate GT
        row, every further duplicate is left "unmatched" even though the value was
        genuinely and correctly extracted -- this tag catches that artifact so it isn't
        miscounted as a coupling error.
      - "P-value mismatch on same SNP"    -- the SNP was found in this abstract's
        predictions but coupled to a genuinely different P-value (a coupling/
        normalization error, e.g. Table 4's rs2254298/rs53576 mis-coupling case).
      - "allele-suffixed SNP mismatch"    -- the SNP was found but missing/carrying a
        trailing allele letter the GT form has/lacks (e.g. Table 4's rs5770917C case).
      - "SNP not detected at all"         -- no trace of the SNP anywhere in this
        abstract's predictions (covers both outright misses and cases where the authors
        named the SNP a different way entirely, e.g. Table 4's S19W vs rs3135506 case --
        that distinction still needs a human to read the evidence sentence).

    `gt_df`/`pred_df` must already be in the same prepped form `evaluate()` expects
    (renamed to PMID/SNP, with `pvalues`/`orvalues` added by clean_values()) -- pass
    whatever you already hand to `evaluate()`.
    """
    results_df, _, _ = evaluate(gt_df, pred_df)
    pred_idx = build_index(pred_df)

    rows = []
    for _, r in results_df.iterrows():
        pmid = r["PMID"]
        pred_snp_list = pred_idx.get(pmid, [])

        for g_row in r["unmatched_gt_primary_details"]:
            g_snp_raw = g_row.get("SNP")
            g_snp = str(g_snp_raw).strip().lower() if pd.notna(g_snp_raw) else None
            g_base = _snp_base(g_snp)

            same_snp_preds = [p_p for p_snp, p_p, _, _ in pred_snp_list if p_snp == g_snp]
            same_base_preds = [p_snp for p_snp, _, _, _ in pred_snp_list
                                if p_snp and _snp_base(p_snp) == g_base and p_snp != g_snp]
            g_p_value = g_row.get("pvalues")

            if same_snp_preds and any(equal_numeric(g_p_value, p_p) for p_p in same_snp_preds):
                reason = "duplicate GT row for an already-matched association"
            elif same_snp_preds:
                reason = "P-value mismatch on same SNP"
            elif same_base_preds:
                reason = "allele-suffixed SNP mismatch"
            else:
                reason = "SNP not detected at all"

            rows.append({
                "method": method_name, "PMID": pmid, "type": "FN (missed)",
                "SNP": g_snp_raw, "GT_Pvalue": g_p_value,
                "Pred_Pvalue_same_SNP": same_snp_preds or None,
                "reason": reason,
                "EvidenceSentence": g_row.get(gt_evidence_col),
                "AbstractText": g_row.get(gt_abstract_col),
            })

        for p_row in r["unmatched_pred_primary_details"]:
            rows.append({
                "method": method_name, "PMID": pmid, "type": "FP (extra)",
                "SNP": p_row.get("SNP"), "GT_Pvalue": None,
                "Pred_Pvalue_same_SNP": p_row.get("pvalues"),
                "reason": "predicted association not present in GT",
                "EvidenceSentence": p_row.get(pred_evidence_col),
                "AbstractText": None,
            })

    return pd.DataFrame(rows)


def build_abstract_field_df(df, file_col, cohort_col, ethnicity_col):
    """Collapse to one row per abstract and standardize column names to PMID / CohortSize / Ethnicity.
    .first() skips NaN and takes the first non-null value per group, so if a method ever produces a NaN on its first row for an
    abstract but a real value on a later row, that abstract is not silently undercounted as missing."""
    out = (
        df[[file_col, cohort_col, ethnicity_col]]
        .groupby(file_col, as_index=False)
        .first()
        .rename(columns={file_col: "PMID", cohort_col: "CohortSize", ethnicity_col: "Ethnicity"})
        .reset_index(drop=True)
    )
    return out


def evaluate_abstract_fields(gt_abs_df, pred_abs_df):
    gt_map   = gt_abs_df.set_index("PMID")
    pred_map = pred_abs_df.set_index("PMID")
    all_pmids = sorted(set(gt_map.index) | set(pred_map.index))

    counts = {
        "CohortSize": {"gt": 0, "pred": 0, "match": 0},
        "Ethnicity":  {"gt": 0, "pred": 0, "match": 0},
    }

    def val(m, pmid, col):
        if pmid not in m.index:
            return None
        v = m.loc[pmid, col]
        if pd.isna(v) or v == "":
            return None
        return v

    for pmid in all_pmids:
        g_cohort = val(gt_map, pmid, "CohortSize")
        p_cohort = val(pred_map, pmid, "CohortSize")
        if g_cohort is not None:
            counts["CohortSize"]["gt"] += 1
        if p_cohort is not None:
            counts["CohortSize"]["pred"] += 1
        if g_cohort is not None and p_cohort is not None and equal_numeric(g_cohort, p_cohort):
            counts["CohortSize"]["match"] += 1

        g_eth = val(gt_map, pmid, "Ethnicity")
        p_eth = val(pred_map, pmid, "Ethnicity")
        if g_eth is not None:
            counts["Ethnicity"]["gt"] += 1
        if p_eth is not None:
            counts["Ethnicity"]["pred"] += 1
        if ethnicity_match(g_eth, p_eth):
            counts["Ethnicity"]["match"] += 1

    class_scores = {}
    for cls, c in counts.items():
        p, r, f1 = prf(c["match"], c["gt"], c["pred"])
        class_scores[cls] = {"precision": p, "recall": r, "f1": f1, "gt": c["gt"], "pred": c["pred"], "match": c["match"]}

    return class_scores
