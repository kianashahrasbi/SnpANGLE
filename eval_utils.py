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

    # e.g. "9.10 x 10-8", the form left behind when a source's "10<sup>-8</sup>" gets stripped of its markup.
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


def _round_sig(x, sig=10):
    """Round a float to sig significant figures. This only removes binary
    floating-point dust. e.g. "3.89 x 10^-9" is evaluated as 3.89*10**-9 =
    3.8899999999999996e-09, which bit-exact == would not match a plainly typed
    3.89e-9 (3.8900000000000004e-09)."""
    if x is None or not np.isfinite(x) or x == 0:
        return x
    try:
        return float(f"{x:.{sig}g}")
    except (TypeError, ValueError):
        return x


def get_scalar_value(value):
    """Collapse extract_numeric_value()'s output to a single float for comparison.
    A range tuple (low, high) becomes its midpoint."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return _round_sig((float(value[0]) + float(value[1])) / 2.0)
    return _round_sig(float(value))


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
        return _round_sig(float(p))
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
        return _round_sig(float(orv))
    except Exception:
        return get_scalar_value(extract_numeric_value(orv))


def to_int_or_none(val):
    """Parse a raw PatientSize/ControlSize field into an int,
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
    """Looser P-value comparison"""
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
    labels annotated in the GT."""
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


def greedy_primary_match(gt_list, pred_list, p_cmp=equal_numeric):
    """The association-matching primitive: greedy first-match on SNP + P-value,
    each predicted row consumed by at most one GT row."""
    matched = {}
    used_pred = set()
    for gi, (g_snp, g_p, _, _) in enumerate(gt_list):
        for pj, (p_snp, p_p, _, _) in enumerate(pred_list):
            if pj in used_pred:
                continue
            if g_snp == p_snp and p_cmp(g_p, p_p):
                used_pred.add(pj)
                matched[gi] = pj
                break
    return matched, used_pred


def greedy_strict_match(gt_list, pred_list, p_cmp=equal_numeric):
    """The association-matching primitive: greedy first-match on SNP + P-value + OR,
    each predicted row consumed by at most one GT row."""
    matched = {}
    used_pred = set()
    for gi, (g_snp, g_p, g_or, _) in enumerate(gt_list):
        for pj, (p_snp, p_p, p_or, _) in enumerate(pred_list):
            if pj in used_pred:
                continue
            if g_snp == p_snp and p_cmp(g_p, p_p) and equal_numeric(g_or, p_or):
                used_pred.add(pj)
                matched[gi] = pj
                break
    return matched, used_pred


def match_associations(gt_list, pred_list, p_cmp=equal_numeric):
    """Match one abstract's GT associations against its predicted associations at two
    levels: strict (SNP + P + OR) and primary (SNP + P). Matching is greedy first-match —
    each predicted row can be consumed by at most one GT row per level, so duplicate
    predictions don't inflate the match count."""

    # --- Strict match: SNP + P + OR ---
    strict_map, used_pred_strict = greedy_strict_match(gt_list, pred_list, p_cmp=p_cmp)
    strict_matched = [(gt_list[gi][3], pred_list[pj][3])
                      for gi, pj in strict_map.items()]
    unmatched_gt = [gt_list[gi][3] for gi in range(len(gt_list))
                    if gi not in strict_map]
    unmatched_pred = [pred_list[pj][3] for pj in range(len(pred_list))
                      if pj not in used_pred_strict]

    # --- Primary match: SNP + P (shared primitive) ---
    primary_map, _ = greedy_primary_match(gt_list, pred_list, p_cmp=p_cmp)
    primary_matched = [(gt_list[gi][3], pred_list[pj][3])
                       for gi, pj in primary_map.items()]

    return (primary_matched, strict_matched,
            unmatched_gt, unmatched_pred)


def prf(n_match, n_gt, n_pred):
    p = n_match / n_pred if n_pred > 0 else 0.0
    r = n_match / n_gt if n_gt > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate(gt_df, pred_df, p_cmp=equal_numeric):
    """Run match_associations() per abstract and aggregate into macro (per-abstract mean)
    and micro (global pooled counts) primary/strict precision/recall/F1."""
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


def per_pmid_class_counts(gt_df, pred_df):
    
    gt_idx    = build_index(gt_df)
    pred_idx  = build_index(pred_df)
    all_pmids = sorted(set(gt_idx.keys()) | set(pred_idx.keys()))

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

    recs = []
    for pmid in all_pmids:
        gt_list   = gt_idx.get(pmid, [])
        pred_list = pred_idx.get(pmid, [])

        gt_snps   = [g for g, _, _, _ in gt_list   if is_present(g)]
        pred_snps = [p for p, _, _, _ in pred_list if is_present(p)]
        gt_pvals   = [p for _, p, _, _ in gt_list   if is_present(p)]
        pred_pvals = [p for _, p, _, _ in pred_list if is_present(p)]
        gt_ors   = [o for _, _, o, _ in gt_list   if is_present(o)]
        pred_ors = [o for _, _, o, _ in pred_list if is_present(o)]

        recs.append({
            "PMID": pmid,
            "n_snp_gt": len(gt_snps), "n_snp_pred": len(pred_snps),
            "n_snp_match": match_field(gt_snps, pred_snps, lambda a, b: a == b),
            "n_pval_gt": len(gt_pvals), "n_pval_pred": len(pred_pvals),
            "n_pval_match": match_field(gt_pvals, pred_pvals, equal_numeric),
            "n_or_gt": len(gt_ors), "n_or_pred": len(pred_ors),
            "n_or_match": match_field(gt_ors, pred_ors, equal_numeric),
        })
    return pd.DataFrame(recs)


def evaluate_per_class(gt_df, pred_df):
    """Precision/recall/F1 for SNPID, Pvalue, and OR individually, pooled across all
    abstracts. Each GT value can be matched by at most one predicted value."""
    stats = per_pmid_class_counts(gt_df, pred_df)
    field_cols = {
        "SNPID":  ("n_snp_gt", "n_snp_pred", "n_snp_match"),
        "Pvalue": ("n_pval_gt", "n_pval_pred", "n_pval_match"),
        "OR":     ("n_or_gt", "n_or_pred", "n_or_match"),
    }
    class_scores = {}
    for cls, (gcol, pcol, mcol) in field_cols.items():
        gt_n, pred_n, match_n = int(stats[gcol].sum()), int(stats[pcol].sum()), int(stats[mcol].sum())
        p, r, f1 = prf(match_n, gt_n, pred_n)
        class_scores[cls] = {"precision": p, "recall": r, "f1": f1, "gt": gt_n, "pred": pred_n, "match": match_n}

    return class_scores


def build_error_table(gt_df, pred_df, method_name,
                      gt_evidence_col="SentenceText",
                      gt_abstract_col="AbstractText",
                      pred_evidence_col="EvidenceSentence",
                      level="primary"):
    """One flat row per association, labelled TP / FP / FN with a plain reason.
    FN, FP: either the snp was not found or the p/or was not found (consumed by another one).

    level="primary" matches on SNP + P-value; OR is reported on TP rows but never
    required. level="strict" additionally requires OR to match — a row whose SNP + P
    matched but OR didn't becomes FN/FP instead of TP, with a reason that says so
    ("OR wrong" / "OR not detected")."""

    match_fn = greedy_primary_match if level == "primary" else greedy_strict_match

    gt_idx = build_index(gt_df)
    pred_idx = build_index(pred_df)

    abstract_by_pmid = {}
    if gt_abstract_col in gt_df.columns:
        for pmid, grp in gt_df.groupby("PMID"):
            vals = grp[gt_abstract_col].dropna()
            abstract_by_pmid[pmid] = vals.iloc[0] if len(vals) else None

    rows = []
    for pmid in sorted(set(gt_idx) | set(pred_idx)):
        gt_list = gt_idx.get(pmid, [])
        pred_list = pred_idx.get(pmid, [])
        n_gt, n_pred = len(gt_list), len(pred_list)
        gt_snps = {g_snp for g_snp, _, _, _ in gt_list}
        pred_snps = {p_snp for p_snp, _, _, _ in pred_list}

        # greedy match at the requested level; each predicted row consumed at most once.
        matched, used_pred = match_fn(gt_list, pred_list)

        def emit(etype, reason, gt_row, g_snp, p_snp, g_p, p_p, g_or, p_or, evidence):
            rows.append({
                "method": method_name, "PMID": pmid, "gt_row": gt_row,
                "type": etype, "reason": reason,
                "GT_SNP": g_snp, "Pred_SNP": p_snp,
                "GT_P": g_p, "Pred_P": p_p,
                "GT_OR": g_or, "Pred_OR": p_or,
                "evidence": evidence,
                "abstract": abstract_by_pmid.get(pmid),
                "n_gt_assoc": n_gt, "n_pred_assoc": n_pred,
            })

        # every GT association: TP if matched, else FN with a reason
        for gi, (g_snp, g_p, g_or, g_row) in enumerate(gt_list):
            if gi in matched:
                p_snp, p_p, p_or, _ = pred_list[matched[gi]]
                if level == "strict":
                    # OR was required to get here, so it's either absent on both
                    # sides or equal — no "wrong"/"not detected" case is possible.
                    reason = "match (no OR in GT)" if g_or is None else "match + OR"
                elif g_or is None:
                    reason = "match (no OR in GT)"
                elif p_or is None:
                    reason = "OR not detected"
                elif equal_numeric(g_or, p_or):
                    reason = "match + OR"
                else:
                    reason = "OR wrong"
                emit("TP", reason, g_row.name, g_snp, p_snp, g_p, p_p, g_or, p_or,
                     g_row.get(gt_evidence_col))
                continue

        
            snp_detected = g_snp in pred_snps

            # Unused predictions that have the same SNP as this GT association. 
            leftover = [pred_list[pj] for pj in range(n_pred)
                        if pj not in used_pred and pred_list[pj][0] == g_snp]

            # Sort leftover so the prediction carrying this GT row's own P-value comes first (a row
            # whose P was extracted correctly but whose OR failed is never "P-value wrong"), then
            # one whose OR matches, then one that has a P-value at all.
            leftover.sort(key=lambda t: (not equal_numeric(g_p, t[1]),
                                         not equal_numeric(g_or, t[2]), t[1] is None))
            if leftover and not equal_numeric(g_p, leftover[0][1]):
                # No leftover carries this row's P. Drop leftovers that carry the P of another
                # still-unmatched GT row of this SNP: they belong to that row, so this row has
                # no prediction of its own (a missed association, not a wrong P-value).
                other_ps = [o_p for gj, (o_snp, o_p, _, _) in enumerate(gt_list)
                            if gj != gi and o_snp == g_snp]
                leftover = [t for t in leftover
                            if not any(equal_numeric(t[1], o_p) for o_p in other_ps)]


            # If the model found the SNP, show the SNP. 
            # Then, if there is an unused prediction for that SNP, take the P-value and OR from the best such prediction.
            p_snp = g_snp if snp_detected else None
            p_p = p_or = None
            if leftover:
                _, p_p, p_or, _ = leftover[0]

            if n_pred == 0:
                reason = "nothing extracted from abstract"
            elif not snp_detected:
                reason = "SNP not detected"
            elif not leftover:
                # No spare prediction for this SNP at all — including when g_p is None
                # (GT reports this row as OR-only): the system simply didn't produce
                # enough distinct entries for this SNP to also cover the P-less
                # finding, the same enumeration miss as any other GT row it ran out of
                # predictions for. Not treated as unscorable — Gemini demonstrates
                # elsewhere that a correctly-blank-P prediction is achievable and
                # scores as a TP (equal_numeric(None, None) is True), so a system that
                # fails to produce one here is missing something real.
                reason = "association missed, SNP found elsewhere"
            elif level == "strict" and equal_numeric(g_p, p_p):
                # SNP + P are right (P may be None on both sides — that's still a real
                # match); only OR is what kept this out of the strict match.
                reason = "OR not detected" if p_or is None else "OR wrong"
            elif p_p is None:
                reason = "P-value not detected"
            elif any(pred_list[pj][0] == g_snp and equal_numeric(g_p, pred_list[pj][1])
                     for pj in used_pred):
                # GT lists this exact SNP+P combo more than once (usually with a
                # different OR per row); the system extracted it once and that
                # prediction was already consumed by an earlier duplicate GT row, so
                # the "leftover" compared above belongs to an unrelated finding — not
                # a wrong P-value.
                reason = "association missed, SNP found elsewhere (GT duplicate row)"
            else:
                reason = "P-value wrong"
            emit("FN", reason, g_row.name, g_snp, p_snp, g_p, p_p, g_or, p_or,
                 g_row.get(gt_evidence_col))

        # every predicted association with no match: FP with a reason
        matched_gi = set(matched)
        for pj, (p_snp, p_p, p_or, p_row) in enumerate(pred_list):
            if pj in used_pred:
                continue
            # Mirror of the FN branch: show the GT side this prediction was scored
            # against. snp_in_gt: the SNP id is annotated somewhere in this abstract.
            # leftover_gt: GT rows for this SNP not consumed by a primary match --
            # GT_P / GT_OR come from the best-fitting one.

            # Does the SNP predicted by the model exist anywhere in the ground truth?
            snp_in_gt = p_snp in gt_snps

            # looking at the ground truth
            # Find all GT associations that have the same SNP as the current prediction AND haven't already been matched.
            leftover_gt = [gt_list[gi] for gi in range(n_gt)
                           if gi not in matched_gi and gt_list[gi][0] == p_snp]
            leftover_gt.sort(key=lambda t: (not equal_numeric(p_p, t[1]),
                                            not equal_numeric(p_or, t[2]), t[1] is None))
            if leftover_gt and not equal_numeric(p_p, leftover_gt[0][1]):
                # Mirror of the FN side: drop GT rows whose P is carried by another unused
                # prediction of this SNP; they are that prediction's, not this one's.
                other_ps = [o_p for pk, (o_snp, o_p, _, _) in enumerate(pred_list)
                            if pk != pj and o_snp == p_snp]
                leftover_gt = [t for t in leftover_gt
                               if not any(equal_numeric(t[1], o_p) for o_p in other_ps)]


            g_snp = p_snp if snp_in_gt else None
            g_p = g_or = None
            if leftover_gt:
                _, g_p, g_or, _ = leftover_gt[0]

            if not snp_in_gt:
                reason = ("spurious SNP (not in GT)" if n_gt
                          else "abstract has no association in GT")
            elif not leftover_gt:
                reason = "SNP correct; extra prediction, all GT rows for it matched"
            elif level == "strict" and equal_numeric(g_p, p_p):
                # Mirror of the FN-side fix: P may be None on both sides and still be
                # a real match, so this must be checked before assuming a mismatch.
                reason = "SNP correct; OR not detected" if p_or is None else "SNP correct; OR wrong"
            elif any(gt_list[gi][0] == p_snp and equal_numeric(p_p, gt_list[gi][1])
                     for gi in matched_gi):
                # Mirror of the FN-side duplicate branch: this prediction repeats the SNP+P
                # of a GT row that is already matched, so it is a redundant copy of a
                # correct association — not a wrong P-value for some other GT row.
                reason = "SNP correct; extra prediction, all GT rows for it matched"
            elif p_p is None:
                reason = "SNP correct; P-value not detected"
            else:
                reason = "SNP correct; P-value wrong"
            emit("FP", reason, np.nan, g_snp, p_snp, g_p, p_p, g_or, p_or,
                 p_row.get(pred_evidence_col))

    cols = ["method", "PMID", "gt_row", "type", "reason",
            "GT_SNP", "Pred_SNP", "GT_P", "Pred_P", "GT_OR", "Pred_OR",
            "evidence", "abstract", "n_gt_assoc", "n_pred_assoc"]
    return pd.DataFrame(rows, columns=cols)


def classify_field_mismatch(errors_df):
    """
    SNP / P / OR : per-field status
    match    both sides present and equal
    wrong    both sides present but different  (extracted, but incorrectly)
    missing  in GT, absent from the prediction (FN: model failed to get it)
    extra    in the prediction, absent from GT (FP: model over-generated it)
    -        absent from both sides

    mismatch : the root cause -- the first field that is not `match`, in the
                order SNP -> P -> OR 
    Read mismatch together with type (FN / FP):
        FN + 'SNP'  -> GT association missed, SNP never detected
        FN + 'P'    -> SNP found, P-value extracted wrong  (or not at all)
        FN + 'OR'   -> SNP + P matched, only the OR is off
        FP + 'SNP'  -> spurious SNP not in the GT
        FP + 'P'    -> right SNP, but an extra row with a wrong/unmatched P-value
"""
    out = errors_df.copy()

    def _has(v):
        return v is not None and not (isinstance(v, float) and pd.isna(v)) \
            and str(v).strip() != ""

    def _status(g, p, is_snp=False):
        hg, hp = _has(g), _has(p)
        if hg and hp:
            if is_snp:
                eq = str(g).strip().lower() == str(p).strip().lower()
            else:
                eq = equal_numeric(g, p)
            return "match" if eq else "wrong"
        if hg and not hp:
            return "missing"
        if hp and not hg:
            return "extra"
        return "-"

    out["SNP"] = [_status(g, p, is_snp=True)
                  for g, p in zip(out["GT_SNP"], out["Pred_SNP"])]
    out["P"] = [_status(g, p) for g, p in zip(out["GT_P"], out["Pred_P"])]
    out["OR"] = [_status(g, p) for g, p in zip(out["GT_OR"], out["Pred_OR"])]

    bad = {"wrong", "missing", "extra"}
    out["mismatch"] = [
        next((f for f in ("SNP", "P", "OR") if s[f] in bad), "(dup row)")
        for _, s in out[["SNP", "P", "OR"]].iterrows()
    ]
    return out


def build_abstract_field_df(df, file_col, cohort_col, ethnicity_col):

    out = (
        df[[file_col, cohort_col, ethnicity_col]]
        .groupby(file_col, as_index=False)
        .first()
        .rename(columns={file_col: "PMID", cohort_col: "CohortSize", ethnicity_col: "Ethnicity"})
        .reset_index(drop=True)
    )
    return out


def per_pmid_abstract_field_counts(gt_abs_df, pred_abs_df):
 
    gt_map   = gt_abs_df.set_index("PMID")
    pred_map = pred_abs_df.set_index("PMID")
    all_pmids = sorted(set(gt_map.index) | set(pred_map.index))

    def val(m, pmid, col):
        if pmid not in m.index:
            return None
        v = m.loc[pmid, col]
        if pd.isna(v) or v == "":
            return None
        return v

    recs = []
    for pmid in all_pmids:
        g_cohort = val(gt_map, pmid, "CohortSize")
        p_cohort = val(pred_map, pmid, "CohortSize")
        g_eth = val(gt_map, pmid, "Ethnicity")
        p_eth = val(pred_map, pmid, "Ethnicity")
        recs.append({
            "PMID": pmid,
            "cohort_gt": int(g_cohort is not None),
            "cohort_pred": int(p_cohort is not None),
            "cohort_match": int(g_cohort is not None and p_cohort is not None
                                and equal_numeric(g_cohort, p_cohort)),
            "eth_gt": int(g_eth is not None),
            "eth_pred": int(p_eth is not None),
            "eth_match": int(ethnicity_match(g_eth, p_eth)),
        })
    return pd.DataFrame(recs)


def evaluate_abstract_fields(gt_abs_df, pred_abs_df):
    stats = per_pmid_abstract_field_counts(gt_abs_df, pred_abs_df)
    field_cols = {
        "CohortSize": ("cohort_gt", "cohort_pred", "cohort_match"),
        "Ethnicity":  ("eth_gt", "eth_pred", "eth_match"),
    }
    class_scores = {}
    for cls, (gcol, pcol, mcol) in field_cols.items():
        gt_n, pred_n, match_n = int(stats[gcol].sum()), int(stats[pcol].sum()), int(stats[mcol].sum())
        p, r, f1 = prf(match_n, gt_n, pred_n)
        class_scores[cls] = {"precision": p, "recall": r, "f1": f1, "gt": gt_n, "pred": pred_n, "match": match_n}

    return class_scores
