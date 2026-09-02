"""Statistical confidence

Cluster (abstract-level) bootstrap for confidence intervals on
precision/recall/F1, plus a paired bootstrap for system-vs-system comparisons
(ΔF1 with a 95% CI; a CI excluding 0 is the significance call).

Why bootstrap:
  - F1 is a ratio of pooled match counts, it has no closed-form standard error.
  - The intrinsic eval set is small (89 abstracts), so asymptotic CIs are
    unreliable.
  - Associations are clustered within abstracts (a model tends to get a whole
    abstract right or wrong), so the resampling unit must be the abstract (PMID),
    not the individual association row.
"""
import numpy as np
import pandas as pd

from eval_utils import (
    build_index, match_associations, prf, equal_numeric,
    per_pmid_class_counts, per_pmid_abstract_field_counts,
)

LEVELS = ("primary", "strict")


def per_pmid_stats(gt_df, pred_df, p_cmp=equal_numeric):
    """One row per abstract holding the raw counts the bootstrap resamples.
    """
    gt_idx, pred_idx = build_index(gt_df), build_index(pred_df)
    pmids = sorted(set(gt_idx) | set(pred_idx))
    recs = []
    for pmid in pmids:
        g = gt_idx.get(pmid, [])
        p = pred_idx.get(pmid, [])
        primary, strict, _, _ = match_associations(g, p, p_cmp=p_cmp)
        gt_snps = {s for s, _, _, _ in g if s}
        pred_snps = {s for s, _, _, _ in p if s}
        recs.append({
            "PMID": pmid,
            "n_gt": len(g), "n_pred": len(p),
            "n_primary": len(primary), "n_strict": len(strict),
            "n_snp_gt": len(gt_snps), "n_snp_pred": len(pred_snps),
            "n_snp": len(gt_snps & pred_snps),
        })
    return pd.DataFrame(recs)


def scalar_metric(match, n_gt, n_pred, which):
    p, r, f1 = prf(match, n_gt, n_pred)
    return {"precision": p, "recall": r, "f1": f1}[which]


def vec_metric(M, G, P, which):
    """precision / recall / f1 elementwise over arrays of counts."""
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(P > 0, M / P, 0.0)
        rec = np.where(G > 0, M / G, 0.0)
        denom = prec + rec
        f1 = np.where(denom > 0, 2 * prec * rec / denom, 0.0)
    return {"precision": prec, "recall": rec, "f1": f1}[which]


def count_cols(stats, level):
    gcol = "n_snp_gt" if level == "snp" else "n_gt"
    pcol = "n_snp_pred" if level == "snp" else "n_pred"
    return (stats["n_" + level].to_numpy(float),
            stats[gcol].to_numpy(float),
            stats[pcol].to_numpy(float))


def resample_metric(M, G, P, idx, metric, agg):
    """metric over one block of bootstrap resamples."""
    if agg == "micro":
        return vec_metric(M[idx].sum(1), G[idx].sum(1), P[idx].sum(1), metric)
    if agg == "macro":
        per_abstract = vec_metric(M, G, P, metric)      # one value per abstract
        return per_abstract[idx].mean(1)
    raise ValueError(f"agg must be 'micro' or 'macro', got {agg!r}")


def point(M, G, P, metric, agg):
    if agg == "micro":
        return scalar_metric(M.sum(), G.sum(), P.sum(), metric)
    return float(vec_metric(M, G, P, metric).mean())


def bootstrap_ci(stats, level="primary", metric="f1", agg="micro",
                 n_boot=10000, seed=0, ci=95):
    """Percentile CI for one metric at one match level, resampling abstracts.
    """
    M, G, P = count_cols(stats, level)
    n = len(stats)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    samples = resample_metric(M, G, P, idx, metric, agg)
    lo, hi = np.percentile(samples, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {"metric": metric, "level": level, "agg": agg,
            "point": point(M, G, P, metric, agg),
            "lo": float(lo), "hi": float(hi),
            "se": float(samples.std(ddof=1)), "n_boot": n_boot}


def bootstrap_table(gt_df, method_preds, levels=LEVELS,
                    metrics=("precision", "recall", "f1"), agg="micro",
                    n_boot=10000, seed=0, ci=95, p_cmp=equal_numeric):
    rows = []
    for name, pred_df in method_preds.items():
        stats = per_pmid_stats(gt_df, pred_df, p_cmp=p_cmp)
        for level in levels:
            row = {"Method": name, "Level": level}
            for m in metrics:
                r = bootstrap_ci(stats, level, m, agg, n_boot, seed, ci)
                row[m] = round(r["point"], 4)
                row[f"{m}_{ci:g}CI"] = f"[{r['lo']:.3f}, {r['hi']:.3f}]"
            rows.append(row)
    return pd.DataFrame(rows)


FIELD_COLS = {
    "SNPID":  ("n_snp_match", "n_snp_gt", "n_snp_pred"),
    "Pvalue": ("n_pval_match", "n_pval_gt", "n_pval_pred"),
    "OR":     ("n_or_match", "n_or_gt", "n_or_pred"),
}
ABSTRACT_FIELD_COLS = {
    "CohortSize": ("cohort_match", "cohort_gt", "cohort_pred"),
    "Ethnicity":  ("eth_match", "eth_gt", "eth_pred"),
}


def field_ci_row(stats, mcol, gcol, pcol, metrics, agg, n_boot, seed, ci):
    
    M = stats[mcol].to_numpy(float)
    G = stats[gcol].to_numpy(float)
    P = stats[pcol].to_numpy(float)
    n = len(stats)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    row = {}
    for m in metrics:
        samples = resample_metric(M, G, P, idx, m, agg)
        lo, hi = np.percentile(samples, [(100 - ci) / 2, 100 - (100 - ci) / 2])
        row[m] = round(point(M, G, P, m, agg), 4)
        row[f"{m}_{ci:g}CI"] = f"[{lo:.3f}, {hi:.3f}]"
    return row


def field_bootstrap_table(gt_df, method_preds, fields=FIELD_COLS,
                          metrics=("precision", "recall", "f1"), agg="micro",
                          n_boot=10000, seed=0, ci=95):
    
    rows = []
    for name, pred_df in method_preds.items():
        stats = per_pmid_class_counts(gt_df, pred_df)
        for field, (mcol, gcol, pcol) in fields.items():
            row = {"Method": name, "Field": field}
            row.update(field_ci_row(stats, mcol, gcol, pcol, metrics, agg, n_boot, seed, ci))
            rows.append(row)
    return pd.DataFrame(rows)


def abstract_field_bootstrap_table(gt_abs_df, method_abs_preds, fields=ABSTRACT_FIELD_COLS,
                                   metrics=("precision", "recall", "f1"), agg="micro",
                                   n_boot=10000, seed=0, ci=95):
    rows = []
    for name, pred_abs_df in method_abs_preds.items():
        stats = per_pmid_abstract_field_counts(gt_abs_df, pred_abs_df)
        for field, (mcol, gcol, pcol) in fields.items():
            row = {"Method": name, "Field": field}
            row.update(field_ci_row(stats, mcol, gcol, pcol, metrics, agg, n_boot, seed, ci))
            rows.append(row)
    return pd.DataFrame(rows)


def _align_on_pmid(a, b):
    """Reindex two per_pmid_stats frames onto their shared PMID list (0-filled)."""
    pmids = sorted(set(a["PMID"]) | set(b["PMID"]))
    a = a.set_index("PMID").reindex(pmids).fillna(0.0).reset_index()
    b = b.set_index("PMID").reindex(pmids).fillna(0.0).reset_index()
    return a, b


def paired_bootstrap(gt_df, pred_a, pred_b, level="primary", metric="f1",
                     agg="micro", n_boot=10000, seed=0, ci=95,
                     p_cmp=equal_numeric):
   
    sa, sb = _align_on_pmid(per_pmid_stats(gt_df, pred_a, p_cmp=p_cmp),
                            per_pmid_stats(gt_df, pred_b, p_cmp=p_cmp))
    Ma, Ga, Pa = count_cols(sa, level)
    Mb, Gb, Pb = count_cols(sb, level)
    n = len(sa)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    diff = (resample_metric(Ma, Ga, Pa, idx, metric, agg)
            - resample_metric(Mb, Gb, Pb, idx, metric, agg))
    delta = point(Ma, Ga, Pa, metric, agg) - point(Mb, Gb, Pb, metric, agg)
    lo, hi = np.percentile(diff, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    p_boot = 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())
    return {"metric": metric, "level": level, "agg": agg,
            "delta": float(delta), "lo": float(lo), "hi": float(hi),
            "p_value": float(min(p_boot, 1.0)), "n_boot": n_boot}


def mean_ci(values, n_boot=10000, seed=0, ci=95):
    """Bootstrap CI for a plain mean (per-abstract seconds, USD, ...)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    samples = v[idx].mean(1)
    lo, hi = np.percentile(samples, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi),
            "se": float(samples.std(ddof=1)), "n": int(len(v))}
