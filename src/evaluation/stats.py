"""Aggregation over subjects and paired significance tests between methods.

Every comparison is paired by subject: each subject gives one number per method,
so between-subject differences cancel. Frames are never treated as independent
samples, because consecutive frames of one person are strongly correlated.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def mean_std(values: Sequence[float]) -> dict:
    finite = [v for v in values if v is not None and not math.isnan(v)]
    if not finite:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(finite)), "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "n": len(finite)}


def wilcoxon_vs_reference(per_subject: Mapping[str, Mapping[str, float]], reference: str) -> dict:
    """Two-sided Wilcoxon signed-rank test of every method against `reference`.

    per_subject: {method: {subject: value}}. Only subjects with a finite value for
    both methods are paired. With fewer than 6 pairs no two-sided p < 0.05 is
    possible, so the result is reported but flagged as underpowered.
    """
    from scipy.stats import wilcoxon

    out = {}
    for method, values in per_subject.items():
        if method == reference:
            continue
        pairs = [(per_subject[reference][s], v) for s, v in values.items()
                 if s in per_subject[reference] and _finite(v) and _finite(per_subject[reference][s])]
        entry = {"n_pairs": len(pairs), "underpowered": len(pairs) < 6}
        differences = [a - b for a, b in pairs]
        if len(pairs) >= 2 and any(d != 0 for d in differences):
            result = wilcoxon([a for a, _ in pairs], [b for _, b in pairs])
            entry.update(statistic=float(result.statistic), p_value=float(result.pvalue),
                         median_difference=float(np.median(differences)))
        else:
            entry.update(statistic=None, p_value=None,
                         median_difference=float(np.median(differences)) if differences else None)
        out[method] = entry
    _holm(out)
    return out


def _holm(results: dict) -> None:
    """Adds Holm-adjusted p-values (family = the comparisons in `results`)."""
    tested = sorted((r["p_value"], m) for m, r in results.items() if r.get("p_value") is not None)
    running = 0.0
    for rank, (p, method) in enumerate(tested):
        running = max(running, min(1.0, (len(tested) - rank) * p))
        results[method]["p_holm"] = running
    for r in results.values():
        r.setdefault("p_holm", None)


def friedman(per_subject: Mapping[str, Mapping[str, float]]) -> dict:
    """Friedman test across all methods, on subjects that have every method."""
    from scipy.stats import friedmanchisquare

    methods = list(per_subject)
    subjects = sorted(set.intersection(*(set(k for k, v in per_subject[m].items() if _finite(v)) for m in methods)))
    if len(methods) < 3 or len(subjects) < 2:
        return {"n_subjects": len(subjects), "n_methods": len(methods), "statistic": None, "p_value": None}
    result = friedmanchisquare(*([per_subject[m][s] for s in subjects] for m in methods))
    return {"n_subjects": len(subjects), "n_methods": len(methods),
            "statistic": float(result.statistic), "p_value": float(result.pvalue)}


def _finite(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))
