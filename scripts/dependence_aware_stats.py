#!/usr/bin/env python3
"""Uncertainty for the matched comparisons when folds share training data.

Cross-validation folds overlap in their training sets, so treating per-fold
differences as independent understates the variance of their mean. This script
re-analyses the saved per-fold records with the corrected resampled variance of
Nadeau and Bengio (2003),

    var(mean difference) = (1/k + n_test/n_train) * s^2,

where k is the number of folds, s^2 the sample variance of the per-fold paired
differences (quantum minus classical), and n_test/n_train the ratio of the mean
test and training sizes. The training size of a fold is every loaded subject
outside its test site, including the ADHD-200 subjects from sites with a single
diagnostic class, which never form a test fold.

It reports:

1. the three central accuracy differences per cohort with naive and corrected
   95% intervals (t on k-1 degrees of freedom);
2. random-effects pooling across cohorts with the corrected variances:
   DerSimonian-Laird, and the Hartung-Knapp-Sidik-Jonkman interval (t on K-1
   degrees of freedom) in its modified form, whose variance factor is truncated
   at 1 so it is never narrower than DerSimonian-Laird;
3. two one-sided tests of equivalence at margins of 2 and 5 percentage points
   from the 90% modified HKSJ interval, and the smallest margin it supports;
4. sensitivity without UCLA-CNP (stratified 10-fold, not leave-site-out) and
   leaving out each cohort in turn;
5. a corrected resampled t-test for all 284 matched comparisons of the
   advantage sweep, with Benjamini-Hochberg q-values.

Usage:
    python scripts/dependence_aware_stats.py
    python scripts/dependence_aware_stats.py --json results/revision/dependence_aware_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from advantage_sweep import COHORTS, FAILS_TO_TRAIN, METRICS, PAIRS, RESULTS, degenerate
from effect_sizes import benjamini_hochberg
from scipy import stats

BENCH = {"abide": "ABIDE_benchmark", "adhd": "ADHD200_benchmark",
         "mdd": "MDD_benchmark", "ucla": "UCLA_benchmark"}
CENTRAL = {
    "quantum kernel vs matched RBF": (
        lambda t: Path("results") / BENCH[t] / "benchmark_results.json",
        "quantum kernel", "SVM RBF (matched)"),
    "QCNN vs 1-D CNN": (
        lambda t: RESULTS / f"qmodels_{t}" / "quantum_models_results.json",
        "QCNN", "CNN (1-D)"),
    "hybrid QCNN vs hybrid CNN": (
        lambda t: RESULTS / f"planA_{t}" / "hybrid_results.json",
        "H-QCNN", "H-CNN"),
}
MARGINS = (0.02, 0.05)


def paired(record: dict, quantum: str, classical: str, metric: str):
    """Per-fold differences, test sizes and loaded cohort size for one pair."""
    pf = record["per_fold"]
    a = np.array([np.nan if f.get(metric) is None else f[metric] for f in pf[quantum]], float)
    b = np.array([np.nan if f.get(metric) is None else f[metric] for f in pf[classical]], float)
    n = np.array([f["n"] for f in pf[quantum]], float)
    if not np.array_equal(n, np.array([f["n"] for f in pf[classical]], float)):
        raise ValueError(f"fold sizes differ between {quantum} and {classical}")
    ok = ~(np.isnan(a) | np.isnan(b))
    return a[ok] - b[ok], n[ok], float(record["n_subjects"])


def corrected_variance(diff: np.ndarray, n_test: np.ndarray,
                       n_loaded: float) -> tuple[float, float]:
    """Naive and Nadeau-Bengio corrected variance of the mean per-fold difference."""
    k = len(diff)
    s2 = float(np.var(diff, ddof=1))
    ratio = float(np.mean(n_test) / np.mean(n_loaded - n_test))
    return s2 / k, (1.0 / k + ratio) * s2


def t_interval(mean: float, var: float, df: int, level: float = 0.95) -> tuple[float, float]:
    half = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(var)
    return mean - half, mean + half


def random_effects(y: np.ndarray, v: np.ndarray) -> dict:
    """DerSimonian-Laird estimate with DL and (modified) HKSJ intervals."""
    k = len(y)
    w = 1 / v
    fixed = np.sum(w * y) / w.sum()
    q = float(np.sum(w * (y - fixed) ** 2))
    c = w.sum() - np.sum(w**2) / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (v + tau2)
    mu = float(np.sum(ws * y) / ws.sum())
    se_dl = float(np.sqrt(1 / ws.sum()))
    factor = float(np.sum(ws * (y - mu) ** 2) / (k - 1))
    se_hk = float(np.sqrt(factor / ws.sum()))
    se_mhk = float(np.sqrt(max(1.0, factor) / ws.sum()))
    tcrit95 = stats.t.ppf(0.975, k - 1)
    tcrit90 = stats.t.ppf(0.95, k - 1)
    out = {
        "estimate": mu, "tau2": tau2, "Q": q, "cohorts": k, "hk_factor": factor,
        "dl95": [mu - 1.96 * se_dl, mu + 1.96 * se_dl],
        "hksj95": [mu - tcrit95 * se_hk, mu + tcrit95 * se_hk],
        "mhksj95": [mu - tcrit95 * se_mhk, mu + tcrit95 * se_mhk],
        "mhksj90": [mu - tcrit90 * se_mhk, mu + tcrit90 * se_mhk],
    }
    out["smallest_equivalence_margin"] = max(abs(out["mhksj90"][0]), abs(out["mhksj90"][1]))
    for m in MARGINS:
        p_low = 1 - stats.t.cdf((mu + m) / se_mhk, k - 1)   # H0: diff <= -m
        p_high = stats.t.cdf((mu - m) / se_mhk, k - 1)      # H0: diff >= +m
        out[f"tost_p_{int(m * 100)}pp"] = float(max(p_low, p_high))
        out[f"equivalent_{int(m * 100)}pp"] = bool(-m < out["mhksj90"][0] and out["mhksj90"][1] < m)
    return out


def central(cohorts: tuple[str, ...]) -> dict:
    result = {}
    for name, (path, quantum, classical) in CENTRAL.items():
        per = {}
        y, v_naive, v_corr = [], [], []
        for tag in cohorts:
            diff, n_test, n_loaded = paired(json.loads(path(tag).read_text()), quantum, classical,
                                            "accuracy")
            vn, vc = corrected_variance(diff, n_test, n_loaded)
            mean = float(diff.mean())
            per[COHORTS[tag]] = {
                "folds": len(diff), "mean": mean, "n_loaded": n_loaded,
                "naive95": t_interval(mean, vn, len(diff) - 1),
                "corrected95": t_interval(mean, vc, len(diff) - 1),
                "inflation_of_se": float(np.sqrt(vc / vn)),
            }
            y.append(mean)
            v_naive.append(vn)
            v_corr.append(vc)
        naive = random_effects(np.array(y), np.array(v_naive))
        corrected = random_effects(np.array(y), np.array(v_corr))
        result[name] = {"per_cohort": per, "naive_variances": naive,
                        "corrected_variances": corrected}
    return result


def sweep_corrected() -> list[dict]:
    pooled = json.loads(Path("results/full_metrics.json").read_text())
    rows = []
    for plan, (fname, pairs) in PAIRS.items():
        for tag, cohort in COHORTS.items():
            path = RESULTS / f"{plan}_{tag}" / fname
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            run = pooled[f"{plan}_{tag}"]
            for q, c in pairs:
                deg = degenerate(run[q]) or degenerate(run[c])
                for metric in METRICS:
                    diff, n_test, n_loaded = paired(record, q, c, metric)
                    if len(diff) < 3:
                        continue
                    _, vc = corrected_variance(diff, n_test, n_loaded)
                    mean = float(diff.mean())
                    if vc > 0:
                        t = mean / np.sqrt(vc)
                        p = float(2 * stats.t.sf(abs(t), len(diff) - 1))
                    else:
                        p = 1.0 if mean == 0 else 0.0
                    rows.append({"cohort": cohort, "quantum": q, "classical": c, "metric": metric,
                                 "folds": len(diff), "mean_diff": mean, "p_corrected": p,
                                 "degenerate_or_failing": deg or c in FAILS_TO_TRAIN})
    q_values = benjamini_hochberg(np.array([r["p_corrected"] for r in rows]))
    for r, value in zip(rows, q_values, strict=True):
        r["q_corrected"] = float(value)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, help="write all results to this file")
    args = ap.parse_args()

    all4 = ("abide", "adhd", "mdd", "ucla")
    report = {"all_cohorts": central(all4), "without_ucla": central(("abide", "adhd", "mdd")),
              "leave_one_out": {COHORTS[drop]: central(tuple(t for t in all4 if t != drop))
                                for drop in all4}}

    def fmt(ci):
        return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"

    for label in ("all_cohorts", "without_ucla"):
        print(f"\n=== {label} ===")
        for name, r in report[label].items():
            print(f"\n{name}")
            for cohort, c in r["per_cohort"].items():
                print(f"  {cohort:<14} k={c['folds']:>2}  mean {c['mean']:+.3f}"
                      f"  naive {fmt(c['naive95'])}  corrected {fmt(c['corrected95'])}"
                      f"  (SE x{c['inflation_of_se']:.2f})")
            n, k = r["naive_variances"], r["corrected_variances"]
            print(f"  pooled, naive DL           {n['estimate']:+.3f} {fmt(n['dl95'])}")
            print(f"  pooled, corrected DL       {k['estimate']:+.3f} {fmt(k['dl95'])}"
                  f"  tau2={k['tau2']:.2e}")
            print(f"  pooled, corrected HKSJ     {fmt(k['hksj95'])}  factor={k['hk_factor']:.2f}")
            print(f"  pooled, corrected mHKSJ 95 {fmt(k['mhksj95'])}   90 {fmt(k['mhksj90'])}")
            print(f"  smallest equivalence margin "
                  f"{k['smallest_equivalence_margin']:.3f};"
                  f"  TOST 2 pp p={k['tost_p_2pp']:.3f} ({k['equivalent_2pp']}),"
                  f"  5 pp p={k['tost_p_5pp']:.3f} ({k['equivalent_5pp']})")

    print("\n=== leave one cohort out (corrected, modified HKSJ 95%) ===")
    for dropped, res in report["leave_one_out"].items():
        line = "  ".join(f"{name.split(' vs')[0]}: {r['corrected_variances']['estimate']:+.3f} "
                         f"{fmt(r['corrected_variances']['mhksj95'])}" for name, r in res.items())
        print(f"  without {dropped:<14} {line}")

    rows = sweep_corrected()
    report["sweep"] = rows
    q_lead = [r for r in rows if r["q_corrected"] < 0.05 and r["mean_diff"] > 0]
    c_lead = [r for r in rows if r["q_corrected"] < 0.05 and r["mean_diff"] < 0]
    print(f"\n=== {len(rows)} matched comparisons, corrected resampled t-test ===")
    print(f"  p < 0.05: {sum(r['p_corrected'] < 0.05 for r in rows)}"
          f" (quantum ahead {sum(r['p_corrected'] < 0.05 and r['mean_diff'] > 0 for r in rows)})")
    print(f"  q < 0.05: {len(q_lead) + len(c_lead)}  "
          f"(quantum ahead {len(q_lead)}, classical ahead {len(c_lead)})")
    print(f"  clean quantum leads with q < 0.05: "
          f"{sum(not r['degenerate_or_failing'] for r in q_lead)}")
    for r in sorted(q_lead + c_lead, key=lambda r: r["q_corrected"]):
        tag = "" if r["degenerate_or_failing"] else "clean"
        print(f"    {tag:<6}{r['cohort']:<14}{r['quantum']:<13}vs {r['classical']:<14}"
              f"{r['metric']:<12}{r['mean_diff']:+.3f}  p={r['p_corrected']:.4f}"
              f"  q={r['q_corrected']:.3f}")
    print("  smallest q for each clean quantum lead candidate (TQEK vs Trainable-RBF, ABIDE-I):")
    for r in rows:
        if r["quantum"] == "TQEK" and r["cohort"] == "ABIDE-I":
            print(f"    {r['metric']:<12}{r['mean_diff']:+.3f}  p={r['p_corrected']:.4f}"
                  f"  q={r['q_corrected']:.3f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
