"""
Step 4: build the tables and the statistics from finished runs.

    python analyze.py            -> results/table_<group>.csv, results/wilcoxon.csv, results/summary.md

(Descriptive only: slices of one scan are correlated and there are 2 test scans, so the paper reports no P values.)
Wilcoxon signed-rank (scipy.stats.wilcoxon), paired by test slice, BASE EIT-GT vs each baseline,
Holm-corrected over the four metrics. Slices of one scan are correlated, so a scan-level
bootstrap 95% CI of the mean difference is reported next to every p-value.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from run_all import BASE, GROUPS, run_name
from train import METRICS

HIGHER_BETTER = {"ssim": True, "psnr": True, "rmse": False, "mae": False}


def load(runs_dir, name):
    d = os.path.join(runs_dir, name)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    with open(os.path.join(d, "per_sample.csv")) as f:
        rows = list(csv.DictReader(f))
    hist = {}
    if os.path.exists(os.path.join(d, "history.csv")):
        with open(os.path.join(d, "history.csv")) as f:
            hist = {int(r["epoch"]): r for r in csv.DictReader(f)}
    return dict(hist=hist, summary=json.load(open(os.path.join(d, "summary.json"))),
                config=json.load(open(os.path.join(d, "config.json"))),
                per={r["name"]: r for r in rows})


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def scan_bootstrap_ci(diff, scans, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(scans)
    by = [diff[scans == s] for s in us]
    means = [np.concatenate([by[j] for j in rng.integers(0, len(us), len(us))]).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def fmt(s, m):
    return f"{s[m]['mean']:.4f} ± {s[m]['sd']:.4f}" if m != "psnr" else f"{s[m]['mean']:.2f} ± {s[m]['sd']:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs16")
    ap.add_argument("--out", default="results16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# EIT-GT revision results\n"]

    for g, overs in GROUPS.items():
        rows = []
        vkeys = ["model", "hidden"] if g == "baselines" else list(dict.fromkeys(k for o in overs for k in o))
        for over in overs:
            cfg = BASE | over
            r = load(a.runs_dir, run_name(cfg))
            vary = {k: cfg.get(k, False) for k in vkeys}
            if r is None:
                rows.append(vary | {"status": "missing"})
                continue
            s = r["summary"]
            rows.append(vary | {m: fmt(s, m) for m in METRICS} | {
                "n_test": s["n_test"], "n_params": s["n_params"], "best_epoch": s["best_epoch"],
                "val_ssim": r["hist"].get(s["best_epoch"], {}).get("val_ssim"),
                "val_rmse": r["hist"].get(s["best_epoch"], {}).get("val_rmse"),
                "infer_ms_median": s.get("infer_ms", {}).get("median"),
                "train_hours": s["train_hours"], "run": run_name(cfg)})
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.out, f"table_{g}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        md += [f"\n## {g}\n", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        md += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]

    base = load(a.runs_dir, run_name(BASE))
    stats = []
    if base is None:
        md.append("\n## Wilcoxon\nBASE run missing.")
    else:
        for other in ("graph_resnet", "graph_resnet_d304", "graph_unet", "noser"):
            o = load(a.runs_dir, other)
            if o is None:
                continue
            names = sorted(set(base["per"]) & set(o["per"]))
            scans = np.array([base["per"][n]["scan"] for n in names])
            res = []
            for m in METRICS:
                x = np.array([float(base["per"][n][m]) for n in names])
                y = np.array([float(o["per"][n][m]) for n in names])
                d = x - y
                st = wilcoxon(x, y)
                lo, hi = scan_bootstrap_ci(d, scans)
                res.append(dict(comparison=f"EIT-GT vs {other}", metric=m, n_slices=len(names),
                                n_scans=len(np.unique(scans)), mean_eitgt=x.mean(), mean_other=y.mean(),
                                median_diff=np.median(d), W=st.statistic, p=st.pvalue,
                                ci95_mean_diff_scan_bootstrap=f"[{lo:.4g}, {hi:.4g}]",
                                mean_diff_per_scan="; ".join(f"scan {s}: {d[scans == s].mean():+.4g}" for s in np.unique(scans)),
                                eitgt_better=bool((np.median(d) > 0) == HIGHER_BETTER[m])))
            for r, p in zip(res, holm(np.array([r["p"] for r in res]))):
                r["p_holm"] = p
            stats += res
        if stats:
            keys = list(stats[0])
            with open(os.path.join(a.out, "wilcoxon.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(stats)
            md += ["\n## Wilcoxon signed-rank (paired by test slice, Holm over 4 metrics)\n",
                   "| comparison | metric | n | median diff | p | p_holm | 95% CI mean diff (scan bootstrap) |",
                   "|---|---|---|---|---|---|---|"]
            md += [f"| {r['comparison']} | {r['metric']} | {r['n_slices']} ({r['n_scans']} scans) | "
                   f"{r['median_diff']:.4g} | {r['p']:.3g} | {r['p_holm']:.3g} | {r['ci95_mean_diff_scan_bootstrap']} |"
                   for r in stats]
        md += ["\n## BASE configuration\n", "```", json.dumps(base["config"], indent=1), "```"]

    audit = os.path.join(base["config"]["cache"] if base else "cache16", "data_audit.json")
    if os.path.exists(audit):
        md += ["\n## Dataset audit\n", "```", open(audit).read(), "```"]
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
