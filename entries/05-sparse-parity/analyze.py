"""Summarize the sparse-parity runs into results/summary.json and results/parity.png.

1. Solve time (first step with test accuracy >= 99%) for each n, k and seed.
2. Scaling: slope of log(median solve time) against log(n) at k = 3.
3. Spread across seeds: the coefficient of variation (sd / mean) of solve times.
   If learning were a lucky random search with a constant chance of success per
   step, solve times would be roughly exponentially distributed, with CV near 1.
   Steady progress toward the answer gives solve times that cluster, CV well below 1.
4. Early warning: how long before the solve the relevant-weight share first rises
   clearly above its starting level (more than 4 noise standard deviations, noise
   estimated over the first 30% of the run).
5. The k experiment (runs_k/): n = 30, k = 2..6, with all-zero initial biases and
   with random initial biases, to test the symmetry explanation for why odd k is slow.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def lead_time(log, t_solve, col):
    steps = np.array([r[0] for r in log])
    v = np.array([r[col] for r in log])
    early = v[steps <= 0.3 * t_solve]
    if len(early) < 4:
        return None
    base, sd = early.mean(), early.std() + 1e-9
    above = np.where((steps <= t_solve) & (v > base + 4 * sd))[0]
    if len(above) == 0:
        return None
    # first step after which the measure stays above threshold until the solve
    for i in above:
        later = v[(steps >= steps[i]) & (steps <= t_solve)]
        if (later > base + 4 * sd).all():
            return int(t_solve - steps[i])
    return None


def main():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "runs", "*.json")))]
    cols = {name: i for i, name in enumerate(runs[0]["log_columns"])}
    groups = {}
    for r in runs:
        groups.setdefault((r["n"], r["k"]), []).append(r)
    table = []
    for (n, k), rs in sorted(groups.items()):
        t = np.array([r["t_solve"] for r in rs if r["t_solve"] is not None], dtype=float)
        leads = [lead_time(r["log"], r["t_solve"], cols["relevant_weight_share_vs_chance"]) for r in rs if r["t_solve"]]
        lead_frac = [l / r["t_solve"] for l, r in zip(leads, [r for r in rs if r["t_solve"]]) if l is not None]
        table.append(dict(
            n=n, k=k, seeds=len(rs), solved=int(len(t)), cap=rs[0]["cap"],
            t_solve=[r["t_solve"] for r in rs],
            median=float(np.median(t)) if len(t) else None,
            q25=float(np.percentile(t, 25)) if len(t) else None, q75=float(np.percentile(t, 75)) if len(t) else None,
            cv=float(t.std() / t.mean()) if len(t) > 1 else None,
            lead_steps=leads, lead_frac_median=float(np.median(lead_frac)) if lead_frac else None,
            lead_detected=len(lead_frac),
        ))
    k3 = [row for row in table if row["k"] == 3 and row["median"]]
    slope = None
    if len(k3) >= 3:
        slope = float(np.polyfit(np.log([row["n"] for row in k3]), np.log([row["median"] for row in k3]), 1)[0])
    # example curves: seed 0 for each n at k = 3, downsampled
    examples = []
    for r in sorted(runs, key=lambda r: (r["k"], r["n"], r["seed"])):
        if r["seed"] == 0:
            L = r["log"]
            examples.append(dict(n=r["n"], k=r["k"], t_solve=r["t_solve"], log=L[:: max(1, len(L) // 160)] + [L[-1]]))
    cfg0 = runs[0]
    kruns = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "runs_k", "*.json")))]
    kgroups = {}
    for r in kruns:
        kgroups.setdefault((r["k"], r.get("bias_init", 0.0)), []).append(r)
    kexp = []
    for (k, bias), rs in sorted(kgroups.items()):
        t = np.array([r["t_solve"] for r in rs if r["t_solve"] is not None], dtype=float)
        kexp.append(dict(k=k, bias_init=bias, n=rs[0]["n"], seeds=len(rs), solved=int(len(t)), cap=rs[0]["cap"],
                         t_solve=[r["t_solve"] for r in rs],
                         median=float(np.median(t)) if len(t) else None,
                         q25=float(np.percentile(t, 25)) if len(t) else None, q75=float(np.percentile(t, 75)) if len(t) else None))
    summary = dict(width=cfg0["width"], lr=cfg0["lr"], batch=cfg0["batch"], wd=cfg0["wd"], log_columns=cfg0["log_columns"],
                   table=table, slope_k3=slope, examples=examples, kexp=kexp,
                   total_cpu_minutes=round(sum(r["seconds"] for r in runs + kruns) / 60, 1), n_runs=len(runs) + len(kruns))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(summary, open(os.path.join(HERE, "results", "summary.json"), "w"), separators=(",", ":"))
    for row in table:
        print(f"n={row['n']} k={row['k']}: solved {row['solved']}/{row['seeds']} median {row['median']} "
              f"IQR [{row['q25']}, {row['q75']}] CV {row['cv'] if row['cv'] is None else round(row['cv'], 3)} | "
              f"weight-share lead: {row['lead_detected']} runs, median {row['lead_frac_median']} of solve time")
    for row in kexp:
        print(f"k experiment: k={row['k']} bias_init={row['bias_init']}: solved {row['solved']}/{row['seeds']} "
              f"median {row['median']} IQR [{row['q25']}, {row['q75']}]")
    print("log-log slope at k=3:", slope, "| CPU minutes:", summary["total_cpu_minutes"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for row in table:
        if row["k"] == 3:
            ax[0].scatter([row["n"]] * row["solved"], [t for t in row["t_solve"] if t], color="#2f5d8a", alpha=0.5, s=14)
    ax[0].plot([r["n"] for r in k3], [r["median"] for r in k3], color="#c2571f")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("n (input bits)"); ax[0].set_ylabel("steps to solve (k = 3)")
    for e in examples:
        if e["k"] == 3 and e["t_solve"]:
            x = [r[0] / e["t_solve"] for r in e["log"]]
            ax[1].plot(x, [r[cols["relevant_weight_share_vs_chance"]] for r in e["log"]], label=f"n={e['n']}")
    ax[1].set_xlim(0, 1.3); ax[1].set_xlabel("step / solve step"); ax[1].set_ylabel("relevant weight share / chance"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "parity.png"), dpi=130); plt.close()


if __name__ == "__main__":
    main()
