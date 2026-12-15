"""Summarize the phase-diagram sweep into results/summary.json and a static figure.

Phase rule (stated on the write-up page too):
  confusion      train accuracy never reaches 99% within the epoch cap
  memorization   train reaches 99%, test never does within the cap
  grokking       both reach 99%, and test lags train by >= DELAY_GROK epochs
  comprehension  both reach 99%, and test lags train by < DELAY_GROK epochs
Accuracies are checked every 50 epochs, so all times are multiples of 50.
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "results")
DELAY_GROK = 1000
ENTRY01 = dict(frac=0.3, wd=1.0, t_mem=150, t_gen=6700)  # from grokking-mod113, same seed and settings


def phase(r):
    if r["t_mem"] is None:
        return "confusion"
    if r["t_gen"] is None:
        return "memorization"
    return "grokking" if r["t_gen"] - r["t_mem"] >= DELAY_GROK else "comprehension"


def downsample(log, every=4):
    keep = [row for i, row in enumerate(log) if i % every == 0]
    if keep[-1] is not log[-1]:
        keep.append(log[-1])
    return keep


def main(runs_dir=RUNS, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(runs_dir, "*.json")))
    runs = [json.load(open(f)) for f in files]
    fracs = sorted({r["frac"] for r in runs})
    wds = sorted({r["wd"] for r in runs})
    cells = []
    for r in runs:
        ph = phase(r)
        cells.append(dict(
            frac=r["frac"], wd=r["wd"], phase=ph, t_mem=r["t_mem"], t_gen=r["t_gen"],
            delay=(r["t_gen"] - r["t_mem"]) if (r["t_gen"] is not None and r["t_mem"] is not None) else None,
            stopped_at=r["stopped_at"], final_test_acc=r["final_test_acc"], final_train_acc=r["final_train_acc"],
            final_weight_norm=r["final_weight_norm"], seconds=r["seconds"],
            curve=downsample(r["log"]),
        ))
    cap = runs[0]["cap"] if runs else None
    counts = {k: sum(c["phase"] == k for c in cells) for k in ["comprehension", "grokking", "memorization", "confusion"]}
    gen = [c for c in cells if c["t_gen"] is not None]
    fastest = min(gen, key=lambda c: c["t_gen"]) if gen else None
    repro = next((c for c in cells if c["frac"] == ENTRY01["frac"] and c["wd"] == ENTRY01["wd"]), None)
    summary = dict(
        p=runs[0]["p"] if runs else None, seed=runs[0]["seed"] if runs else None, cap=cap,
        fracs=fracs, wds=wds, n_runs=len(cells), delay_grok=DELAY_GROK, counts=counts,
        fastest=dict(frac=fastest["frac"], wd=fastest["wd"], t_gen=fastest["t_gen"]) if fastest else None,
        entry01=ENTRY01, repro=dict(t_mem=repro["t_mem"], t_gen=repro["t_gen"]) if repro else None,
        log_columns=runs[0]["log_columns"] if runs else None,
        # wall-clock span of the sweep: earliest run start to latest run finish (runs share 2 CPU cores)
        wall_hours=round((max(os.path.getmtime(f) for f in files) - min(os.path.getmtime(f) - json.load(open(f))["seconds"] for f in files)) / 3600, 1) if runs else None,
        cells=cells,
    )
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), separators=(",", ":"))

    # static figure for the README
    colors = {"comprehension": "#2f5d8a", "grokking": "#c2571f", "memorization": "#74808c", "confusion": "#6b7a3a"}
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for c in cells:
        x, y = fracs.index(c["frac"]), wds.index(c["wd"])
        ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, color=colors[c["phase"]]))
        label = f"{c['t_gen']:,}" if c["t_gen"] is not None else "—"
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.5, len(fracs) - 0.5); ax.set_ylim(-0.5, len(wds) - 0.5)
    ax.set_xticks(range(len(fracs)), [f"{int(f*100)}%" for f in fracs])
    ax.set_yticks(range(len(wds)), [f"{w:g}" for w in wds])
    ax.set_xlabel("training fraction"); ax.set_ylabel("weight decay")
    ax.set_title(f"Epoch test accuracy first ≥ 99% (— = not within {cap:,})", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in colors.values()]
    ax.legend(handles, colors.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False, fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "phase_diagram.png"), dpi=140); plt.close()

    print(f"{len(cells)} runs | phases {counts} | fastest {summary['fastest']} | "
          f"entry-01 cell re-run: {summary['repro']} (entry 01: t_mem 150, t_gen 6700) | {summary['wall_hours']} h wall clock")
    return summary


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        main()
