"""Entry 02 - Grokking phase diagram.

Train the Mod 113 model (entry 01) on (a + b) mod 113 over a grid of
training fraction x weight decay and record, for each cell:
  t_mem   first epoch with train accuracy >= 99%
  t_gen   first epoch with test accuracy >= 99%
  final train / test accuracy and loss, weight norm, and a logged curve.

Everything else matches entry 01: same architecture, full-batch AdamW,
lr 1e-3, betas (0.9, 0.98), seed 0 for both the data split and the init.
So the cell (frac 0.3, wd 1.0) is a re-run of entry 01.

A run stops once both thresholds are reached, or at --cap epochs.
Results are written per run to runs/, so the sweep can resume.

    python sweep.py                 # full grid, 2 worker processes
    python sweep.py --workers 1     # one at a time
"""
import argparse, itertools, json, os, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

FRACS = [0.2, 0.3, 0.4, 0.5, 0.6]
WDS = [0.0, 0.1, 0.3, 1.0, 3.0]


def run_name(frac, wd):
    return f"frac{frac:.2f}_wd{wd:g}"


def train_one(cfg):
    import torch
    import torch.nn.functional as F
    from zoo.transformer import OneLayerTransformer, make_data

    torch.set_num_threads(cfg["threads"])
    frac, wd, cap, p, seed = cfg["frac"], cfg["wd"], cfg["cap"], cfg["p"], cfg["seed"]
    out = os.path.join(cfg["out"], run_name(frac, wd) + ".json")
    if os.path.exists(out):
        return out

    torch.manual_seed(seed)
    tokens, labels, tr, te = make_data(p, frac, seed)
    model = OneLayerTransformer(p=p)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))
    xtr, ytr, xte, yte = tokens[tr], labels[tr], tokens[te], labels[te]

    log, t_mem, t_gen, t0 = [], None, None, time.time()
    for epoch in range(cap + 1):
        logits = model(xtr)
        loss = F.cross_entropy(logits.double(), ytr)
        if epoch % 50 == 0 or epoch == cap:
            with torch.no_grad():
                tl = model(xte)
                test_loss = F.cross_entropy(tl.double(), yte).item()
                test_acc = (tl.argmax(-1) == yte).float().mean().item()
                train_acc = (logits.argmax(-1) == ytr).float().mean().item()
                wnorm = sum((q ** 2).sum() for q in model.parameters()).sqrt().item()
            log.append([epoch, float(f"{loss.item():.4g}"), float(f"{test_loss:.4g}"),
                        round(train_acc, 4), round(test_acc, 4), round(wnorm, 2)])
            if t_mem is None and train_acc >= 0.99:
                t_mem = epoch
            if t_gen is None and test_acc >= 0.99:
                t_gen = epoch
            if t_mem is not None and t_gen is not None:
                break
        if epoch == cap:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    last = log[-1]
    res = dict(frac=frac, wd=wd, p=p, seed=seed, cap=cap, t_mem=t_mem, t_gen=t_gen,
               stopped_at=last[0], final_train_loss=last[1], final_test_loss=last[2],
               final_train_acc=last[3], final_test_acc=last[4], final_weight_norm=last[5],
               seconds=round(time.time() - t0, 1),
               log_columns=["epoch", "train_loss", "test_loss", "train_acc", "test_acc", "weight_norm"],
               log=log)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, out)
    print(f"{run_name(frac, wd)}: t_mem={t_mem} t_gen={t_gen} stop={last[0]} "
          f"test_acc={last[4]:.3f} |w|={last[5]:.1f} ({res['seconds']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Most expensive (large frac, likely to hit the cap) first, for load balance.
    grid = sorted(itertools.product(FRACS, WDS), key=lambda c: (c[1] >= 1.0, -c[0]))
    cfgs = [dict(frac=f, wd=w, cap=args.cap, p=args.p, seed=args.seed, threads=args.threads, out=args.out)
            for f, w in grid]
    todo = [c for c in cfgs if not os.path.exists(os.path.join(args.out, run_name(c["frac"], c["wd"]) + ".json"))]
    print(f"{len(cfgs)} runs in grid, {len(todo)} to do, {args.workers} workers x {args.threads} threads", flush=True)
    if args.workers == 1:
        for c in todo:
            train_one(c)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(train_one, todo):
                pass
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
