"""Entry 05 - Sparse parity.

Inputs are n random bits x in {-1, +1}^n; the label is the product (XOR) of k of
them, at positions S that the network is never told. Following Barak et al. (2022),
a two-layer ReLU network is trained with online SGD (a fresh batch every step).
Loss stays at chance for a long time and then drops abruptly.

Two candidate hidden progress measures are logged:
  relevant_weight_share_vs_chance  share of first-layer weight norm on the k relevant
                                   inputs, divided by the chance share k/n
  relevant_movement_ratio          mean squared movement of first-layer weights since
                                   initialization on relevant inputs, divided by the same
                                   on irrelevant inputs (1 = no preference)
  relevant_gradient_ratio          the same comparison for the squared gradient of the loss
                                   on a fixed batch of 20,000 inputs (an estimate of the
                                   population gradient that Barak et al. analyze)
If SGD is steadily finding S, they should climb before the loss moves.

    python train.py                         # k = 3, n from 20 to 70, ten seeds each
    python train.py --ns 30 --ks 2 3 4 5 6                   # vary k at n = 30
    python train.py --ns 30 --ks 2 3 4 5 6 --bias_init 0.5   # same, with random initial biases
"""
import argparse, itertools, json, os, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))


def train_one(cfg):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(cfg["threads"])
    n, k, seed = cfg["n"], cfg["k"], cfg["seed"]
    tag = f"_bias{cfg['bias_init']:g}" if cfg["bias_init"] else ""
    out = os.path.join(cfg["out"], f"n{n}_k{k}_seed{seed}{tag}.json")
    if os.path.exists(out):
        return out
    g = torch.Generator().manual_seed(1000 + seed)
    S = torch.randperm(n, generator=g)[:k].sort().values
    torch.manual_seed(seed)
    W1 = (torch.randn(cfg["width"], n) / n ** 0.5).requires_grad_()
    b1 = (cfg["bias_init"] * torch.randn(cfg["width"])).requires_grad_()  # 0 = zero biases
    w2 = (torch.randn(cfg["width"]) / cfg["width"] ** 0.5).requires_grad_()
    W1_init = W1.detach().clone()
    params = [W1, b1, w2]
    opt = torch.optim.SGD(params, lr=cfg["lr"], weight_decay=cfg["wd"])

    def f(x):
        return torch.relu(x @ W1.T + b1) @ w2

    def sample(m):
        x = torch.randint(0, 2, (m, n), generator=g).float() * 2 - 1
        return x, x[:, S].prod(1)

    xte, yte = sample(4000)
    xpr, ypr = sample(20000)  # fixed probe batch for the population gradient
    mask = torch.zeros(n, dtype=torch.bool)
    mask[S] = True
    log, t_solve, t0 = [], None, time.time()
    for step in range(cfg["cap"] + 1):
        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                out_te = f(xte)
                te_loss = F.soft_margin_loss(out_te, yte).item()
                te_acc = ((out_te > 0).float() * 2 - 1 == yte).float().mean().item()
                sq = W1 ** 2
                rel_share = (sq[:, mask].sum() / sq.sum()).item() / (k / n)
                # movement since initialization, per input coordinate: relevant vs irrelevant
                mv = (W1 - W1_init) ** 2
                move_ratio = (mv[:, mask].mean() / mv[:, ~mask].mean()).item() if step > 0 else 1.0
            with torch.enable_grad():
                gW = torch.autograd.grad(F.soft_margin_loss(f(xpr), ypr), W1)[0] ** 2
            grad_ratio = (gW[:, mask].mean() / gW[:, ~mask].mean()).item()
            log.append([step, round(te_loss, 4), round(te_acc, 4), round(rel_share, 4), round(move_ratio, 4), round(grad_ratio, 4)])
            if t_solve is None and te_acc >= 0.99:
                t_solve = step
            if t_solve is not None and step >= t_solve + cfg["after"]:
                break
        if step == cfg["cap"]:
            break
        x, y = sample(cfg["batch"])
        loss = F.soft_margin_loss(f(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    res = dict(n=n, k=k, seed=seed, bias_init=cfg["bias_init"], S=S.tolist(), width=cfg["width"], lr=cfg["lr"], batch=cfg["batch"], wd=cfg["wd"],
               cap=cfg["cap"], t_solve=t_solve, stopped_at=log[-1][0], final_test_acc=log[-1][2],
               seconds=round(time.time() - t0, 1),
               log_columns=["step", "test_loss", "test_acc", "relevant_weight_share_vs_chance", "relevant_movement_ratio",
                            "relevant_gradient_ratio"],
               log=log)
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)
    print(f"n={n} k={k} seed={seed} bias_init={cfg['bias_init']}: solved at {t_solve} (test acc {log[-1][2]:.3f}, {res['seconds']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[20, 30, 40, 50, 60, 70])
    ap.add_argument("--ks", type=int, nargs="+", default=[3])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--bias_init", type=float, default=0.0, help="std of the initial first-layer biases (0 = all zero)")
    ap.add_argument("--cap", type=int, default=300000)
    ap.add_argument("--after", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = [dict(n=n, k=k, seed=s, bias_init=args.bias_init, width=args.width, lr=args.lr, batch=args.batch, wd=args.wd, cap=args.cap,
                 after=args.after, eval_every=args.eval_every, threads=args.threads, out=args.out)
            for k, n, s in itertools.product(sorted(args.ks, reverse=True), sorted(args.ns, reverse=True), args.seeds)]
    print(f"{len(cfgs)} runs, {args.workers} workers", flush=True)
    if args.workers == 1:
        for c in cfgs:
            train_one(c)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(train_one, cfgs):
                pass
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
