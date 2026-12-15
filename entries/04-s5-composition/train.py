"""Entry 04 - Group composition in S5.

Learn a * b for permutations a, b of 5 elements (120 x 120 = 14,400 pairs), with
the one-hidden-layer MLP of Chughtai, Chan & Nanda (2023): separate left and right
embeddings, concatenated, one ReLU layer, then an unembedding over the 120 elements.

Three seeds, because the question here is not only which algorithm the network
learns but whether different seeds pick the same representations of the group.

    python train.py
"""
import argparse, json, os, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))


def build_model(N=120, d_embed=256, d_hidden=128):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GroupMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.W_left = nn.Parameter(torch.randn(N, d_embed) / d_embed ** 0.5)
            self.W_right = nn.Parameter(torch.randn(N, d_embed) / d_embed ** 0.5)
            self.W_in = nn.Parameter(torch.randn(2 * d_embed, d_hidden) / (2 * d_embed) ** 0.5)
            self.b_in = nn.Parameter(torch.zeros(d_hidden))
            self.W_U = nn.Parameter(torch.randn(d_hidden, N) / d_hidden ** 0.5)

        def forward(self, a, b, cache=None):
            # F.embedding rather than W[a]: its backward pass is deterministic on CPU, so runs reproduce exactly
            x = torch.cat([F.embedding(a, self.W_left), F.embedding(b, self.W_right)], dim=-1)
            h = torch.relu(x @ self.W_in + self.b_in)
            if cache is not None:
                cache["hidden"] = h
            return h @ self.W_U

    return GroupMLP()


def make_data(frac, seed):
    import numpy as np
    import torch
    from zoo.groups import symmetric_group

    elems, mul, inv, identity = symmetric_group(5)
    N = len(elems)
    a = torch.arange(N).repeat_interleave(N)
    b = torch.arange(N).repeat(N)
    c = torch.tensor(mul[a.numpy(), b.numpy()])
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N * N, generator=g)
    n_train = int(frac * N * N)
    return a, b, c, perm[:n_train], perm[n_train:]


def train_one(cfg):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(cfg["threads"])
    seed, out = cfg["seed"], os.path.join(cfg["out"], f"seed{cfg['seed']}")
    if os.path.exists(out + ".json"):
        return out
    os.makedirs(out + "_ckpts", exist_ok=True)
    torch.manual_seed(seed)
    a, b, c, tr, te = make_data(cfg["frac"], seed)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"], betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))
    log, t_mem, t_gen, stop_at, t0, start, cpu_before = [], None, None, cfg["cap"], time.time(), 0, 0.0
    partial = out + ".partial.pt"
    if os.path.exists(partial):  # resume an interrupted run exactly (full-batch training has no randomness)
        ck = torch.load(partial, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        log, t_mem, t_gen, stop_at, start, cpu_before = ck["log"], ck["t_mem"], ck["t_gen"], ck["stop_at"], ck["epoch"], ck["cpu"]
        if t_gen is None:
            stop_at = cfg["cap"]  # not generalized yet: adopt the current cap (lets a run be extended)
        print(f"seed{seed}: resuming at epoch {start}", flush=True)
    c0 = time.process_time()
    for epoch in range(start, cfg["cap"] + 1):
        if epoch % 500 == 0 and epoch > start:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log=log, t_mem=t_mem,
                            t_gen=t_gen, stop_at=stop_at, epoch=epoch, cpu=cpu_before + time.process_time() - c0), partial + ".tmp")
            os.replace(partial + ".tmp", partial)
        logits = model(a[tr], b[tr])
        loss = F.cross_entropy(logits.double(), c[tr])
        if epoch % 100 == 0 or epoch == stop_at:
            with torch.no_grad():
                tl = model(a[te], b[te])
                tr_acc = (logits.argmax(-1) == c[tr]).float().mean().item()
                te_acc = (tl.argmax(-1) == c[te]).float().mean().item()
                log.append([epoch, float(f"{loss.item():.4g}"), float(f"{F.cross_entropy(tl.double(), c[te]).item():.4g}"),
                            round(tr_acc, 4), round(te_acc, 4),
                            round(sum((q ** 2).sum() for q in model.parameters()).sqrt().item(), 2)])
            if t_mem is None and tr_acc >= 0.99:
                t_mem = epoch
            if t_gen is None and te_acc >= 0.99:
                t_gen = epoch
                stop_at = min(cfg["cap"], epoch + cfg["after"])  # keep training so weight decay can clean up
        if epoch % cfg["ckpt_every"] == 0 or epoch == stop_at:
            torch.save(model.state_dict(), os.path.join(out + "_ckpts", f"{epoch:06d}.pt"))
        if epoch == stop_at:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save(model.state_dict(), out + ".pt")
    res = dict(seed=seed, frac=cfg["frac"], wd=cfg["wd"], cap=cfg["cap"], t_mem=t_mem, t_gen=t_gen, stopped_at=log[-1][0],
               final_test_acc=log[-1][4], final_test_loss=log[-1][2], seconds=round(time.time() - t0, 1),
               cpu_seconds=round(cpu_before + time.process_time() - c0, 1),
               log_columns=["epoch", "train_loss", "test_loss", "train_acc", "test_acc", "weight_norm"], log=log)
    with open(out + ".json.tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".json.tmp", out + ".json")
    if os.path.exists(partial):
        os.remove(partial)
    print(f"seed{seed}: t_mem={t_mem} t_gen={t_gen} stop={log[-1][0]} test_acc={log[-1][4]:.4f} ({res['seconds']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--frac", type=float, default=0.4)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=160000, help="Chughtai et al. see S5 generalize around epoch 100k")
    ap.add_argument("--after", type=int, default=5000, help="epochs to keep training after test acc reaches 99%")
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = [dict(seed=s, frac=args.frac, wd=args.wd, cap=args.cap, after=args.after, ckpt_every=args.ckpt_every,
                 threads=args.threads, out=args.out) for s in args.seeds]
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
