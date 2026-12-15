"""Entry 03 - Clock or Pizza.

Zhong et al. (2023) found that transformers trained on modular addition do not
always learn the "clock" algorithm of Nanda et al. (2023): with uniform
attention they tend to learn a different "pizza" algorithm. Here the entry 01
architecture gets an attention rate alpha,

    attention = alpha * softmax(QK^T / sqrt(d_head)) + (1 - alpha) * uniform,

so alpha = 1 is ordinary attention and alpha = 0 attends equally to every
position. Each alpha is trained with two seeds on (a + b) mod 59.

    python train.py             # all runs, 2 worker processes
"""
import argparse, itertools, json, os, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1]


def run_name(alpha, seed):
    return f"alpha{alpha:.2f}_seed{seed}"


def build_model(p, alpha):
    import torch
    import torch.nn.functional as F
    from zoo.transformer import OneLayerTransformer

    model = OneLayerTransformer(p=p)
    attn = model.attn
    H, Dh = attn.n_heads, attn.d_head

    def forward(x, cache=None):
        B, T, D = x.shape
        k = (x @ attn.W_K.reshape(H * Dh, D).T).reshape(B, T, H, Dh).transpose(1, 2)
        v = (x @ attn.W_V.reshape(H * Dh, D).T).reshape(B, T, H, Dh).transpose(1, 2)
        q = (x[:, -1] @ attn.W_Q.reshape(H * Dh, D).T).reshape(B, H, 1, Dh)
        learned = F.softmax((q @ k.transpose(-1, -2)) / Dh ** 0.5, dim=-1)
        pattern = alpha * learned + (1 - alpha) / T
        z = (pattern @ v).reshape(B, H * Dh)
        if cache is not None:
            cache["attn"] = pattern[:, :, 0]
        return z @ attn.W_O.T

    attn.forward = forward
    return model


def train_one(cfg):
    import torch
    import torch.nn.functional as F
    from zoo.transformer import make_data

    torch.set_num_threads(cfg["threads"])
    alpha, seed, p, epochs = cfg["alpha"], cfg["seed"], cfg["p"], cfg["epochs"]
    out = os.path.join(cfg["out"], run_name(alpha, seed))
    if os.path.exists(out + ".json"):
        return out
    torch.manual_seed(seed)
    tokens, labels, tr, te = make_data(p, cfg["frac"], seed)
    model = build_model(p, alpha)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"], betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))
    xtr, ytr, xte, yte = tokens[tr], labels[tr], tokens[te], labels[te]
    log, t0, t_gen, stop_at = [], time.time(), None, epochs
    for epoch in range(epochs + 1):
        logits = model(xtr)
        loss = F.cross_entropy(logits.double(), ytr)
        if epoch % 100 == 0 or epoch == stop_at:
            with torch.no_grad():
                tl = model(xte)
                te_acc = (tl.argmax(-1) == yte).float().mean().item()
                log.append([epoch, float(f"{loss.item():.4g}"), float(f"{F.cross_entropy(tl.double(), yte).item():.4g}"),
                            round((logits.argmax(-1) == ytr).float().mean().item(), 4), round(te_acc, 4)])
            if t_gen is None and te_acc >= 0.999:
                t_gen = epoch
                stop_at = min(epochs, epoch + cfg["after"])  # let weight decay finish cleaning up, then stop
        if epoch == stop_at:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save(model.state_dict(), out + ".pt")
    res = dict(alpha=alpha, seed=seed, p=p, frac=cfg["frac"], wd=cfg["wd"], epochs=epochs, t_gen=t_gen, stopped_at=log[-1][0],
               final_train_acc=log[-1][3], final_test_acc=log[-1][4], final_test_loss=log[-1][2],
               seconds=round(time.time() - t0, 1),
               log_columns=["epoch", "train_loss", "test_loss", "train_acc", "test_acc"], log=log)
    with open(out + ".json.tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".json.tmp", out + ".json")
    print(f"{run_name(alpha, seed)}: t_gen={t_gen} stop={log[-1][0]} test_acc={log[-1][4]:.4f} test_loss={log[-1][2]:.2e} ({res['seconds']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=5000, help="cap")
    ap.add_argument("--after", type=int, default=1500, help="epochs to keep training after test acc reaches 99.9%")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = [dict(alpha=a, seed=s, p=args.p, frac=args.frac, wd=args.wd, epochs=args.epochs, after=args.after,
                 threads=args.threads, out=args.out) for s, a in itertools.product(SEEDS, ALPHAS)]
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
