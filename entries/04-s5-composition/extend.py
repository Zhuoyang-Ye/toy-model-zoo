"""Continue finished S5 runs so weight decay can finish the cleanup phase.

train.py stops 5,000 epochs after test accuracy reaches 99%. In Chughtai et al.'s
S5 runs, cleanup lasts about 30,000 epochs, and the representation analysis is
only clean once it is done. This script continues every finished seed until
`--after` epochs past its generalization epoch.

The saved runs keep their final weights but not AdamW's running averages, so the
optimizer state is rebuilt first: 1,000 steps with learning rate 0 (weights do not
move, the averages fill in), then training resumes with the original settings.
Every seed goes through the same procedure. Continuation is checkpointed and
resumable like train.py.

    python extend.py                  # all finished seeds, to t_gen + 25,000 epochs
"""
import argparse, glob, json, os, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

WARMUP = 1000


def extend_one(cfg):
    import torch
    import torch.nn.functional as F
    from train import build_model, make_data

    torch.set_num_threads(cfg["threads"])
    path = cfg["path"]
    res = json.load(open(path))
    seed, t_gen = res["seed"], res["t_gen"]
    # a run that hit the cap just short of 99% (t_gen None) continues until it gets there, then `after` more
    end = t_gen + cfg["after"] if t_gen is not None else None
    if end is not None and res["stopped_at"] >= end:
        return f"seed{seed}: already at {res['stopped_at']}"
    out = path[:-5]
    partial = out + ".extend.partial.pt"
    a, b, c, tr, te = make_data(res["frac"], seed)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=res["wd"], betas=(0.9, 0.98))
    log, first, c0, cpu_before = res["log"], res["stopped_at"], time.process_time(), 0.0

    def loss_fn():
        return F.cross_entropy(model(a[tr], b[tr]).double(), c[tr])

    if os.path.exists(partial):
        ck = torch.load(partial, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        log, start, cpu_before, t_gen, end = ck["log"], ck["epoch"], ck["cpu"], ck["t_gen"], ck["end"]
        print(f"seed{seed}: resuming continuation at epoch {start}", flush=True)
    else:
        model.load_state_dict(torch.load(out + ".pt"))
        for g in opt.param_groups:
            g["lr"] = 0.0
        for _ in range(WARMUP):  # rebuild AdamW's running averages without moving the weights
            opt.zero_grad(); loss_fn().backward(); opt.step()
        for g in opt.param_groups:
            g["lr"] = 1e-3
        start = first
        print(f"seed{seed}: continuing from epoch {first} to {end if end is not None else 'test acc >= 99% + ' + str(cfg['after'])}", flush=True)

    for epoch in range(start, first + 200001):
        if epoch % 500 == 0 and epoch > start:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), log=log, epoch=epoch, t_gen=t_gen, end=end,
                            cpu=cpu_before + time.process_time() - c0), partial + ".tmp")
            os.replace(partial + ".tmp", partial)
            torch.save(model.state_dict(), os.path.join(out + "_ckpts", f"{epoch:06d}.pt"))
        logits = model(a[tr], b[tr])
        loss = F.cross_entropy(logits.double(), c[tr])
        if (epoch % 100 == 0 and epoch != first) or epoch == end:
            with torch.no_grad():
                tl = model(a[te], b[te])
                log.append([epoch, float(f"{loss.item():.4g}"), float(f"{F.cross_entropy(tl.double(), c[te]).item():.4g}"),
                            round((logits.argmax(-1) == c[tr]).float().mean().item(), 4),
                            round((tl.argmax(-1) == c[te]).float().mean().item(), 4),
                            round(sum((q ** 2).sum() for q in model.parameters()).sqrt().item(), 2)])
            if t_gen is None and log[-1][4] >= 0.99:
                t_gen = epoch
                end = t_gen + cfg["after"]
                print(f"seed{seed}: test accuracy reached 99% at epoch {t_gen}; continuing to {end}", flush=True)
        if epoch == end:
            break
        opt.zero_grad(); loss.backward(); opt.step()

    torch.save(model.state_dict(), out + ".pt")
    torch.save(model.state_dict(), os.path.join(out + "_ckpts", f"{end:06d}.pt"))
    res.update(log=log, stopped_at=end, t_gen=t_gen, final_test_acc=log[-1][4], final_test_loss=log[-1][2],
               cpu_seconds=round(res.get("cpu_seconds", 0) + cpu_before + time.process_time() - c0, 1),
               continued=dict(from_epoch=first, to_epoch=end, optimizer_warmup_steps=WARMUP))
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    if os.path.exists(partial):
        os.remove(partial)
    msg = f"seed{seed}: continued {first} -> {end}, test_acc={log[-1][4]:.4f}, |w|={log[-1][5]}"
    print(msg, flush=True)
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", type=int, default=25000, help="train until t_gen + this many epochs")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.runs, "seed*.json")))
    cfgs = [dict(path=p, after=args.after, threads=args.threads) for p in paths]
    print(f"{len(cfgs)} runs to check", flush=True)
    with mp.get_context("spawn").Pool(max(1, min(args.workers, len(cfgs)))) as pool:
        for _ in pool.imap_unordered(extend_one, cfgs):
            pass
    print("EXTEND DONE", flush=True)


if __name__ == "__main__":
    main()
