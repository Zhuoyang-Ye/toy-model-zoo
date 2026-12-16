"""Reverse-engineer the S5 composition MLPs with the character table of S5.

For each seed:
  1. Representation content of each weight matrix: the share of its squared norm
     in each isotypic component (one per irreducible representation of S5).
  2. The algorithm on the logits. Chughtai et al. (2023) propose that the network
     computes logit(a, b, c) ~ sum_r w_r * chi_r(a b c^-1), which peaks at c = a b.
     The characters of different irreps are orthogonal over c, so the fraction of
     (centered) logit variance each irrep explains adds up across irreps.
  3. Ablations: delete the key irreps from both embeddings, versus deleting every
     other non-trivial irrep.
  4. Progress measures over training checkpoints: restricted loss (logits reduced
     to the key irreps' character terms) and excluded loss (those terms removed).
Writes results/summary.json and results/s5.png.
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from train import build_model, make_data  # noqa: E402
from zoo.groups import symmetric_group, s5_characters, isotypic_projectors, S5_IRREPS  # noqa: E402

torch.set_grad_enabled(False)
elems, MUL, INV, IDENT = symmetric_group(5)
N = len(elems)
CHI = s5_characters(elems)
NAMES = [n for n, _, _ in S5_IRREPS]
DIMS = [d for _, d, _ in S5_IRREPS]
P = isotypic_projectors(CHI, DIMS, MUL, INV)  # [7, N, N]
KEY_THRESHOLD = 0.01  # an irrep is "key" if it explains >= 1% of logit variance


def energy(W):
    """W: [N, k], one function on G per column. Share of squared norm per irrep."""
    tot = (W ** 2).sum()
    return [float(((P[r] @ W) ** 2).sum() / tot) for r in range(len(DIMS))]


def char_features():
    a = np.repeat(np.arange(N), N)
    b = np.tile(np.arange(N), N)
    ab = MUL[a, b]
    g = MUL[ab[:, None], INV[None, :]]  # a b c^-1 for every pair and candidate c: [N*N, N]
    return a, b, g


A, B, G_ABC = char_features()


def logit_fve(L):
    """L: [N*N, N] logits. Per-irrep fraction of centered-logit variance."""
    Lc = L - L.mean(1, keepdims=True)
    tot = (Lc ** 2).sum()
    out = []
    for r in range(len(DIMS)):
        Fr = CHI[r][G_ABC]
        Fr = Fr - Fr.mean(1, keepdims=True)
        nf = (Fr ** 2).sum()
        out.append(0.0 if nf == 0 else float((Lc * Fr).sum() ** 2 / (nf * tot)))
    return out


def restricted_excluded(L, keys):
    Lc = L - L.mean(1, keepdims=True)
    proj = np.zeros_like(Lc)
    for r in keys:
        Fr = CHI[r][G_ABC]
        Fr = Fr - Fr.mean(1, keepdims=True)
        proj += (Lc * Fr).sum() / (Fr ** 2).sum() * Fr
    return proj + L.mean(1, keepdims=True), L - proj


def ce(L, idx, c):
    return float(F.cross_entropy(torch.tensor(L[idx]), torch.tensor(c[idx])))


def acc(L, idx, c):
    return float((L[idx].argmax(-1) == c[idx]).mean())


def all_logits(model):
    return model(torch.tensor(A), torch.tensor(B)).double().numpy()


def with_embeddings(model, Wl, Wr):
    m = build_model()
    m.load_state_dict(model.state_dict())
    m.W_left.data = torch.tensor(Wl, dtype=torch.float32)
    m.W_right.data = torch.tensor(Wr, dtype=torch.float32)
    return m


def analyze_seed(path):
    res = json.load(open(path))
    seed = res["seed"]
    a, b, c, tr, te = make_data(res["frac"], seed)
    c = c.numpy(); tr = tr.numpy(); te = te.numpy()
    model = build_model()
    model.load_state_dict(torch.load(path.replace(".json", ".pt")))
    L = all_logits(model)
    Wl, Wr = model.W_left.numpy().astype(float), model.W_right.numpy().astype(float)
    WU = model.W_U.numpy().T.astype(float)  # [N, d_hidden]
    fve = logit_fve(L)
    # broader test: share of centered-logit variance that is ANY function of the group element a b c^-1
    Lc = L - L.mean(1, keepdims=True)
    f = np.bincount(G_ABC.ravel(), weights=Lc.ravel(), minlength=N) / np.bincount(G_ABC.ravel(), minlength=N)
    fve_any = float((f[G_ABC] ** 2).sum() / (Lc ** 2).sum())
    keys = [r for r in range(1, len(DIMS)) if fve[r] >= KEY_THRESHOLD]
    others = [r for r in range(1, len(DIMS)) if r not in keys]

    def ablate(rs):
        keep = np.eye(N) - sum(P[r] for r in rs)
        return acc(all_logits(with_embeddings(model, keep @ Wl, keep @ Wr)), te, c)

    restr, excl = restricted_excluded(L, keys)
    out = dict(
        seed=seed, t_mem=res["t_mem"], t_gen=res["t_gen"], stopped_at=res["stopped_at"],
        test_acc=acc(L, te, c), seconds=res["seconds"],
        energy_left=energy(Wl), energy_right=energy(Wr), energy_unembed=energy(WU),
        logit_fve=fve, total_fve=float(sum(fve)), fve_any_function=fve_any,
        f_identity=float(f[IDENT]), f_next=float(np.sort(f)[-2]),
        key=[NAMES[r] for r in keys], key_idx=keys, continued=res.get("continued"),
        restricted_loss_all=ce(restr, np.arange(N * N), c), excluded_loss_train=ce(excl, tr, c),
        ablate_key_acc=ablate(keys), ablate_others_acc=ablate(others) if others else None,
        ablate_single_acc=[ablate([r]) for r in range(1, len(DIMS))],  # remove one non-trivial irrep at a time
        curve=res["log"][::5] + ([res["log"][-1]] if (len(res["log"]) - 1) % 5 else []),  # every 500 epochs
    )
    # progress measures across checkpoints
    prog = []
    cks = sorted(glob.glob(path.replace(".json", "_ckpts/*.pt")))
    step = max(1, len(cks) // 120)  # about 120 points per seed is plenty for the page
    for ck in cks[::step] + ([cks[-1]] if (len(cks) - 1) % step else []):
        m = build_model(); m.load_state_dict(torch.load(ck))
        Lk = all_logits(m)
        rk, ek = restricted_excluded(Lk, keys)
        e = energy(m.W_left.numpy().astype(float))
        prog.append(dict(epoch=int(os.path.basename(ck)[:-3]), train_loss=ce(Lk, tr, c), test_loss=ce(Lk, te, c),
                         restricted_loss=ce(rk, np.arange(N * N), c), excluded_loss=ce(ek, tr, c),
                         key_energy_left=float(sum(e[r] for r in keys))))
    out["progress"] = prog
    return out


def main():
    paths = sorted(glob.glob(os.path.join(HERE, "runs", "seed*.json")))
    seeds = [analyze_seed(p) for p in paths]
    for s in seeds:
        print(f"seed {s['seed']}: t_mem {s['t_mem']} t_gen {s['t_gen']} acc {s['test_acc']:.4f} | key irreps {s['key']} | "
              f"logit FVE {s['total_fve']:.3f} {np.round(s['logit_fve'], 3).tolist()} | "
              f"ablate key -> {s['ablate_key_acc']:.4f}, ablate others -> {s['ablate_others_acc']}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(irreps=[dict(name=n, dim=d) for n, d in zip(NAMES, DIMS)], key_threshold=KEY_THRESHOLD, seeds=seeds),
              open(os.path.join(HERE, "results", "summary.json"), "w"), separators=(",", ":"))
    fig, ax = plt.subplots(1, len(seeds), figsize=(4 * len(seeds), 3.2), squeeze=False)
    for i, s in enumerate(seeds):
        ax[0, i].bar(range(len(DIMS)), s["logit_fve"], color=["#c2571f" if r in s["key_idx"] else "#9aa5b1" for r in range(len(DIMS))])
        ax[0, i].set_xticks(range(len(DIMS)), [n.split(" ")[0] if n != "standard x sign" else "std⊗sgn" for n in NAMES], rotation=45, fontsize=7)
        ax[0, i].set_title(f"seed {s['seed']}: logit variance by irrep", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "s5.png"), dpi=130); plt.close()


if __name__ == "__main__":
    main()
