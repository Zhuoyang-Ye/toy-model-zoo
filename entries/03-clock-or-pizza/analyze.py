"""Clock-or-pizza diagnostics for every trained run, after Zhong et al. (2023).

gradient symmetry
    For each input pair (a, b) and answer c, the cosine similarity between the
    gradient of logit c with respect to the embedding of a and with respect to
    the embedding of b, averaged over all pairs. Pizza reads the inputs through
    E_a + E_b, so the two gradients match (near 1). The clock multiplies the two
    inputs' rotations, so they differ.

distance irrelevance (Zhong et al.'s Definition 4.2)
    q = mean over d of std(correct logit | a - b = d) / std(correct logit), with
    the raw correct-answer logit Q[a, b, (a + b) mod p]. Clock: the correct logit
    doesn't care about a - b, so the spread within each d matches the overall
    spread (q near 1). Pizza: its confidence follows |cos(w (a - b) / 2)|, so
    pairs with the same a - b agree with each other (q lower).

classification (Zhong et al.'s rule): pizza if gradient symmetry > 0.98 and
    distance irrelevance < 0.6, otherwise clock.

Writes results/summary.json and results/clock_or_pizza.png.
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
from train import build_model  # noqa: E402
from zoo.transformer import make_data  # noqa: E402

torch.set_grad_enabled(False)


def logits_from_x(model, x):
    h = x[:, -1] + model.attn(x)
    post = F.relu(h @ model.W_in.T + model.b_in)
    h = h + post @ model.W_out.T + model.b_out
    return h @ model.W_U


def embed(model, tokens):
    return F.embedding(tokens, model.W_E.T) + model.W_pos


def gradient_symmetry(model, tokens, answers):
    with torch.enable_grad():
        x = embed(model, tokens).detach().requires_grad_(True)
        logits = logits_from_x(model, x)
        logits.gather(1, answers[:, None]).sum().backward()
    g0, g1 = x.grad[:, 0], x.grad[:, 1]
    cos = (g0 * g1).sum(-1) / (g0.norm(dim=-1) * g1.norm(dim=-1) + 1e-12)
    return float(cos.mean())


def fourier_norms(model, p):
    WE = model.W_E[:, :p].numpy()
    F_ = np.fft.rfft(WE, axis=1)  # [d_model, p//2 + 1]
    return np.sqrt((np.abs(F_[:, 1:]) ** 2).sum(0))  # frequency 1..p//2


def analyze_run(path):
    res = json.load(open(path))
    p, alpha = res["p"], res["alpha"]
    model = build_model(p, alpha)
    model.load_state_dict(torch.load(path.replace(".json", ".pt")))
    tokens, labels, tr, te = make_data(p, res["frac"], res["seed"])
    a, b = tokens[:, 0], tokens[:, 1]
    logits = model(tokens)
    test_acc = float((logits[te].argmax(-1) == labels[te]).float().mean())
    sym_correct = gradient_symmetry(model, tokens, labels)
    g = torch.Generator().manual_seed(0)
    sym_random = gradient_symmetry(model, tokens, torch.randint(0, p, (len(tokens),), generator=g))
    centered = logits - logits.mean(1, keepdim=True)
    q = centered.gather(1, labels[:, None])[:, 0].numpy()
    d = ((a - b) % p).numpy()
    by_d = np.array([q[d == k].mean() for k in range(p)])
    dist_dep = float(((by_d[d] - q.mean()) ** 2).mean() / q.var())
    raw = logits.gather(1, labels[:, None])[:, 0].numpy()
    dist_irr = float(np.mean([raw[d == k].std() for k in range(p)]) / raw.std())
    norms = fourier_norms(model, p)
    order = np.argsort(-norms)
    top = [int(k) + 1 for k in order[:6]]
    share = float((norms[order[:5]] ** 2).sum() / (norms ** 2).sum())
    out = dict(alpha=alpha, seed=res["seed"], test_acc=test_acc, final_test_loss=res["final_test_loss"],
               grad_symmetry=round(sym_correct, 4), grad_symmetry_random_c=round(sym_random, 4),
               distance_dependence=round(dist_dep, 4), distance_irrelevance=round(dist_irr, 4),
               algorithm="pizza" if (sym_random > 0.98 and dist_irr < 0.6) else "clock",
               top_freqs=top, top5_share=round(share, 4),
               by_distance=[round(float(v / q.mean()), 4) for v in by_d], seconds=res["seconds"],
               curve=res["log"])
    # extras for the page, kept small
    k = top[0]
    w = 2 * np.pi * k / p
    WE = model.W_E[:, :p].numpy()
    c, s = np.cos(w * np.arange(p)), np.sin(w * np.arange(p))
    coef_c, coef_s = WE @ c, WE @ s
    u = coef_c / (np.linalg.norm(coef_c) + 1e-12)
    v = coef_s - (coef_s @ u) * u
    v = v / (np.linalg.norm(v) + 1e-12)
    out["circle"] = dict(freq=k, x=[round(float(t), 3) for t in WE.T @ u], y=[round(float(t), 3) for t in WE.T @ v])
    out["correct_logit_grid"] = np.round(q.reshape(p, p) / q.mean(), 2).tolist()
    return out


def main():
    paths = sorted(glob.glob(os.path.join(HERE, "runs", "*.json")))
    runs = [analyze_run(pth) for pth in paths]
    for r in runs:
        print(f"alpha {r['alpha']:.2f} seed {r['seed']}: acc {r['test_acc']:.4f} | grad sym {r['grad_symmetry_random_c']:.3f} "
              f"| distance irrelevance {r['distance_irrelevance']:.3f} | {r['algorithm']} | freqs {r['top_freqs'][:5]}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    keep_grid = {(1.0, 0), (0.0, 0)}
    slim = [{k: v for k, v in r.items() if k not in ("correct_logit_grid", "circle") or (r["alpha"], r["seed"]) in keep_grid}
            for r in runs]
    p = json.load(open(paths[0]))["p"] if paths else None
    json.dump(dict(p=p, runs=slim), open(os.path.join(HERE, "results", "summary.json"), "w"), separators=(",", ":"))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in runs:
        ax[0].scatter(r["grad_symmetry_random_c"], r["distance_irrelevance"], c=[plt.cm.viridis(r["alpha"])], s=60, edgecolors="k")
        ax[0].annotate(f"α={r['alpha']:g}", (r["grad_symmetry_random_c"], r["distance_irrelevance"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax[0].axvline(0.98, ls=":", c="gray"); ax[0].axhline(0.6, ls=":", c="gray")
    ax[0].set_xlabel("gradient symmetry"); ax[0].set_ylabel("distance irrelevance")
    for r in runs:
        if r["seed"] == 0:
            ax[1].plot(range(len(r["by_distance"])), r["by_distance"], color=plt.cm.viridis(r["alpha"]), label=f"α={r['alpha']:g}")
    ax[1].set_xlabel("(a − b) mod p"); ax[1].set_ylabel("correct logit / its mean"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "clock_or_pizza.png"), dpi=130); plt.close()


if __name__ == "__main__":
    main()
