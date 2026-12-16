"""Build the entry 04 page: results/summary.json + writeup.py prose -> docs/04-s5-composition/index.html."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from zoo.site import render  # noqa: E402
from zoo.groups import S5_CLASSES, S5_IRREPS  # noqa: E402
import writeup  # noqa: E402


def art():
    # Two permutations of 5 strands drawn one after the other: their product.
    a, b = [2, 0, 4, 1, 3], [1, 3, 0, 4, 2]
    xs = [20 + 41 * i for i in range(5)]
    parts = []
    for row, perm, color in [(0, b, "var(--c1)"), (1, a, "var(--c2)")]:
        y0, y1 = 20 + row * 82, 20 + (row + 1) * 82
        for i, j in enumerate(perm):
            parts.append(f'<path d="M{xs[i]} {y0} C{xs[i]} {y0 + 45} {xs[j]} {y1 - 45} {xs[j]} {y1}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" opacity="0.85"/>')
    for row in range(3):
        for x in xs:
            parts.append(f'<circle cx="{x}" cy="{20 + row * 82}" r="5" fill="var(--ink)"/>')
    return f'<svg viewBox="0 0 204 204" role="img" aria-label="Two permutations of five strands composed">{"".join(parts)}</svg>'


def char_table_html():
    head = "".join(f"<th>{'·'.join(map(str, c))}</th>" for c in S5_CLASSES)
    sizes = [1, 10, 15, 20, 20, 30, 24]
    rows = "".join(f"<tr><td>{name}</td><td class='num'>{d}</td>{''.join(f'<td class=num>{v}</td>' for v in chi)}</tr>"
                   for name, d, chi in S5_IRREPS)
    return (f"<div class='tbl'><table class='chartab'><thead><tr><th>irrep</th><th>dim</th>{head}</tr>"
            f"<tr><td class='muted'>elements in class</td><td></td>{''.join(f'<td class=num>{s}</td>' for s in sizes)}</tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


SCRIPT = r"""
const S = D.seeds, IR = D.irreps;
const short = n => ({ "trivial": "trivial", "sign": "sign", "standard": "standard (4)", "standard x sign": "standard × sign (4)",
  "5d (3,2)": "5d (3,2)", "5d (2,2,1)": "5d (2,2,1)", "6d (3,1,1)": "6d (3,1,1)" })[n] || n;
const seedColor = i => [css("--c1"), css("--c2"), css("--c3"), css("--c4")][i % 4];
fill(Object.assign({ n_seeds: S.length }, window.EXTRA_K || {}));

function drawFVE() {
  Plotly.react("fvePlot", S.map((s, i) => ({ type: "bar", name: `seed ${s.seed}`, x: IR.map(r => short(r.name)).slice(1), y: s.logit_fve.slice(1),
    marker: { color: seedColor(i) }, hovertemplate: "%{x}: %{y:.1%}<extra>seed " + s.seed + "</extra>" })),
    layout({ barmode: "group", xaxis: ax("irreducible representation"), yaxis: ax("share of logit variance", { tickformat: ".0%" }) }), cfg);
}
let sel = 0;
function drawEnergy() {
  const s = S[sel];
  const x = IR.map(r => short(r.name));
  Plotly.react("energyPlot", [
    { type: "bar", name: "left embedding", x, y: s.energy_left, marker: { color: css("--c1") } },
    { type: "bar", name: "right embedding", x, y: s.energy_right, marker: { color: css("--c3") } },
    { type: "bar", name: "unembedding", x, y: s.energy_unembed, marker: { color: css("--c2") } },
    { type: "scatter", mode: "markers", name: "random weights (d²/120)", x, y: IR.map(r => r.dim * r.dim / 120), marker: { symbol: "line-ew-open", size: 22, color: css("--muted"), line: { width: 2 } } },
  ], layout({ barmode: "group", xaxis: ax(""), yaxis: ax("share of squared weight norm", { tickformat: ".0%" }) }), cfg);
  const P = s.progress, ep = P.map(r => r.epoch);
  Plotly.react("progPlot", [
    { x: ep, y: P.map(r => r.train_loss), name: "train", line: { color: css("--c1"), width: 2 } },
    { x: ep, y: P.map(r => r.test_loss), name: "test", line: { color: css("--c2"), width: 2 } },
    { x: ep, y: P.map(r => r.restricted_loss), name: "restricted (key irreps only)", line: { color: css("--c3"), width: 2 } },
    { x: ep, y: P.map(r => r.excluded_loss), name: "excluded (key irreps removed, train)", line: { color: css("--c4"), width: 2 } },
  ], layout({ xaxis: ax("epoch"), yaxis: ax("cross-entropy", { type: "log", exponentformat: "power" }) }), cfg);
  document.getElementById("seedCap").textContent = `Seed ${s.seed}: key irreps ${s.key.map(short).join(", ")}. Train accuracy reached 99% at epoch ${fmt(s.t_mem)}, test accuracy at ${fmt(s.t_gen)}.`;
}
(function chips() {
  const box = document.getElementById("seedChips");
  box.innerHTML = S.map((s, i) => `<button class="chip" type="button" data-i="${i}" aria-pressed="${i === sel}">seed ${s.seed}</button>`).join("");
  box.querySelectorAll(".chip").forEach(b => b.addEventListener("click", () => { sel = +b.dataset.i; box.querySelectorAll(".chip").forEach(x => x.setAttribute("aria-pressed", x === b)); drawEnergy(); }));
})();
document.getElementById("seedRows").innerHTML = S.map(s => `<tr><td class="num">${s.seed}</td><td class="num">${fmt(s.t_mem)}</td><td class="num">${fmt(s.t_gen)}</td>
  <td>${s.key.map(short).join(", ")}</td><td class="num">${pct(s.total_fve)}</td><td class="num">${pct(s.test_acc)}</td>
  <td class="num">${pct(s.ablate_key_acc)}</td><td class="num">${s.ablate_others_acc == null ? "—" : pct(s.ablate_others_acc)}</td></tr>`).join("");
document.getElementById("seedList").innerHTML = S.map(s => `<li>Network ${s.seed} (seed ${s.seed}): ${s.key.map(short).join(", ")}</li>`).join("");
document.getElementById("singleRows").innerHTML = S.map(s => `<tr><td class="num">${s.seed}</td>${s.ablate_single_acc.map((v, i) => {
  const key = s.key_idx.includes(i + 1); return `<td class="num">${key ? "<b>" : ""}${pct(v)}${key ? "</b>" : ""}</td>`; }).join("")}</tr>`).join("");
document.getElementById("fitRows").innerHTML = S.map(s => `<tr><td class="num">${s.seed}</td><td class="num">${pct(s.total_fve)}</td><td class="num">${pct(s.fve_any_function)}</td><td class="num">${s.f_identity.toFixed(1)}</td><td class="num">${s.f_next.toFixed(1)}</td></tr>`).join("");
(function () {
  const gap = s => s.fve_any_function - s.total_fve;
  const small = S.filter(s => gap(s) < 0.05), big = S.filter(s => gap(s) >= 0.05);
  const names = xs => xs.map(s => s.seed).join(" and ");
  let t = "";
  if (small.length) t += `For network${small.length > 1 ? "s" : ""} ${names(small)} it adds almost nothing, so wherever ${small.length > 1 ? "their" : "its"} logits use the group structure, they use it through characters, as the paper describes. `;
  if (big.length) t += big.map(s => `Network ${s.seed} gains ${Math.round(100 * gap(s))} points (${pct(s.total_fve)} to ${pct(s.fve_any_function)}), so it also reads its representations through a weighting other than the plain trace.`).join(" ");
  document.getElementById("anySentence").textContent = t;
})();
function drawAll() { drawFVE(); drawEnergy(); }
drawAll(); onTheme(drawAll);
"""


def main():
    data = json.load(open(os.path.join(HERE, "results", "summary.json")))
    body = writeup.BODY.replace("<!--CHARTABLE-->", char_table_html())
    html = render(
        n="04", title="Group Composition in S₅", description=writeup.DESCRIPTION, lede=writeup.LEDE,
        byline="Building on Chughtai, Chan &amp; Nanda (2023), A toy model of universality.",
        code_path="entries/04-s5-composition", art_svg=art(), facts=writeup.FACTS, body=body,
        data=data, script=writeup.EXTRA_JS + SCRIPT, references=writeup.REFERENCES,
        css=".chartab td, .chartab th { padding-right: 0.7rem; } .chartab .muted { color: var(--muted); font-size: 0.85rem; }",
    )
    out = os.path.join(ROOT, "docs", "04-s5-composition", "index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(html)
    print(out, len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
