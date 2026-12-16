"""Build the entry 05 page: results/summary.json + writeup.py prose -> docs/05-sparse-parity/index.html."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from zoo.site import render  # noqa: E402
import writeup  # noqa: E402  (prose, written after reading the results)


def art():
    # 7 rows of 12 random-looking bits; three fixed columns (the hidden set) highlighted
    import random
    rnd = random.Random(5)
    cols, rows, S = 12, 7, {2, 7, 9}
    cells = []
    for r in range(rows):
        for c in range(cols):
            bit = rnd.random() < 0.5
            fill = "var(--c2)" if c in S else "var(--ink)"
            op = (0.95 if bit else 0.25) if c in S else (0.55 if bit else 0.12)
            cells.append(f'<rect x="{c * 17 + 1}" y="{r * 29 + 1}" width="15" height="27" rx="2" fill="{fill}" opacity="{op}"/>')
    return f'<svg viewBox="0 0 205 205" role="img" aria-label="Rows of random bits with three hidden positions highlighted">{"".join(cells)}</svg>'


SCRIPT = r"""
const T = D.table, C = Object.fromEntries(D.log_columns.map((k, i) => [k, i]));
const k3 = T.filter(r => r.k === 3);
const at = (n, k) => T.find(r => r.n === n && r.k === k);
fill(Object.assign({
  n_runs: D.n_runs,
  slope: D.slope_k3 == null ? "—" : D.slope_k3.toFixed(2),
  cv_range: (() => { const v = k3.map(r => r.cv).filter(x => x != null); return v.length ? `${Math.min(...v).toFixed(2)} to ${Math.max(...v).toFixed(2)}` : "—"; })(),
  cpu: D.total_cpu_minutes, width: D.width, lr: D.lr, batch: D.batch,
}, window.EXTRA_K || {}));

function drawScaling() {
  const xs = [], ys = [];
  k3.forEach(r => r.t_solve.forEach(t => { if (t != null) { xs.push(r.n * (1 + (Math.random() - 0.5) * 0.04)); ys.push(t); } }));
  Plotly.react("scalePlot", [
    { x: xs, y: ys, mode: "markers", name: "one seed", marker: { color: css("--c1"), size: 6, opacity: 0.55 }, hovertemplate: "n≈%{x:.0f}<br>%{y:,} steps<extra></extra>" },
    { x: k3.map(r => r.n), y: k3.map(r => r.median), mode: "lines+markers", name: "median", line: { color: css("--c2"), width: 2.5 }, marker: { size: 8 } },
  ], layout({ xaxis: ax("n, number of input bits (log scale)", { type: "log", tickvals: k3.map(r => r.n), ticktext: k3.map(r => String(r.n)) }),
              yaxis: ax("steps until test accuracy ≥ 99%", { type: "log" }) }), cfg);
}
function drawSpread() {
  Plotly.react("cvPlot", [
    { x: k3.map(r => String(r.n)), y: k3.map(r => r.cv), type: "bar", marker: { color: css("--c1") }, name: "measured", hovertemplate: "n=%{x}: CV %{y:.2f}<extra></extra>" },
  ], layout({ xaxis: ax("n", { type: "category" }), yaxis: ax("spread of solve times (sd / mean)", { range: [0, 1.15] }), showlegend: false,
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: css("--c2"), width: 2, dash: "dash" } }],
    annotations: [{ xref: "paper", x: 1, y: 1, yanchor: "bottom", xanchor: "right", showarrow: false, text: "lucky search would sit near 1", font: { color: css("--c2"), size: 11 } }] }), cfg);
}
let selN = 50;
function drawCurves() {
  const e = D.examples.find(x => x.k === 3 && x.n === selN);
  if (!e) return;
  const s = e.log.map(r => r[0] / e.t_solve);
  const w = e.log.map(r => r[C.relevant_weight_share_vs_chance]);
  const early = w.filter((_, i) => s[i] <= 0.3), mu = early.reduce((a, b) => a + b, 0) / early.length;
  const sd = Math.sqrt(early.reduce((a, b) => a + (b - mu) ** 2, 0) / early.length) || 1e-9;
  const z = w.map(v => (v - mu) / sd);
  Plotly.react("curvePlot", [
    { x: s, y: z, name: "weight on hidden bits", showlegend: false, line: { color: css("--c1"), width: 2 } },
    { x: s, y: e.log.map(r => r[C.test_acc]), name: "test accuracy", xaxis: "x2", yaxis: "y2", showlegend: false, line: { color: css("--c2"), width: 2 } },
  ], layout({ xaxis: ax("", { range: [0, 1.25], matches: "x2", showticklabels: false }),
    yaxis: ax("weight on hidden bits<br>(noise SDs)", { range: [-6, 40], domain: [0.44, 1] }),
    xaxis2: ax("step ÷ solve step", { range: [0, 1.25], anchor: "y2" }),
    yaxis2: ax("test accuracy", { range: [0.4, 1.03], domain: [0, 0.34], anchor: "x2" }),
    margin: { l: 64, r: 16, t: 16, b: 44 },
    shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: css("--muted"), width: 1, dash: "dot" } },
             { type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 4, y1: 4, line: { color: css("--c1"), width: 1, dash: "dash" } }] }), cfg);
  document.getElementById("curveCap").textContent = `n = ${selN}, k = 3, seed 0: solved at step ${fmt(e.t_solve)}. The x axis is rescaled so the solve sits at 1.`;
}
(function chips() {
  const box = document.getElementById("nChips");
  box.innerHTML = D.examples.filter(e => e.k === 3).map(e => `<button class="chip" type="button" data-n="${e.n}" aria-pressed="${e.n === selN}">n = ${e.n}</button>`).join("");
  box.querySelectorAll(".chip").forEach(b => b.addEventListener("click", () => { selN = +b.dataset.n; box.querySelectorAll(".chip").forEach(x => x.setAttribute("aria-pressed", x === b)); drawCurves(); }));
})();
const KX = D.kexp || [];
const ks = [...new Set(KX.map(r => r.k))].sort((a, b) => a - b);
const kcell = r => !r ? "—" : (r.solved < r.seeds ? `${r.solved}/${r.seeds} solved; ` : "") + (r.median == null ? `none within ${fmt(r.cap)}` : `${fmt(r.median)} <span class="muted">(${fmt(r.q25)}–${fmt(r.q75)})</span>`);
document.getElementById("kRows").innerHTML = ks.map(k => {
  const z = KX.find(r => r.k === k && !r.bias_init), b = KX.find(r => r.k === k && r.bias_init);
  return `<tr><td class="num">${k}</td><td>${k % 2 ? "odd" : "even"}</td><td class="num">${kcell(z)}</td><td class="num">${kcell(b)}</td></tr>`;
}).join("");
function drawK() {
  const series = [[0, "all-zero initial biases", css("--c2")], [1, "random initial biases", css("--c1")]].map(([isB, name, color]) => {
    const rows = ks.map(k => KX.find(r => r.k === k && (isB ? r.bias_init : !r.bias_init)));
    return { type: "bar", name, x: ks.map(k => `k = ${k}`), y: rows.map(r => r && r.median), marker: { color },
             customdata: rows.map(r => r ? `${r.solved}/${r.seeds} solved` : ""), hovertemplate: "%{x}: median %{y:,} steps<br>%{customdata}<extra>" + name + "</extra>" };
  });
  Plotly.react("kPlot", series, layout({ barmode: "group", xaxis: ax("number of hidden bits (n = 30)"), yaxis: ax("median steps to solve", { type: "log" }) }), cfg);
}
document.getElementById("leadRows").innerHTML = k3.map(r =>
  `<tr><td class="num">${r.n}</td><td class="num">${r.lead_detected} / ${r.solved}</td><td class="num">${r.lead_frac_median == null ? "—" : pct(r.lead_frac_median, 0)}</td></tr>`).join("");
function drawAll() { drawScaling(); drawSpread(); drawCurves(); drawK(); }
drawAll(); onTheme(drawAll);
"""


def main():
    data = json.load(open(os.path.join(HERE, "results", "summary.json")))
    html = render(
        n="05", title="Sparse Parity", description=writeup.DESCRIPTION, lede=writeup.LEDE,
        byline="Building on Barak et al. (2022), Hidden progress in deep learning, at laptop scale.",
        code_path="entries/05-sparse-parity", art_svg=art(), facts=writeup.FACTS, body=writeup.BODY,
        data=data, script=writeup.EXTRA_JS + SCRIPT, references=writeup.REFERENCES,
        css=".muted { color: var(--muted); font-size: 0.85em; }",
    )
    out = os.path.join(ROOT, "docs", "05-sparse-parity", "index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(html)
    print(out, len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
