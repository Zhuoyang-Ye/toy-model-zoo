"""Build the entry 03 page: results/summary.json + writeup.py prose -> docs/03-clock-or-pizza/index.html."""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from zoo.site import render  # noqa: E402
import writeup  # noqa: E402


def art():
    # A clock face whose dial is cut into pizza slices: one hand, eight slices.
    R, parts = 92, []
    for i in range(8):
        t0, t1 = 2 * math.pi * i / 8, 2 * math.pi * (i + 1) / 8
        x0, y0, x1, y1 = R * math.sin(t0), -R * math.cos(t0), R * math.sin(t1), -R * math.cos(t1)
        op = 0.16 if i % 2 else 0.06
        parts.append(f'<path d="M0 0 L{x0:.1f} {y0:.1f} A{R} {R} 0 0 1 {x1:.1f} {y1:.1f} Z" fill="var(--c2)" opacity="{op}" stroke="var(--c2)" stroke-opacity="0.5" stroke-width="0.8"/>')
    for i in range(59):
        t = 2 * math.pi * i / 59
        r1 = R - (8 if i % 10 == 0 else 4)
        parts.append(f'<line x1="{R * math.sin(t):.1f}" y1="{-R * math.cos(t):.1f}" x2="{r1 * math.sin(t):.1f}" y2="{-r1 * math.cos(t):.1f}" stroke="var(--muted)" stroke-width="{1.4 if i % 10 == 0 else 0.6}"/>')
    t = 2 * math.pi * 17 / 59
    parts.append(f'<line x1="0" y1="0" x2="{70 * math.sin(t):.1f}" y2="{-70 * math.cos(t):.1f}" stroke="var(--c1)" stroke-width="4" stroke-linecap="round"/>')
    parts.append('<circle r="4" fill="var(--ink)"/>')
    return f'<svg viewBox="-102 -102 204 204" role="img" aria-label="A clock dial cut into pizza slices">{"".join(parts)}</svg>'


SCRIPT = r"""
const R = D.runs, p = D.p;
const alphas = [...new Set(R.map(r => r.alpha))].sort((a, b) => a - b);
const mean = xs => xs.reduce((s, x) => s + x, 0) / xs.length;
const byAlpha = a => R.filter(r => r.alpha === a);
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const aColor = a => { const p0 = hex(css("--c2")), p1 = hex(css("--c1")); return "rgb(" + p0.map((v, i) => Math.round(v + (p1[i] - v) * a)).join(",") + ")"; };
fill(Object.assign({ n_runs: R.length, p, min_acc: pct(Math.min(...R.map(r => r.test_acc)), 1) }, window.EXTRA_K || {}));

function drawScatter() {
  const ref = [{ x: [0.9937], y: [0.17], name: "Zhong et al. pizza model" }, { x: [0.3336], y: [0.85], name: "Zhong et al. clock model" }];
  Plotly.react("diagPlot", alphas.map(a => ({
    x: byAlpha(a).map(r => r.grad_symmetry_random_c), y: byAlpha(a).map(r => r.distance_irrelevance),
    mode: "markers", name: `α = ${a}`, marker: { size: 12, color: aColor(a), line: { width: 1, color: css("--surface") } },
    text: byAlpha(a).map(r => `α = ${a}, seed ${r.seed}`), hovertemplate: "%{text}<br>gradient symmetry %{x:.3f}<br>distance irrelevance %{y:.3f}<extra></extra>",
  })).concat(ref.map((r, i) => ({ x: r.x, y: r.y, mode: "markers+text", name: r.name, text: [i ? "their clock" : "their pizza"], textposition: i ? "bottom center" : "top left",
    textfont: { size: 10, color: css("--muted") }, marker: { size: 11, symbol: "x-thin-open", color: css("--muted"), line: { width: 2 } }, hovertemplate: r.name + "<extra></extra>" }))),
  layout({ xaxis: ax("gradient symmetry", { range: [0.25, 1.03] }), yaxis: ax("distance irrelevance", { range: [0, 1] }),
    shapes: [{ type: "rect", x0: 0.98, x1: 1.03, y0: 0, y1: 0.6, fillcolor: css("--c2"), opacity: 0.12, line: { width: 0 } }],
    annotations: [{ x: 0.975, y: 0.04, xanchor: "right", showarrow: false, text: "pizza by the paper's rule →", font: { size: 10, color: css("--c2") } }] }), cfg);
}
function strip(id, r, color) {
  const g = r.correct_logit_grid, xs = [], ys = [], txt = [];
  const sums = new Array(p).fill(0), cnt = new Array(p).fill(0);
  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) {
    const d = ((a - b) % p + p) % p;
    xs.push(d + (((a * 7 + b * 13) % 11) - 5) * 0.035); ys.push(g[a][b]); txt.push(`a = ${a}, b = ${b}`);
    sums[d] += g[a][b]; cnt[d] += 1;
  }
  Plotly.react(id, [
    { x: xs, y: ys, mode: "markers", type: "scattergl", marker: { size: 3, color, opacity: 0.35 }, text: txt, name: "one input pair",
      hovertemplate: "%{text}<br>%{y:.2f} × average<extra></extra>" },
    { x: sums.map((_, d) => d), y: sums.map((s, d) => s / cnt[d]), mode: "lines", name: "mean at this a − b", line: { color: css("--ink"), width: 1.5 } },
  ], layout({ xaxis: ax("(a − b) mod " + p), yaxis: ax("correct logit ÷ average", { range: [0.75, 1.3] }), showlegend: false, margin: { l: 52, r: 10, t: 10, b: 40 } }), cfg);
}
function circle(id, r) {
  const c = r.circle;
  Plotly.react(id, [{ x: c.x, y: c.y, mode: "markers+text", text: c.x.map((_, i) => i % 5 === 0 ? String(i) : ""), textposition: "top center",
    textfont: { size: 9, color: css("--muted") }, marker: { size: 7, color: c.x.map((_, i) => i), colorscale: [[0, css("--c1")], [1, css("--c2")]] },
    hovertemplate: "token %{marker.color}<extra></extra>" }],
    layout({ xaxis: ax("", { showticklabels: false, zeroline: false }), yaxis: ax("", { showticklabels: false, zeroline: false, scaleanchor: "x" }),
             margin: { l: 10, r: 10, t: 10, b: 10 }, showlegend: false }), cfg);
}
function drawPair() {
  const clock = R.find(r => r.alpha === 1 && r.correct_logit_grid), pizza = R.find(r => r.alpha === 0 && r.correct_logit_grid);
  if (clock) { strip("stripClock", clock, css("--c1")); circle("circClock", clock); }
  if (pizza) { strip("stripPizza", pizza, css("--c2")); circle("circPizza", pizza); }
  const di = r => r ? r.distance_irrelevance.toFixed(2) : "—";
  document.getElementById("diClock").textContent = di(clock); document.getElementById("diPizza").textContent = di(pizza);
  document.getElementById("freqClock").textContent = clock ? clock.circle.freq : "—";
  document.getElementById("freqPizza").textContent = pizza ? pizza.circle.freq : "—";
}
document.getElementById("alphaRows").innerHTML = alphas.map(a => {
  const rs = byAlpha(a);
  return `<tr><td class="num">${a}</td><td class="num">${rs.map(r => pct(r.test_acc, 1)).join(" · ")}</td>
    <td class="num">${rs.map(r => r.grad_symmetry_random_c.toFixed(3)).join(" · ")}</td>
    <td class="num">${rs.map(r => r.distance_irrelevance.toFixed(2)).join(" · ")}</td>
    <td>${rs.map(r => r.algorithm).join(" · ")}</td>
    <td class="num">${rs.map(r => r.top_freqs.slice(0, 4).join(", ")).join(" · ")}</td></tr>`;
}).join("");
function drawAll() { drawScatter(); drawPair(); }
drawAll(); onTheme(drawAll);
"""


def main():
    data = json.load(open(os.path.join(HERE, "results", "summary.json")))
    html = render(
        n="03", title="Clock or Pizza", description=writeup.DESCRIPTION, lede=writeup.LEDE,
        byline="Building on Zhong et al. (2023), The clock and the pizza. Same architecture as entry 01, with one knob added to attention.",
        code_path="entries/03-clock-or-pizza", art_svg=art(), facts=writeup.FACTS, body=writeup.BODY,
        data=data, script=writeup.EXTRA_JS + SCRIPT, references=writeup.REFERENCES,
        css=".pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; } "
            "@media (max-width: 760px) { .pair { grid-template-columns: 1fr; } } .pair .plot { height: 300px; } .pair .small { height: 230px; }",
    )
    out = os.path.join(ROOT, "docs", "03-clock-or-pizza", "index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(html)
    print(out, len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
