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
  Plotly.react("diagPlot", alphas.map(a => ({
    x: byAlpha(a).map(r => r.grad_symmetry), y: byAlpha(a).map(r => r.distance_dependence),
    mode: "markers", name: `α = ${a}`, marker: { size: 12, color: aColor(a), line: { width: 1, color: css("--surface") } },
    text: byAlpha(a).map(r => `α = ${a}, seed ${r.seed}`), hovertemplate: "%{text}<br>gradient symmetry %{x:.3f}<br>distance dependence %{y:.3f}<extra></extra>",
  })), layout({ xaxis: ax("gradient symmetry (1 = inputs read only as a sum)"), yaxis: ax("distance dependence", { range: [-0.03, 1.03] }) }), cfg);
}
function drawDistance() {
  Plotly.react("distPlot", alphas.map(a => {
    const r = R.find(x => x.alpha === a && x.seed === 0) || byAlpha(a)[0];
    return { x: r.by_distance.map((_, d) => d), y: r.by_distance, name: `α = ${a}`, line: { color: aColor(a), width: a === 0 || a === 1 ? 2.5 : 1.3 } };
  }), layout({ xaxis: ax("(a − b) mod " + p), yaxis: ax("correct-answer logit ÷ its average") }), cfg);
}
function heat(id, grid) {
  Plotly.react(id, [{ type: "heatmap", z: grid, colorscale: [[0, css("--surface")], [1, css("--c1")]],
    hovertemplate: "a = %{y}, b = %{x}<br>%{z:.2f} × average<extra></extra>", colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: css("--muted") } } }],
    layout({ xaxis: ax("b", { constrain: "domain" }), yaxis: ax("a", { scaleanchor: "x" }), margin: { l: 44, r: 8, t: 10, b: 40 } }), cfg);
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
  if (clock) { heat("heatClock", clock.correct_logit_grid); circle("circClock", clock); }
  if (pizza) { heat("heatPizza", pizza.correct_logit_grid); circle("circPizza", pizza); }
  document.getElementById("freqClock").textContent = clock ? clock.circle.freq : "—";
  document.getElementById("freqPizza").textContent = pizza ? pizza.circle.freq : "—";
}
document.getElementById("alphaRows").innerHTML = alphas.map(a => {
  const rs = byAlpha(a);
  return `<tr><td class="num">${a}</td><td class="num">${rs.map(r => pct(r.test_acc, 1)).join(" · ")}</td>
    <td class="num">${rs.map(r => r.grad_symmetry.toFixed(3)).join(" · ")}</td>
    <td class="num">${rs.map(r => r.distance_dependence.toFixed(3)).join(" · ")}</td>
    <td class="num">${rs.map(r => r.top_freqs.slice(0, 4).join(", ")).join(" · ")}</td></tr>`;
}).join("");
function drawAll() { drawScatter(); drawDistance(); drawPair(); }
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
