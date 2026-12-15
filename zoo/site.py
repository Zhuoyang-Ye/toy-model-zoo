"""Shared page shell for Toy Model Zoo entry pages (entries 03 on).

render() wraps an entry's own HTML in the common head, styles, header and footer,
and inlines its data as `const D = ...` for the page script. Pages load Plotly
from cdnjs and the fonts from Google Fonts; everything else is inline.
"""
import json

BASE = "https://zhuoyang-ye.github.io"
HUB = f"{BASE}/toy-model-zoo/"

CSS = """
:root {
  --paper: #f3f5f7; --surface: #ffffff; --ink: #17202b; --muted: #5a6675; --rule: #d6dce3;
  --c1: #2f5d8a; --c2: #c2571f; --c3: #6b7a3a; --c4: #7a4f8c; --c5: #74808c; --code-bg: #e8ecf0; --on-c: #ffffff;
  --display: "Schibsted Grotesk", "Helvetica Neue", Arial, sans-serif;
  --body: "Source Serif 4", Georgia, "Times New Roman", serif;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --paper: #12171d; --surface: #1a2129; --ink: #e4e9ee; --muted: #98a4b2; --rule: #2c3540;
    --c1: #7fb0de; --c2: #f0905a; --c3: #b3c46e; --c4: #c49ad6; --c5: #8a96a3; --code-bg: #222a33; --on-c: #12171d;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --paper: #12171d; --surface: #1a2129; --ink: #e4e9ee; --muted: #98a4b2; --rule: #2c3540;
  --c1: #7fb0de; --c2: #f0905a; --c3: #b3c46e; --c4: #c49ad6; --c5: #8a96a3; --code-bg: #222a33; --on-c: #12171d;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--body); font-size: 1.07rem; line-height: 1.62;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 0 4rem; }
.wrap { max-width: 980px; margin: 0 auto; }
.col { max-width: 68ch; }
.col p + p { margin-top: 0.9rem; }
h1, h2, h3 { font-family: var(--display); text-wrap: balance; line-height: 1.15; margin: 0; }
h1 { font-size: clamp(2.2rem, 6vw, 3.6rem); font-weight: 800; letter-spacing: -0.02em; }
h2 { font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em; }
h3 { font-size: 1.05rem; font-weight: 700; }
p { margin: 0; }
a { color: var(--c1); text-underline-offset: 3px; }
a:focus-visible, button:focus-visible, input:focus-visible { outline: 2px solid var(--c2); outline-offset: 2px; }
.eyebrow { font-family: var(--mono); font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.eyebrow a { color: inherit; }
.mono, code { font-family: var(--mono); font-size: 0.86em; }
code { background: var(--code-bg); padding: 0.1em 0.35em; border-radius: 3px; }
header.hero { display: grid; grid-template-columns: minmax(0, 1fr) 210px; gap: 2rem; align-items: center; padding-block: 3.5rem 2rem; border-bottom: 1px solid var(--rule); }
.hero .lede { font-size: 1.2rem; margin-top: 1rem; max-width: 60ch; }
.hero .byline { margin-top: 1rem; color: var(--muted); font-size: 0.95rem; }
.hero .links { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.5rem; font-family: var(--mono); font-size: 0.85rem; color: var(--muted); }
.hero .art { width: 210px; max-width: 100%; aspect-ratio: 1; }
@media (max-width: 640px) { header.hero { grid-template-columns: 1fr; } .hero .art { width: 160px; } }
.facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-bottom: 1px solid var(--rule); padding-block: 1.25rem; }
.facts div { padding-inline: 0 1rem; display: flex; flex-direction: column; gap: 0.2rem; }
.facts .v { font-family: var(--display); font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.facts .k { font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
@media (max-width: 640px) { .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 1rem; } }
section { padding-block: 2.75rem 0; display: flex; flex-direction: column; gap: 1rem; }
.fig { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 1rem; min-width: 0; }
.plot { width: 100%; height: 320px; }
.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
@media (max-width: 760px) { .two { grid-template-columns: 1fr; } }
.cap { font-size: 0.9rem; color: var(--muted); max-width: 72ch; }
.controls { display: flex; flex-wrap: wrap; gap: 0.5rem 1rem; align-items: center; font-family: var(--mono); font-size: 0.85rem; margin-bottom: 0.6rem; }
.controls label { color: var(--muted); }
.chips { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.chip { font-family: var(--mono); font-size: 0.8rem; border: 1px solid var(--rule); background: var(--paper); color: var(--ink); border-radius: 999px; padding: 0.25rem 0.7rem; cursor: pointer; }
.chip[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--paper); }
.badge { font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.05em; text-transform: uppercase; padding: 0.15rem 0.5rem; border-radius: 999px; color: var(--on-c); }
table { border-collapse: collapse; font-size: 0.95rem; width: 100%; }
.tbl { overflow-x: auto; }
th, td { text-align: left; padding: 0.45rem 0.9rem 0.45rem 0; border-bottom: 1px solid var(--rule); font-variant-numeric: tabular-nums; vertical-align: top; }
th { font-family: var(--mono); font-size: 0.75rem; letter-spacing: 0.05em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
td.num { font-family: var(--mono); }
.eq { font-family: var(--mono); font-size: 0.95rem; background: var(--surface); border-left: 3px solid var(--c1); padding: 0.6rem 0.9rem; overflow-x: auto; }
pre.code { background: var(--code-bg); padding: 0.9rem 1rem; border-radius: 6px; overflow-x: auto; font-family: var(--mono); font-size: 0.82rem; line-height: 1.5; margin: 0; }
footer { margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.9rem; }
"""

PLOT_JS = """
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = n => n == null ? "—" : Number(n).toLocaleString("en-US");
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
function layout(extra = {}) {
  const ink = css("--ink"), muted = css("--muted"), rule = css("--rule");
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: css("--mono") || "monospace", size: 11, color: muted },
    margin: { l: 56, r: 20, t: 30, b: 44 }, legend: { orientation: "h", y: 1.14, x: 0, font: { color: ink } },
    xaxis: { gridcolor: rule, zerolinecolor: rule, linecolor: rule }, yaxis: { gridcolor: rule, zerolinecolor: rule, linecolor: rule },
  }, extra);
}
const cfg = { displayModeBar: false, responsive: true };
const ax = (t, e = {}) => Object.assign({ title: { text: t, font: { size: 11 } }, gridcolor: css("--rule"), zerolinecolor: css("--rule"), linecolor: css("--rule") }, e);
function fill(K) { document.querySelectorAll("[data-k]").forEach(el => { if (K[el.dataset.k] !== undefined) el.textContent = K[el.dataset.k]; }); }
function onTheme(fn) {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener && mq.addEventListener("change", fn);
  new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}
"""


def render(*, n, title, description, lede, byline, code_path, art_svg, facts, body, data, script, css="", references=""):
    """facts: list of (data-k key, label). body/script: the entry's own HTML and JS."""
    facts_html = "".join(f'<div><span class="v" data-k="{k}"></span><span class="k">{label}</span></div>' for k, label in facts)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{title}</title>
<meta name="description" content="{description}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:type" content="article">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='-10 -10 20 20'%3E%3Crect x='-8' y='-8' width='16' height='16' fill='none' stroke='%232f5d8a' stroke-width='2'/%3E%3Ccircle r='3' fill='%23c2571f'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@500;700;800&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&family=JetBrains+Mono:wght@400;600&display=swap">
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>
<style>{CSS}{css}</style>
</head>
<body>
<div class="wrap">
<header class="hero">
  <div>
    <p class="eyebrow"><a href="../">Toy Model Zoo</a> · Entry {n}</p>
    <h1>{title}</h1>
    <p class="lede">{lede}</p>
    <p class="byline">{byline}</p>
    <p class="links"><a href="https://github.com/Zhuoyang-Ye/toy-model-zoo/tree/main/{code_path}">Code and data</a><span aria-hidden="true">·</span><a href="../">All entries</a><span aria-hidden="true">·</span><a href="{BASE}/">Zhuoyang Ye</a></p>
  </div>
  <div class="art">{art_svg}</div>
</header>
<div class="facts">{facts_html}</div>
{body}
<footer>Part of <a href="../">Toy Model Zoo</a> by <a href="{BASE}/">Zhuoyang Ye</a>.{(" " + references) if references else ""}</footer>
</div>
<script>
const D = {json.dumps(data, separators=(",", ":"))};
{PLOT_JS}
{script}
</script>
</body>
</html>
"""
