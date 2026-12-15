"""Build the entry 02 write-up: page_template.html + results/summary.json + writeup/*
-> docs/02-phase-diagram/index.html (served by GitHub Pages).

writeup/lede.html, writeup/map.html, writeup/extra.html and writeup/extra.js hold the
prose and any extra figures, written after looking at the results.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def read(name, default=""):
    path = os.path.join(HERE, "writeup", name)
    return open(path).read().strip() if os.path.exists(path) else default


def main(summary_path=None, out_path=None):
    summary_path = summary_path or os.path.join(HERE, "results", "summary.json")
    out_path = out_path or os.path.join(ROOT, "docs", "02-phase-diagram", "index.html")
    data = json.load(open(summary_path))
    html = open(os.path.join(HERE, "page_template.html")).read()
    for marker, value in [("<!--LEDE-->", read("lede.html")), ("<!--MAP_TEXT-->", read("map.html")),
                          ("<!--EXTRA_SECTIONS-->", read("extra.html")), ("/*EXTRA_JS*/", read("extra.js")),
                          ("/*DATA*/null", json.dumps(data, separators=(",", ":")))]:
        assert html.count(marker) == 1, marker
        html = html.replace(marker, value)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write(html)
    print(out_path, len(html) // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
