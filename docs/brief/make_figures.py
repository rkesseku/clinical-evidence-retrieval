"""Build the brief's figures from docs/results/metrics.json (run from the repo root)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "results"
FIG = Path(__file__).resolve().parent / "figures"
BLUE, GREY, DARK = "#1f4e9e", "#eef3fb", "#2d2d2d"
STYLE = {"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
         "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
         "mathtext.fontset": "stix"}
plt.rcParams.update(STYLE)


def box(ax, x, y, w, h, text, fill=GREY, edge=BLUE, size=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=DARK,
            weight="bold" if bold else "normal", linespacing=1.1)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=DARK, lw=1.1))


def architecture() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text())
    cfg = m["config"]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    box(ax, 0.05, 1.7, 1.45, 0.9, "Query\n(plain\nEnglish)", bold=True)
    box(ax, 2.0, 2.65, 2.6, 1.05, f"BM25 (inverted index)\nk1={cfg['bm25']['k1']}, "
        f"b={cfg['bm25']['b']}\ntop {cfg['depth']}")
    box(ax, 2.0, 0.55, 2.6, 1.05, f"Dense bi-encoder\n{cfg['encoder'].split('/')[-1]}\n"
        f"exact cosine, top {cfg['depth']}")
    box(ax, 5.05, 1.6, 1.8, 1.05, f"Reciprocal rank\nfusion (k={cfg['rrf_k']})")
    box(ax, 7.25, 1.6, 2.7, 1.05, f"Cross-encoder re-rank\n{cfg['reranker'].split('/')[-1]}\n"
        f"top {cfg['rerank_depth']} candidates")
    arrow(ax, 1.55, 2.3, 2.0, 3.15)
    arrow(ax, 1.55, 2.0, 2.0, 1.1)
    arrow(ax, 4.65, 3.15, 5.05, 2.45)
    arrow(ax, 4.65, 1.1, 5.05, 1.85)
    arrow(ax, 6.9, 2.12, 7.25, 2.12)
    ax.text(3.3, 3.85, "bm25", ha="center", fontsize=10.5, color=DARK, style="italic")
    ax.text(3.3, 0.2, "dense", ha="center", fontsize=10.5, color=DARK, style="italic")
    ax.text(5.9, 1.3, "hybrid", ha="center", fontsize=10.5, color=DARK, style="italic")
    ax.text(8.6, 1.3, "hybrid+rerank", ha="center", fontsize=10.5, color=DARK, style="italic")
    ax.text(8.6, 3.35, "One scorer for every system:\nnDCG@10, Recall@100, MRR@10\n"
            "+ paired bootstrap over queries\nServing: FastAPI POST /search", ha="center",
            va="center", fontsize=10, color=DARK)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG / "architecture.png", dpi=300)
    plt.close(fig)


LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid (RRF)",
          "hybrid+rerank": "Hybrid + re-rank"}
ORDER = ["bm25", "dense", "hybrid", "hybrid+rerank"]
COLORS = {"bm25": "#9aa3ad", "dense": "#5b8def", "hybrid": BLUE, "hybrid+rerank": "#0b2a5b"}


def ndcg_by_system() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text())
    comp = {(c["baseline"], c["system"], c["metric"]): c for c in m["comparisons"]}
    plt.rcParams.update(STYLE)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    vals = [m["systems"][k]["ndcg@10"] for k in ORDER]
    xs = range(len(ORDER))
    a.bar(xs, vals, color=[COLORS[k] for k in ORDER], width=0.65)
    for x, v in zip(xs, vals, strict=True):
        a.text(x, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)
    ticks = [LABELS[k].replace(" + ", " +\n").replace(" (", "\n(") for k in ORDER]
    a.set_xticks(list(xs), ticks, fontsize=10)
    a.set_ylim(0, 0.42)
    a.set_ylabel("nDCG@10 (test)")
    a.set_title("Ranking quality by system", fontsize=11)
    rows = [("bm25", "dense"), ("bm25", "hybrid"), ("bm25", "hybrid+rerank"),
            ("dense", "hybrid"), ("hybrid", "hybrid+rerank")]
    names = ["Dense vs BM25", "Hybrid vs BM25", "Re-rank vs BM25", "Hybrid vs dense",
             "Re-rank vs hybrid"]
    for i, (base, sysn) in enumerate(rows):
        c = comp[(base, sysn, "ndcg@10")]
        col = BLUE if c["ci_low"] > 0 else ("#b91c1c" if c["diff"] < 0 else "#555")
        b.errorbar(c["diff"], i, xerr=[[c["diff"] - c["ci_low"]], [c["ci_high"] - c["diff"]]],
                   fmt="o", color=col, ecolor=col, capsize=4, ms=6, lw=1.6)
        b.text(c["ci_high"] + 0.003, i, f"{c['diff']:+.3f}", va="center", fontsize=9, color=col)
    b.axvline(0, color="#444", lw=0.9, ls="--")
    b.set_yticks(range(len(rows)), names, fontsize=10)
    b.invert_yaxis()
    b.set_xlim(-0.035, 0.075)
    b.set_xlabel("Paired difference in nDCG@10")
    b.set_title("Paired bootstrap, 95% CI", fontsize=11)
    b.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "ndcg_by_system.png", dpi=300)
    plt.close(fig)


def latency_by_system() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text())
    lat = m["latency"]["systems"]
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ys = range(len(ORDER))
    med = [lat[k]["median_ms"] for k in ORDER]
    p95 = [lat[k]["p95_ms"] for k in ORDER]
    ax.barh(list(ys), med, color=[COLORS[k] for k in ORDER], height=0.6, label="median")
    ax.scatter(p95, list(ys), marker="|", s=260, color="#b91c1c", lw=2, zorder=3, label="p95")
    for y, v, q in zip(ys, med, p95, strict=True):
        txt = f"{v:.1f} ms" if v < 10 else (f"{v:,.0f} ms" if v < 1000 else f"{v / 1000:.1f} s")
        ax.text(q * 1.4, y, txt, va="center", fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 3e5)
    ax.set_yticks(list(ys), [LABELS[k] for k in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Milliseconds per query on CPU (log scale)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "latency_by_system.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    ndcg_by_system()
    latency_by_system()


if __name__ == "__main__":
    main()
