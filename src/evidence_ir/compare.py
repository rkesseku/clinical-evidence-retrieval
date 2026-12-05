"""Compare first-stage retrievers and cross-encoder re-rankers on one BEIR dataset.

Protocol:

1. Every first stage is run on every query: BM25, each dense encoder alone, and reciprocal rank
   fusion of BM25 with each encoder (plus any extra fusions requested).
2. The best first stage is chosen by mean nDCG@10 on the **dev** split. With no dev split (for
   a robustness set such as SciFact), the caller names the first stage chosen elsewhere.
3. Each re-ranker re-scores the top ``rerank_depth`` candidates of that chosen first stage.
4. Every system is scored once on **test** with the same metric code, and every pair of systems
   is compared with a paired bootstrap over queries.

Queries run one at a time so the per-stage latencies are what a single request would see.
Document vectors and re-ranked lists are cached on disk, so an interrupted run resumes.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np

from .bm25 import BM25Retriever
from .data import BeirDataset
from .dense import DenseRetriever, Encoder, dense_index
from .fusion import reciprocal_rank_fusion
from .metrics import METRICS, paired_bootstrap, per_query, summarize
from .rerank import PairScorer, Reranker

Ranked = list[tuple[str, float]]


def _timed(fn: Callable[[str], Ranked], queries: dict[str, str]) -> tuple[dict, np.ndarray]:
    """Run ``fn`` on each query (sorted ids), one at a time; ranked lists and ms per query."""
    run, ms = {}, []
    for q in sorted(queries):
        t0 = time.perf_counter()
        run[q] = fn(queries[q])
        ms.append((time.perf_counter() - t0) * 1000.0)
    return run, np.asarray(ms)


def _rerank_cached(
    reranker: Reranker, queries: dict[str, str], first: dict[str, Ranked], cache: Path | None
) -> tuple[dict, np.ndarray]:
    """Re-rank each query's candidates, appending to a jsonl cache so a long run can resume."""
    done: dict[str, tuple[Ranked, float]] = {}
    if cache is not None and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["q"]] = ([(d, s) for d, s in rec["ranked"]], rec["ms"])
    fh = None
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        fh = open(cache, "a", encoding="utf-8")  # closed in the finally block
    try:
        for q in sorted(queries):
            if q in done:
                continue
            t0 = time.perf_counter()
            ranked = reranker.rerank(queries[q], first[q])
            ms = (time.perf_counter() - t0) * 1000.0
            done[q] = (ranked, ms)
            if fh is not None:
                fh.write(json.dumps({"q": q, "ranked": ranked, "ms": ms}) + "\n")
                fh.flush()
    finally:
        if fh is not None:
            fh.close()
    qids = sorted(queries)
    return {q: done[q][0] for q in qids}, np.asarray([done[q][1] for q in qids])


def _hardware() -> dict:
    hw = {"platform": platform.platform(), "processor": platform.processor(), "gpu": None}
    try:
        import torch

        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
        hw["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return hw


def _lat(ms: np.ndarray) -> dict[str, float]:
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}


def first_stage_runs(
    ds: BeirDataset,
    bm25: BM25Retriever,
    dense: dict[str, DenseRetriever],
    fusions: list[tuple[str, ...]],
    depth: int,
    rrf_k: float,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Ranked lists and per-query latency (ms) of every first stage on ``ds.queries``."""
    runs: dict[str, dict] = {}
    lat: dict[str, np.ndarray] = {}
    runs["bm25"], lat["bm25"] = _timed(lambda q: bm25.search(q, depth), ds.queries)
    for name, retr in dense.items():
        key = f"dense:{name}"
        runs[key], lat[key] = _timed(lambda q, r=retr: r.search(q, depth), ds.queries)
    for combo in fusions:
        lists = [runs["bm25"]] + [runs[f"dense:{n}"] for n in combo]
        fused, fuse_ms = {}, []
        for q in sorted(ds.queries):
            t0 = time.perf_counter()
            fused[q] = reciprocal_rank_fusion([r[q] for r in lists], k=rrf_k, top_n=depth)
            fuse_ms.append((time.perf_counter() - t0) * 1000.0)
        key = "hybrid:" + "+".join(combo)
        runs[key] = fused
        lat[key] = lat["bm25"] + sum(lat[f"dense:{n}"] for n in combo) + np.asarray(fuse_ms)
    return runs, lat


def run_comparison(
    test: BeirDataset,
    encoders: dict[str, Encoder],
    scorers: dict[str, PairScorer],
    out_dir: str | Path,
    *,
    dev: BeirDataset | None = None,
    first_stage: str | None = None,
    fusions: list[tuple[str, ...]] | None = None,
    dataset: str = "dataset",
    cache_dir: str | Path | None = None,
    depth: int = 100,
    rrf_k: float = 60,
    rerank_depth: int = 100,
    n_boot: int = 2000,
    seed: int = 0,
    model_names: dict[str, str] | None = None,
    rerank_dev: bool = False,
) -> dict:
    """Run the protocol in the module docstring and write metrics.json, per_query.csv, report.md."""
    if dev is None and first_stage is None:
        raise ValueError("need a dev split to choose the first stage, or an explicit first_stage")
    if dev is not None and set(dev.queries) & set(test.queries):
        raise ValueError("dev and test queries overlap")
    fusions = fusions if fusions is not None else [(n,) for n in encoders]
    cache = Path(cache_dir) if cache_dir is not None else None
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    bm25 = BM25Retriever().index(test.corpus)
    index_seconds: dict[str, float | None] = {"bm25": time.perf_counter() - t0}
    dense: dict[str, DenseRetriever] = {}
    for name, enc in encoders.items():
        path = cache / f"{dataset}_{name}_docs.npz" if cache is not None else None
        dense[name], index_seconds[f"dense:{name}"] = dense_index(
            name, enc, test.corpus, test.titles, path
        )

    test_runs, test_lat = first_stage_runs(test, bm25, dense, fusions, depth, rrf_k)
    selection: dict = {"metric": "ndcg@10"}
    if dev is not None:
        dev_runs, _ = first_stage_runs(dev, bm25, dense, fusions, depth, rrf_k)
        dev_scores = {s: summarize(r, dev.qrels)["ndcg@10"] for s, r in dev_runs.items()}
        chosen = max(dev_scores, key=lambda s: (dev_scores[s], -list(dev_scores).index(s)))
        selection.update(split="dev", n_queries=len(dev.queries), dev_ndcg10=dev_scores)
    else:
        chosen = first_stage
        selection.update(split=None, note="first stage fixed by the caller (chosen elsewhere)")
    if chosen not in test_runs:
        raise ValueError(f"first stage {chosen!r} not among {list(test_runs)}")
    selection["chosen_first_stage"] = chosen

    def rerank_path(split: str, key: str) -> Path | None:
        if cache is None:
            return None
        return cache / f"{dataset}_{split}_{key.replace(':', '-').replace('>>', '__')}.jsonl"

    if dev is not None and rerank_dev and scorers:
        # re-rank dev too, so the overall best system (with or without a re-ranker) is a dev choice
        overall = {chosen: dev_scores[chosen]}
        for name, scorer in scorers.items():
            key = f"{chosen}>>rerank:{name}"
            rr = Reranker(scorer, dev.corpus, rerank_depth)
            dev_rr, _ = _rerank_cached(rr, dev.queries, dev_runs[chosen], rerank_path("dev", key))
            overall[key] = summarize(dev_rr, dev.qrels)["ndcg@10"]
        selection["dev_ndcg10"].update(overall)
        selection["chosen_system"] = max(overall, key=lambda s: (overall[s], -len(s)))

    runs, lat = dict(test_runs), dict(test_lat)
    rerank_ms: dict[str, np.ndarray] = {}
    for name, scorer in scorers.items():
        key = f"{chosen}>>rerank:{name}"
        rr = Reranker(scorer, test.corpus, rerank_depth)
        runs[key], rerank_ms[name] = _rerank_cached(
            rr, test.queries, test_runs[chosen], rerank_path("test", key)
        )
        lat[key] = test_lat[chosen] + rerank_ms[name]

    systems = list(runs)
    scores = {s: per_query(runs[s], test.qrels) for s in systems}
    comparisons = [
        {"baseline": a, "system": b, "metric": m,
         **paired_bootstrap(scores[a][m], scores[b][m], n_boot, seed)}
        for a, b in combinations(systems, 2)
        for m in METRICS
    ]
    result = {
        "dataset": dataset,
        "split": "test",
        "n_queries": len(test.queries),
        "n_docs": len(test.corpus),
        "selection": selection,
        "systems": {s: {m: float(v.mean()) for m, v in scores[s].items()} for s in systems},
        "comparisons": comparisons,
        "latency": {
            "systems": {s: _lat(lat[s]) for s in systems},
            "rerank_stage": {n: _lat(v) for n, v in rerank_ms.items()},
        },
        "index_seconds": {k: (round(v, 2) if v is not None else None)
                          for k, v in index_seconds.items()},
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "config": {
            "bm25": {"k1": bm25.k1, "b": bm25.b},
            "depth": depth,
            "rrf_k": rrf_k,
            "rerank_depth": rerank_depth,
            "fusions": ["+".join(c) for c in fusions],
            "models": model_names or {},
            "bootstrap": {"n_boot": n_boot, "seed": seed},
        },
        "hardware": _hardware(),
    }
    write_comparison(result, scores, sorted(test.qrels), out_dir)
    return result


def latency_sample(
    test: BeirDataset,
    encoders: dict[str, Encoder],
    scorers: dict[str, PairScorer],
    first_stage: str,
    out_path: str | Path,
    *,
    dataset: str = "dataset",
    cache_dir: str | Path | None = None,
    n_queries: int = 20,
    depth: int = 100,
    rrf_k: float = 60,
    rerank_depth: int = 100,
    seed: int = 0,
) -> dict:
    """Per-stage latency on a random sample of test queries, one query at a time.

    Meant for measuring CPU cost when the full comparison ran elsewhere (e.g. on a GPU):
    document vectors come from the comparison's cache, so only query-time work is timed.
    """
    rng = np.random.default_rng(seed)
    qids = sorted(rng.choice(sorted(test.queries), size=min(n_queries, len(test.queries)),
                             replace=False).tolist())
    sample = BeirDataset(test.corpus, {q: test.queries[q] for q in qids},
                         {q: test.qrels[q] for q in qids}, test.titles)
    cache = Path(cache_dir) if cache_dir is not None else None
    bm25 = BM25Retriever().index(test.corpus)
    dense = {
        n: dense_index(n, e, test.corpus, test.titles,
                       cache / f"{dataset}_{n}_docs.npz" if cache is not None else None)[0]
        for n, e in encoders.items()
    }
    combo = tuple(first_stage.split(":", 1)[1].split("+")) if first_stage.startswith("hybrid:") \
        else ()
    runs, lat = first_stage_runs(sample, bm25, dense, [combo] if combo else [], depth, rrf_k)
    stages = {s: _lat(v) for s, v in lat.items()}
    for name, scorer in scorers.items():
        rr = Reranker(scorer, test.corpus, rerank_depth)
        _, ms = _rerank_cached(rr, sample.queries, runs[first_stage], None)
        stages[f"rerank:{name}"] = _lat(ms)
        stages[f"{first_stage}>>rerank:{name}"] = _lat(lat[first_stage] + ms)
    out = {"dataset": dataset, "n_queries": len(qids), "query_ids": qids, "seed": seed,
           "first_stage": first_stage, "rerank_depth": rerank_depth, "latency": stages,
           "hardware": _hardware()}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def comparison(result: dict, baseline: str, system: str, metric: str = "ndcg@10") -> dict:
    """Look up one paired comparison, flipping the sign if it was stored the other way round."""
    for c in result["comparisons"]:
        if c["metric"] != metric:
            continue
        if (c["baseline"], c["system"]) == (baseline, system):
            return c
        if (c["baseline"], c["system"]) == (system, baseline):
            return {**c, "baseline": baseline, "system": system, "diff": -c["diff"],
                    "ci_low": -c["ci_high"], "ci_high": -c["ci_low"],
                    "p_one_sided": float("nan")}
    raise KeyError((baseline, system, metric))


def render_comparison(r: dict) -> str:
    sel = r["selection"]
    lines = [
        f"# {r['dataset']}: first stages and re-rankers",
        "",
        f"Test split: {r['n_queries']} queries, {r['n_docs']} documents. "
        f"First stage for re-ranking: `{sel['chosen_first_stage']}`"
        + (f" (best dev nDCG@10 over {sel['n_queries']} dev queries)." if sel.get("split")
           else " (fixed in advance, no dev split used)."),
        "",
        "| System | nDCG@10 | Recall@100 | MRR@10 | Median ms | p95 ms |"
        + (" Dev nDCG@10 |" if sel.get("split") else ""),
        "|---|---|---|---|---|---|" + ("---|" if sel.get("split") else ""),
    ]
    for s, v in r["systems"].items():
        lat = r["latency"]["systems"][s]
        row = (f"| {s} | {v['ndcg@10']:.4f} | {v['recall@100']:.4f} | {v['mrr@10']:.4f} | "
               f"{lat['median_ms']:.1f} | {lat['p95_ms']:.1f} |")
        if sel.get("split"):
            d = sel["dev_ndcg10"].get(s)
            row += f" {d:.4f} |" if d is not None else " |"
        lines.append(row)
    lines += [
        "",
        "Paired bootstrap over test queries, nDCG@10 (difference = system minus baseline):",
        "",
        "| Baseline | System | Difference | 95% CI | one-sided p |",
        "|---|---|---|---|---|",
    ]
    for c in r["comparisons"]:
        if c["metric"] == "ndcg@10":
            lines.append(
                f"| {c['baseline']} | {c['system']} | {c['diff']:+.4f} | "
                f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['p_one_sided']:.4f} |"
            )
    lines += ["", "All metrics and pairs are in `metrics.json`.", "",
              f"Config: `{json.dumps(r['config'])}`", ""]
    return "\n".join(lines)


def write_comparison(result: dict, scores: dict, qids: list[str], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "per_query.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = [(s, m) for s in scores for m in METRICS]
        w.writerow(["query_id", *[f"{s}|{m}" for s, m in cols]])
        for i, q in enumerate(qids):
            w.writerow([q, *[f"{scores[s][m][i]:.4f}" for s, m in cols]])
    (out / "report.md").write_text(render_comparison(result), encoding="utf-8")
