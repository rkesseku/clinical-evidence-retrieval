"""Command line: ``evidence-ir run-all``, ``compare`` (models), ``tune`` (Optuna) and ``serve``."""

from __future__ import annotations

import argparse
import json
import sys

from .data import load_beir
from .pipeline import SearchPipeline

DEFAULT_ENCODER = "bge-small"
DEFAULT_RERANKER = "msmarco-minilm"


def _build(args: argparse.Namespace, corpus: dict[str, str], titles=None) -> SearchPipeline:
    encoder = scorer = None
    if not args.bm25_only:
        from .models import load_encoder

        if args.threads:
            import torch

            torch.set_num_threads(args.threads)
        encoder = load_encoder(args.encoder)
        if not args.no_rerank:
            from .models import load_reranker

            scorer = load_reranker(args.reranker)
    return SearchPipeline(
        corpus,
        encoder=encoder,
        scorer=scorer,
        depth=args.depth,
        rerank_depth=args.rerank_depth,
        titles=titles,
        doc_cache=args.doc_cache,
    )


def _compare(args: argparse.Namespace) -> int:
    import torch

    from .compare import run_comparison
    from .models import ENCODERS, RERANKERS, load_encoder, load_reranker

    torch.set_num_threads(args.threads)
    test = load_beir(args.data, args.split)
    dev = load_beir(args.data, args.dev_split) if args.dev_split else None
    enc_names = [e for e in args.encoders.split(",") if e]
    rr_names = [r for r in args.rerankers.split(",") if r]
    fusions = [(n,) for n in enc_names] + [tuple(f.split("+")) for f in args.fuse if f]
    models = {f"dense:{n}": ENCODERS.get(n, n) for n in enc_names}
    models.update({f"rerank:{n}": RERANKERS.get(n, n) for n in rr_names})
    r = run_comparison(
        test,
        {n: load_encoder(n) for n in enc_names},
        {n: load_reranker(n) for n in rr_names},
        args.out,
        dev=dev,
        first_stage=args.first_stage,
        fusions=fusions,
        dataset=args.dataset,
        cache_dir=args.cache_dir,
        depth=args.depth,
        rerank_depth=args.rerank_depth,
        n_boot=args.n_boot,
        model_names=models,
        rerank_dev=args.rerank_dev,
    )
    for name, v in r["systems"].items():
        lat = r["latency"]["systems"][name]["median_ms"]
        print(f"{name:45s} nDCG@10 {v['ndcg@10']:.4f}  R@100 {v['recall@100']:.4f}  "
              f"MRR@10 {v['mrr@10']:.4f}  {lat:9.1f} ms")
    print("first stage:", r["selection"]["chosen_first_stage"],
          "| dev-chosen system:", r["selection"].get("chosen_system"))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evidence-ir")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run-all", "serve"):
        s = sub.add_parser(name)
        s.add_argument("--data", default="data/raw/nfcorpus", help="BEIR dataset directory")
        s.add_argument("--encoder", default=DEFAULT_ENCODER)
        s.add_argument("--reranker", default=DEFAULT_RERANKER)
        s.add_argument("--depth", type=int, default=100)
        s.add_argument("--rerank-depth", type=int, default=100)
        s.add_argument("--bm25-only", action="store_true", help="skip neural models")
        s.add_argument("--no-rerank", action="store_true")
        s.add_argument("--doc-cache", default=None, help="npz of document vectors to reuse")
        s.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    sub.choices["run-all"].add_argument("--split", default="test")
    sub.choices["run-all"].add_argument("--out", default="docs/results")
    sub.choices["run-all"].add_argument("--n-boot", type=int, default=2000)
    sub.choices["serve"].add_argument("--host", default="127.0.0.1")
    sub.choices["serve"].add_argument("--port", type=int, default=8000)
    c = sub.add_parser("compare", help="first stages and re-rankers, first stage chosen on dev")
    c.add_argument("--data", default="data/raw/nfcorpus")
    c.add_argument("--dataset", default="nfcorpus", help="label used in outputs and cache names")
    c.add_argument("--split", default="test")
    c.add_argument("--dev-split", default="dev", help="empty string: no dev split")
    c.add_argument("--first-stage", default=None, help="fixed first stage when there is no dev")
    c.add_argument("--encoders", default="bge-small,bge-base,medcpt")
    c.add_argument("--rerankers", default="msmarco-minilm,medcpt")
    c.add_argument("--fuse", action="append", default=[], help="extra fusion, e.g. medcpt+bge-base")
    c.add_argument("--depth", type=int, default=100)
    c.add_argument("--rerank-depth", type=int, default=100)
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--rerank-dev", action="store_true", help="also re-rank dev, to pick a default")
    c.add_argument("--cache-dir", default="data/cache")
    c.add_argument("--out", default="docs/results/compare/nfcorpus")
    lat = sub.add_parser("latency", help="per-stage CPU latency on a sample of test queries")
    lat.add_argument("--data", default="data/raw/nfcorpus")
    lat.add_argument("--dataset", default="nfcorpus")
    lat.add_argument("--first-stage", required=True, help="e.g. hybrid:medcpt")
    lat.add_argument("--encoders", default="medcpt")
    lat.add_argument("--rerankers", default="msmarco-minilm,medcpt")
    lat.add_argument("--n-queries", type=int, default=20)
    lat.add_argument("--rerank-depth", type=int, default=100)
    lat.add_argument("--threads", type=int, default=4)
    lat.add_argument("--cache-dir", default="data/cache")
    lat.add_argument("--out", default="docs/results/compare/nfcorpus/cpu_latency.json")
    t = sub.add_parser("tune", help="Optuna search for BM25 / fusion settings on the dev split")
    t.add_argument("--data", default="data/raw/nfcorpus")
    t.add_argument("--encoder", default=DEFAULT_ENCODER)
    t.add_argument("--trials", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--threads", type=int, default=None, help="torch threads for encoding")
    t.add_argument("--cache", default="data/cache/nfcorpus_bge-small_docs.npz")
    t.add_argument("--out", default="docs/results/tuning")
    args = p.parse_args(argv)

    if args.cmd == "compare":
        return _compare(args)

    if args.cmd == "latency":
        import torch

        from .compare import latency_sample
        from .models import load_encoder, load_reranker

        torch.set_num_threads(args.threads)
        r = latency_sample(
            load_beir(args.data, "test"),
            {n: load_encoder(n) for n in args.encoders.split(",") if n},
            {n: load_reranker(n) for n in args.rerankers.split(",") if n},
            args.first_stage,
            args.out,
            dataset=args.dataset,
            cache_dir=args.cache_dir,
            n_queries=args.n_queries,
            rerank_depth=args.rerank_depth,
        )
        json.dump(r["latency"], sys.stdout, indent=2)
        print()
        return 0

    if args.cmd == "tune":
        from .models import load_encoder
        from .tuning import run_tuning

        if args.threads:
            import torch

            torch.set_num_threads(args.threads)
        dev, test = load_beir(args.data, "dev"), load_beir(args.data, "test")
        r = run_tuning(
            dev,
            test,
            load_encoder(args.encoder),
            args.out,
            n_trials=args.trials,
            seed=args.seed,
            n_boot=args.n_boot,
            cache=args.cache,
        )
        for name, s in r["systems"].items():
            d = s["test_tuned_minus_default"]["ndcg@10"]
            ndcg = s["test_tuned"]["ndcg@10"]
            print(f"{name}: tuned {s['params_tuned']} test nDCG@10 {ndcg:.4f} "
                  f"({d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}])")
        return 0

    if args.cmd == "run-all":
        from .evaluate import evaluate, write_outputs

        ds = load_beir(args.data, args.split)
        pipe = _build(args, ds.corpus, ds.titles)
        metrics, scores = evaluate(ds, pipe, n_boot=args.n_boot)
        write_outputs(metrics, scores, sorted(ds.qrels), args.out)
        json.dump(metrics["systems"], sys.stdout, indent=2)
        print()
        return 0

    import uvicorn

    from .data import load_corpus, load_titles
    from .serve import create_app

    corpus = load_corpus(f"{args.data}/corpus.jsonl")
    titles = load_titles(f"{args.data}/corpus.jsonl")
    uvicorn.run(create_app(_build(args, corpus, titles)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
