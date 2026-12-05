import json

import numpy as np
import pytest

from evidence_ir.compare import comparison, latency_sample, run_comparison
from evidence_ir.data import BeirDataset, load_beir, split_title
from evidence_ir.dense import DenseRetriever, dense_index, encode_corpus
from evidence_ir.models import ENCODERS, RERANKERS, short_name
from evidence_ir.pipeline import SearchPipeline
from evidence_ir.testing import TOY_CORPUS, TOY_QRELS, TOY_QUERIES, HashingEncoder, OverlapScorer

DEV_QUERIES = {"q3": "green tea heart", "q4": "fibre colorectal cancer"}
DEV_QRELS = {"q3": {"d5": 2}, "q4": {"d2": 2}}
TITLES = {d: t.split(". ")[0] for d, t in TOY_CORPUS.items()}


class PairEncoder(HashingEncoder):
    """Records that documents arrived as (title, body) pairs, as MedCPT's article encoder wants."""

    model_name = "pair-encoder"

    def __init__(self) -> None:
        super().__init__()
        self.pairs: list[tuple[str, str]] = []

    def encode_doc_pairs(self, pairs):
        self.pairs = list(pairs)
        return self.encode_docs([f"{t} {b}" for t, b in pairs])


def _datasets():
    test = BeirDataset(TOY_CORPUS, TOY_QUERIES, TOY_QRELS, TITLES)
    dev = BeirDataset(TOY_CORPUS, DEV_QUERIES, DEV_QRELS, TITLES)
    return dev, test


def test_split_title_round_trips_doc_text():
    s = split_title("Statins. Lower cholesterol.", "Statins")
    assert s == ("Statins", "Lower cholesterol.")
    assert split_title("No title here.", "") == ("", "No title here.")
    assert split_title("Other text", "Statins") == ("Statins", "Other text")


def test_load_beir_keeps_titles(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        json.dumps({"_id": "a", "title": "T", "text": "body"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "x"}) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n")
    ds = load_beir(tmp_path, "test")
    assert ds.corpus["a"] == "T. body" and ds.titles == {"a": "T"}


def test_pair_encoders_get_title_body_pairs():
    enc = PairEncoder()
    ids, vecs = encode_corpus(enc, TOY_CORPUS, TITLES)
    assert ids == list(TOY_CORPUS) and vecs.shape == (6, 256)
    assert enc.pairs[0] == ("Statin use and breast cancer survival", "Statins lower cholesterol.")
    # without titles the plain text path is used
    enc2 = PairEncoder()
    encode_corpus(enc2, TOY_CORPUS, None)
    assert enc2.pairs == []


def test_dense_index_cache_round_trip(tmp_path):
    path = tmp_path / "vecs.npz"
    r1, secs = dense_index("h", HashingEncoder(), TOY_CORPUS, None, path)
    assert secs is not None and path.exists()
    r2, secs2 = dense_index("h", HashingEncoder(), TOY_CORPUS, None, path)
    assert secs2 is None
    np.testing.assert_allclose(r1.doc_matrix, r2.doc_matrix)
    assert r2.search("asthma eczema", 2)[0][0] == "d6"
    with pytest.raises(ValueError):
        dense_index("h", HashingEncoder(), {"x": "other"}, None, path)
    assert isinstance(r2, DenseRetriever)


def test_pipeline_uses_doc_cache(tmp_path):
    path = tmp_path / "v.npz"
    SearchPipeline(TOY_CORPUS, encoder=HashingEncoder(), doc_cache=path)
    assert path.exists()
    p = SearchPipeline(TOY_CORPUS, encoder=HashingEncoder(), doc_cache=path)
    assert p.search("asthma eczema diet", "dense", k=1)["hits"][0][0] == "d6"


def test_run_comparison_selects_on_dev_and_resumes(tmp_path):
    dev, test = _datasets()
    encoders = {"hash": HashingEncoder(), "pair": PairEncoder()}
    out = tmp_path / "out"
    r = run_comparison(
        test, encoders, {"overlap": OverlapScorer()}, out, dev=dev, dataset="toy",
        fusions=[("hash",), ("pair",), ("hash", "pair")], cache_dir=tmp_path / "cache",
        depth=5, rerank_depth=5, n_boot=100,
    )
    chosen = r["selection"]["chosen_first_stage"]
    dev_scores = r["selection"]["dev_ndcg10"]
    assert dev_scores[chosen] == max(dev_scores.values())
    expected = {"bm25", "dense:hash", "dense:pair", "hybrid:hash", "hybrid:pair",
                "hybrid:hash+pair", f"{chosen}>>rerank:overlap"}
    assert set(r["systems"]) == expected
    n = len(expected)
    assert len(r["comparisons"]) == n * (n - 1) // 2 * 3
    lat = r["latency"]["systems"]
    assert lat["hybrid:hash+pair"]["median_ms"] >= lat["bm25"]["median_ms"]
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["selection"]["chosen_first_stage"] == chosen
    assert (out / "per_query.csv").read_text().count("\n") == 3
    assert "first stage" in (out / "report.md").read_text().lower()
    # second run reads the cached vectors and re-ranked lists and gives identical metrics
    cached = list((tmp_path / "cache").glob("*.jsonl"))
    assert len(cached) == 1 and cached[0].read_text().count("\n") == 2
    assert "chosen_system" not in r["selection"]
    r2 = run_comparison(
        test, encoders, {"overlap": OverlapScorer()}, out, dev=dev, dataset="toy",
        fusions=[("hash",), ("pair",), ("hash", "pair")], cache_dir=tmp_path / "cache",
        depth=5, rerank_depth=5, n_boot=100,
    )
    assert r2["systems"] == r["systems"]
    assert r2["index_seconds"]["dense:hash"] is None


def test_run_comparison_fixed_first_stage_without_dev(tmp_path):
    _, test = _datasets()
    r = run_comparison(test, {"hash": HashingEncoder()}, {"overlap": OverlapScorer()},
                       tmp_path, first_stage="hybrid:hash", depth=5, rerank_depth=5, n_boot=50)
    assert r["selection"]["split"] is None
    assert "hybrid:hash>>rerank:overlap" in r["systems"]
    c = comparison(r, "hybrid:hash>>rerank:overlap", "bm25")
    d = comparison(r, "bm25", "hybrid:hash>>rerank:overlap")
    assert c["diff"] == pytest.approx(-d["diff"])
    with pytest.raises(ValueError):
        run_comparison(test, {"hash": HashingEncoder()}, {}, tmp_path)
    with pytest.raises(ValueError):
        run_comparison(test, {"hash": HashingEncoder()}, {}, tmp_path, first_stage="nope")


def test_dev_test_overlap_is_rejected(tmp_path):
    _, test = _datasets()
    with pytest.raises(ValueError):
        run_comparison(test, {}, {}, tmp_path, dev=test)


def test_model_registry_short_names():
    assert short_name("ncbi/MedCPT-Cross-Encoder", RERANKERS) == "medcpt"
    assert short_name("bge-base", ENCODERS) == "bge-base"
    assert short_name("some/other-model", ENCODERS) == "some/other-model"


def test_rerank_dev_picks_overall_system_on_dev(tmp_path):
    dev, test = _datasets()
    r = run_comparison(test, {"hash": HashingEncoder()}, {"overlap": OverlapScorer()},
                       tmp_path / "o", dev=dev, cache_dir=tmp_path / "c", depth=5,
                       rerank_depth=5, n_boot=50, rerank_dev=True)
    sel = r["selection"]
    first = sel["chosen_first_stage"]
    key = f"{first}>>rerank:overlap"
    assert key in sel["dev_ndcg10"]
    assert sel["chosen_system"] in {first, key}
    best = max(sel["dev_ndcg10"][first], sel["dev_ndcg10"][key])
    assert sel["dev_ndcg10"][sel["chosen_system"]] == best
    assert len(list((tmp_path / "c").glob("*_dev_*.jsonl"))) == 1


def test_latency_sample_reuses_cached_vectors(tmp_path):
    _, test = _datasets()
    run_comparison(test, {"hash": HashingEncoder()}, {}, tmp_path / "o", dataset="toy",
                   first_stage="hybrid:hash", cache_dir=tmp_path / "c", depth=5, n_boot=20)
    r = latency_sample(test, {"hash": HashingEncoder()}, {"overlap": OverlapScorer()},
                       "hybrid:hash", tmp_path / "lat.json", dataset="toy",
                       cache_dir=tmp_path / "c", n_queries=1, depth=5, rerank_depth=5)
    assert r["n_queries"] == 1
    assert {"bm25", "dense:hash", "hybrid:hash", "rerank:overlap",
            "hybrid:hash>>rerank:overlap"} <= set(r["latency"])
    assert json.loads((tmp_path / "lat.json").read_text())["first_stage"] == "hybrid:hash"
