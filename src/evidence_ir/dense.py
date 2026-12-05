"""Dense bi-encoder retrieval with exact (brute-force) inner-product search."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

import numpy as np

from .bm25 import top_k
from .data import split_title


class Encoder(Protocol):
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_docs(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Wraps a sentence-transformers model; vectors are L2-normalised so dot = cosine.

    BGE models expect an instruction prefix on queries only.
    """

    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str | None = None,
        batch_size: int = 32,
        max_seq_length: int = 512,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        if query_prefix is None:
            query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class MedCPTEncoder:
    """NCBI MedCPT (Jin et al., 2023): separate query and article BERT encoders, [CLS] pooling.

    Trained contrastively on PubMed search logs. Articles are encoded as a (title, abstract)
    sentence pair, queries up to 64 tokens, and relevance is the raw inner product (the model
    card does not normalise), which ``DenseRetriever`` computes as a dot product.
    """

    model_name = "ncbi/MedCPT"

    def __init__(
        self,
        query_model: str = "ncbi/MedCPT-Query-Encoder",
        article_model: str = "ncbi/MedCPT-Article-Encoder",
        batch_size: int = 16,
        query_max_length: int = 64,
        doc_max_length: int = 512,
        device: str | None = None,
    ) -> None:
        import torch  # optional dependency
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.q_tok = AutoTokenizer.from_pretrained(query_model)
        self.q_model = AutoModel.from_pretrained(query_model).to(self.device).eval()
        self.d_tok = AutoTokenizer.from_pretrained(article_model)
        self.d_model = AutoModel.from_pretrained(article_model).to(self.device).eval()
        self.batch_size = batch_size
        self.query_max_length = query_max_length
        self.doc_max_length = doc_max_length

    def _cls(self, tok, model, first, second, max_length: int) -> np.ndarray:
        # longest inputs first, so each batch pads to a similar length
        order = sorted(range(len(first)), key=lambda i: -len(first[i]) - len(second[i] or ""))
        out = np.zeros((len(first), model.config.hidden_size), dtype=np.float32)
        with self._torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s : s + self.batch_size]
                a = [first[i] for i in idx]
                b = [second[i] for i in idx] if second[idx[0]] is not None else None
                enc = tok(
                    a, b, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
                ).to(self.device)
                out[idx] = model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
        return out

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._cls(
            self.q_tok, self.q_model, list(texts), [None] * len(texts), self.query_max_length
        )

    def encode_doc_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return self._cls(
            self.d_tok,
            self.d_model,
            [t for t, _ in pairs],
            [b for _, b in pairs],
            self.doc_max_length,
        )

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.encode_doc_pairs([(t, "") for t in texts])


def encode_corpus(
    encoder: Encoder, corpus: dict[str, str], titles: dict[str, str] | None = None
) -> tuple[list[str], np.ndarray]:
    """Document ids and vectors; encoders with ``encode_doc_pairs`` get (title, body) pairs."""
    doc_ids = list(corpus)
    pair_fn = getattr(encoder, "encode_doc_pairs", None)
    if pair_fn is not None and titles:
        vecs = pair_fn([split_title(corpus[d], titles.get(d, "")) for d in doc_ids])
    else:
        vecs = encoder.encode_docs([corpus[d] for d in doc_ids])
    return doc_ids, np.asarray(vecs, dtype=np.float32)


class DenseRetriever:
    name = "dense"

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.doc_ids: list[str] = []
        self.doc_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def index(self, corpus: dict[str, str], titles: dict[str, str] | None = None) -> DenseRetriever:
        self.doc_ids, self.doc_matrix = encode_corpus(self.encoder, corpus, titles)
        return self

    def load(self, doc_ids: list[str], matrix: np.ndarray) -> DenseRetriever:
        """Use precomputed document vectors (e.g. from an on-disk cache)."""
        self.doc_ids, self.doc_matrix = list(doc_ids), np.asarray(matrix, dtype=np.float32)
        return self

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        qvec = np.asarray(self.encoder.encode_queries([query])[0], dtype=np.float32)
        return top_k(self.doc_ids, self.doc_matrix @ qvec, k)


def dense_index(
    name: str,
    encoder: Encoder,
    corpus: dict[str, str],
    titles: dict[str, str] | None,
    cache: Path | None,
) -> tuple[DenseRetriever, float | None]:
    """Dense retriever over ``corpus``; returns (retriever, encode seconds, None if cached)."""
    retriever = DenseRetriever(encoder)
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["doc_ids"]) != list(corpus):
            raise ValueError(f"embedding cache {cache} does not match the corpus ({name})")
        return retriever.load(list(z["doc_ids"]), z["vectors"]), None
    t0 = time.perf_counter()
    doc_ids, vecs = encode_corpus(encoder, corpus, titles)
    seconds = time.perf_counter() - t0
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, doc_ids=np.array(doc_ids), vectors=vecs)
    return retriever.load(doc_ids, vecs), seconds
