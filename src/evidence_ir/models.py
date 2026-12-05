"""Short names for the encoders and re-rankers compared in this repo (all from Hugging Face)."""

from __future__ import annotations

ENCODERS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "medcpt": "ncbi/MedCPT-Query-Encoder + ncbi/MedCPT-Article-Encoder",
}
RERANKERS = {
    "msmarco-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "medcpt": "ncbi/MedCPT-Cross-Encoder",
}


def short_name(model: str, registry: dict[str, str]) -> str:
    """Registry key for a short name or a full model id (unknown ids are returned unchanged)."""
    if model in registry:
        return model
    for key, full in registry.items():
        if model == full:
            return key
    return model


def load_encoder(name: str, batch_size: int = 16):
    """Build an encoder from a short name or a sentence-transformers model id."""
    from .dense import MedCPTEncoder, SentenceTransformerEncoder

    if name == "medcpt":
        return MedCPTEncoder(batch_size=batch_size)
    enc = SentenceTransformerEncoder(ENCODERS.get(name, name), batch_size=batch_size)
    return enc


def load_reranker(name: str, batch_size: int = 16):
    """Build a cross-encoder scorer from a short name or a model id."""
    from .rerank import CrossEncoderScorer

    return CrossEncoderScorer(RERANKERS.get(name, name), batch_size=batch_size)
