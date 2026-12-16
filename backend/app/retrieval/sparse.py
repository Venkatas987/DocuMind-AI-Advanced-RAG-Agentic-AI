import hashlib
import math
import re
from collections import Counter

from qdrant_client import models

_STOPWORDS = frozenset(
    {
        "a", "about", "all", "also", "an", "and", "any", "are", "as", "at",
        "be", "been", "being", "between", "both", "by",
        "can", "could",
        "did", "do", "does",
        "each",
        "for", "from",
        "had", "has", "have", "he", "how",
        "in", "into", "is", "it", "its",
        "just",
        "many", "more", "most", "much",
        "of", "on", "only", "or", "other", "over",
        "should", "some", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
        "under", "used", "using",
        "very",
        "was", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized unigrams for sparse lexical retrieval."""
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    return [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]


def token_to_index(token: str) -> int:
    """Deterministically hash a token to a positive 31-bit integer index."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def encode_sparse_vector(text: str) -> models.SparseVector:
    """Build a sublinear-TF sparse vector compatible with Qdrant IDF sparse search."""
    tokens = tokenize(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    index_weights: dict[int, float] = {}
    for token, count in counts.items():
        idx = token_to_index(token)
        tf_weight = 1.0 + math.log(count)
        # Sum on rare 31-bit hash collisions to keep indices strictly unique
        index_weights[idx] = index_weights.get(idx, 0.0) + tf_weight

    sorted_items = sorted(index_weights.items(), key=lambda pair: pair[0])
    return models.SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[round(val, 6) for _, val in sorted_items],
    )
