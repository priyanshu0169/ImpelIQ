"""
BM25 keyword vectors: the "exact words" half of hybrid search.

Dense embeddings capture *meaning* ("cost" is close to "price"), but they are weak
at exact terms: product names, acronyms, codes, people's names ("Lumi'k", "SOC 2",
"AcmeCentral"). A keyword index is the opposite. Hybrid search runs both and
fuses the results, so each covers the other's blind spot.

How BM25 works, in short. A document's score for a query is the sum, over query
words, of   IDF(word) x TF-part(word in document)   where

  * IDF ("inverse document frequency") is high for rare words and low for common
    ones. Qdrant computes it for us across the whole collection (Modifier.IDF).
  * the TF-part ("term frequency") grows with how often the word appears in the
    chunk, but with diminishing returns (k1), and is normalised by chunk length (b)
    so long chunks don't win just by being long. We compute that part here.

A sparse vector is just {word-index: weight} for the few words a text contains.
Word -> index uses a stable hash (md5), NOT Python's hash(): Python randomises
hash() per process, so indices would differ between ingestion and query time.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

import snowballstemmer
from qdrant_client import models

# Standard BM25 constants.
K1 = 1.2  # how quickly repeated words stop adding score
B = 0.75  # how strongly to normalise by length
AVERAGE_LENGTH = 256.0  # assumed average chunk length in words (as fastembed does)

_WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")

# Words so common they carry no search signal.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your yours
    yourself yourselves
    """.split()
)


class Bm25Encoder:
    """Turns text into BM25-weighted sparse vectors for Qdrant."""

    def __init__(self, language: str = "english") -> None:
        # Stemming maps "services", "serviced", "servicing" to one word: "servic".
        self._stemmer = snowballstemmer.stemmer(language)

    def tokens(self, text: str) -> list[str]:
        words = [word.replace("’", "'") for word in _WORD.findall(text.lower())]
        return self._stemmer.stemWords([word for word in words if word not in STOPWORDS])

    @staticmethod
    def index_of(token: str) -> int:
        # First 4 bytes of md5 -> an unsigned 32-bit integer. Collisions are rare and
        # harmless (two rare words occasionally sharing a slot).
        return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:4], "little")

    def encode_document(self, text: str) -> models.SparseVector:
        """Weight each word by the BM25 term-frequency formula."""
        counts = Counter(self.tokens(text))
        length = sum(counts.values())
        weights: dict[int, float] = {}
        for token, frequency in counts.items():
            normaliser = K1 * (1 - B + B * length / AVERAGE_LENGTH)
            weight = frequency * (K1 + 1) / (frequency + normaliser)
            index = self.index_of(token)
            weights[index] = weights.get(index, 0.0) + weight
        return models.SparseVector(indices=list(weights), values=list(weights.values()))

    def encode_query(self, text: str) -> models.SparseVector:
        """A query word simply counts once; Qdrant multiplies in the IDF."""
        indices = sorted({self.index_of(token) for token in self.tokens(text)})
        return models.SparseVector(indices=indices, values=[1.0] * len(indices))
