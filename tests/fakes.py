"""Doublures de test partagées : aucun téléchargement de modèle, aucun appel réseau."""

import re
import zlib

import numpy as np


class FakeEmbedder:
    """Embedder déterministe (sac de mots haché), normalisé comme le vrai modèle."""

    model_name = "fake-bow"
    dimension = 1024

    def __init__(self):
        self.passage_calls = 0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype="float32")
        for word in re.findall(r"\w+", text.lower()):
            if len(word) < 4:  # ignore les mots outils (de, et, au...) comme le ferait un vrai modèle
                continue
            vector[zlib.crc32(word.encode()) % self.dimension] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts):
        self.passage_calls += 1
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """LLM scripté : retourne `reply` et garde la trace des appels."""

    def __init__(self, reply: str = "Réponse de test [1]."):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply