"""Génération des embeddings avec Sentence Transformers.

Le modèle par défaut est `intfloat/multilingual-e5-small` (variable d'environnement
`EMBEDDING_MODEL`). Les modèles E5 exigent un préfixe : « passage: » pour les
documents et « query: » pour les questions ; il est ajouté automatiquement.
Les vecteurs sont normalisés : le produit scalaire équivaut à la similarité cosinus.
"""

from __future__ import annotations

import os

import numpy as np

try:  # .env facultatif
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


def default_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


class Embedder:
    def __init__(self, model_name: str | None = None, batch_size: int = 32, device: str | None = None):
        self.model_name = model_name or default_model_name()
        self.batch_size = batch_size
        self.device = device
        self._model = None

    @property
    def uses_e5_prefix(self) -> bool:
        return "e5" in self.model_name.lower()

    @property
    def model(self):
        """Chargement paresseux : le modèle n'est téléchargé qu'au premier usage."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_embedding_dimension())

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype="float32")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if self.uses_e5_prefix:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        if self.uses_e5_prefix:
            text = f"query: {text}"
        return self._encode([text])[0]