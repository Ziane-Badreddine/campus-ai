"""Index vectoriel FAISS pour les chunks du corpus.

L'index est un `IndexFlatIP` (recherche exacte, produit scalaire) sur des vecteurs
normalisés, donc le score retourné est une similarité cosinus. Pour un corpus de
quelques centaines de chunks, une recherche exacte est instantanée.

Sur disque (dossier `faiss_index/`, ignoré par Git) :
- index.faiss : l'index FAISS
- chunks.json : les chunks, dans le même ordre que l'index
- meta.json   : modèle d'embedding, dimension, empreinte du corpus, date de construction

Utilisation :
    store = load_or_build()                       # reconstruit seulement si le corpus a changé
    results = store.search(embedder.embed_query("..."), k=5)

Commande : python -m rag.vectorstore [--rebuild]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from rag.chunking import Chunk, chunk_corpus
from rag.ingestion import DEFAULT_DOCUMENTS_DIR

logger = logging.getLogger(__name__)

DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "faiss_index"
INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
META_FILE = "meta.json"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # similarité cosinus, entre -1 et 1 (en pratique 0 à 1)
    rank: int  # 1 = meilleur résultat


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """Empreinte du contenu : change dès qu'un chunk (texte, source, section) change."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.chunk_id}\x00{chunk.section}\x00{chunk.text}\x00".encode("utf-8"))
    return digest.hexdigest()


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], model_name: str, fingerprint: str | None = None):
        if index.ntotal != len(chunks):
            raise ValueError(f"L'index contient {index.ntotal} vecteurs pour {len(chunks)} chunks")
        self.index = index
        self.chunks = chunks
        self.model_name = model_name
        self.fingerprint = fingerprint or corpus_fingerprint(chunks)

    # ------------------------------------------------------------ construction
    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "VectorStore":
        if not chunks:
            raise ValueError("Aucun chunk à indexer")
        vectors = np.ascontiguousarray(embedder.embed_passages([c.embed_text for c in chunks]), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("L'embedder doit retourner une matrice (nb_chunks, dimension)")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        logger.info("Index construit : %d vecteurs, dimension %d", index.ntotal, index.d)
        return cls(index, chunks, embedder.model_name)

    # ------------------------------------------------------------ recherche
    def search(self, query_vector: np.ndarray, k: int = 5, category: str | None = None) -> list[SearchResult]:
        """Retourne les `k` chunks les plus proches, du plus au moins similaire.

        `category` limite la recherche à un type de document (regulations, courses,
        calendar, procedures).
        """
        query = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        if query.shape[1] != self.index.d:
            raise ValueError(f"Dimension de la requête ({query.shape[1]}) différente de celle de l'index ({self.index.d})")
        if k <= 0 or self.index.ntotal == 0:
            return []

        fetch = self.index.ntotal if category else min(k, self.index.ntotal)
        scores, ids = self.index.search(query, fetch)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            if category and chunk.category != category:
                continue
            results.append(SearchResult(chunk=chunk, score=float(score), rank=len(results) + 1))
            if len(results) == k:
                break
        return results

    # ------------------------------------------------------------ persistance
    def save(self, directory: Path = DEFAULT_INDEX_DIR) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        (directory / CHUNKS_FILE).write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        meta = {
            "model_name": self.model_name,
            "dimension": self.index.d,
            "num_chunks": len(self.chunks),
            "fingerprint": self.fingerprint,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (directory / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = DEFAULT_INDEX_DIR, expected_model: str | None = None) -> "VectorStore":
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if expected_model and meta["model_name"] != expected_model:
            raise ValueError(
                f"Index construit avec « {meta['model_name']} », mais le modèle demandé est « {expected_model} ». "
                "Reconstruisez l'index."
            )
        index = faiss.read_index(str(directory / INDEX_FILE))
        raw_chunks = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw_chunks]
        return cls(index, chunks, meta["model_name"], meta.get("fingerprint"))


def load_or_build(
    embedder=None,
    directory: Path = DEFAULT_INDEX_DIR,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
    rebuild: bool = False,
) -> VectorStore:
    """Charge l'index sur disque, ou le (re)construit s'il manque, si le corpus a changé
    ou si le modèle d'embedding n'est plus le même."""
    if embedder is None:
        from rag.embeddings import Embedder

        embedder = Embedder()

    chunks = chunk_corpus(documents_dir)
    fingerprint = corpus_fingerprint(chunks)
    directory = Path(directory)

    if not rebuild and (directory / META_FILE).exists():
        try:
            store = VectorStore.load(directory, expected_model=embedder.model_name)
            if store.fingerprint == fingerprint:
                logger.info("Index existant chargé (%d chunks)", len(store.chunks))
                return store
            logger.info("Le corpus a changé : reconstruction de l'index")
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
            logger.info("Index inutilisable (%s) : reconstruction", error)

    store = VectorStore.build(chunks, embedder)
    store.save(directory)
    return store


def _main() -> None:
    parser = argparse.ArgumentParser(description="Construit (ou charge) l'index FAISS du corpus.")
    parser.add_argument("--docs", default=str(DEFAULT_DOCUMENTS_DIR))
    parser.add_argument("--out", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--rebuild", action="store_true", help="force la reconstruction")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = load_or_build(directory=Path(args.out), documents_dir=Path(args.docs), rebuild=args.rebuild)
    print(f"Index prêt : {len(store.chunks)} chunks, dimension {store.index.d}, modèle {store.model_name}")
    print(f"Dossier : {args.out}")


if __name__ == "__main__":
    _main()