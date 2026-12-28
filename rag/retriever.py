"""Recherche de passages pertinents (couche utilisée par l'agent et l'interface).

    from rag.retriever import get_retriever
    passages = get_retriever().retrieve("Combien d'absences avant d'être défaillant ?", k=5)
    # -> [{"text", "source", "section", "page", "score", "chunk_id"}, ...]
    # Liste vide = aucun passage assez proche : répondre « je ne sais pas ».

Le seuil de similarité (`min_score`) décide si la question est couverte par le corpus.
Il dépend du modèle d'embedding : les modèles E5 donnent des scores groupés dans une
zone haute, donc il faut le calibrer (voir `python -m rag.retriever --calibrate`) puis le
fixer avec la variable d'environnement RAG_MIN_SCORE.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from statistics import mean

from rag.vectorstore import SearchResult, VectorStore

DEFAULT_K = 5
DEFAULT_MIN_SCORE = 0.80  # PROVISOIRE : à recalibrer avec le vrai modèle
MAX_QUERY_CHARS = 1000
CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "evaluation" / "calibration_questions.json"


def min_score_from_env(default: float = DEFAULT_MIN_SCORE) -> float:
    raw = os.getenv("RAG_MIN_SCORE")
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"RAG_MIN_SCORE invalide : {raw!r}") from error


class Retriever:
    def __init__(self, store: VectorStore, embedder, k: int = DEFAULT_K, min_score: float | None = None):
        self.store = store
        self.embedder = embedder
        self.k = k
        self.min_score = min_score_from_env() if min_score is None else min_score

    def search(self, query: str, k: int | None = None, category: str | None = None) -> list[SearchResult]:
        """Résultats bruts, sans seuil (utile pour l'évaluation et la calibration)."""
        query = (query or "").strip()[:MAX_QUERY_CHARS]
        if not query:
            return []
        vector = self.embedder.embed_query(query)
        return self.store.search(vector, k=k or self.k, category=category)

    def retrieve(self, query: str, k: int | None = None, category: str | None = None) -> list[dict]:
        """Passages dont le score atteint le seuil. Liste vide si rien de pertinent."""
        return self.select(self.search(query, k=k, category=category))

    def select(self, results: list[SearchResult]) -> list[dict]:
        """Garde les résultats dont le score atteint le seuil, au format dict."""
        return [passage_to_dict(r) for r in results if r.score >= self.min_score]


def passage_to_dict(result: SearchResult) -> dict:
    chunk = result.chunk
    return {
        "text": chunk.text,
        "source": chunk.source,
        "section": chunk.section,
        "page": chunk.page,
        "score": round(result.score, 4),
        "chunk_id": chunk.chunk_id,
    }


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Retriever partagé (index chargé une seule fois) ; l'index est reconstruit si le corpus change."""
    from rag.embeddings import Embedder
    from rag.vectorstore import load_or_build

    embedder = Embedder()
    return Retriever(load_or_build(embedder), embedder)


# ---------------------------------------------------------------- calibration du seuil

def calibrate(retriever: Retriever, questions_file: Path = CALIBRATION_FILE, k: int = 3) -> dict:
    """Compare les scores des questions du corpus et des questions hors sujet."""
    data = json.loads(Path(questions_file).read_text(encoding="utf-8"))

    in_rows = []
    for item in data["in_scope"]:
        results = retriever.search(item["question"], k=k)
        sources = [r.chunk.source for r in results]
        in_rows.append(
            {
                "question": item["question"],
                "top_score": results[0].score if results else 0.0,
                "hit_at_1": bool(sources) and sources[0] == item["expected_source"],
                "hit_at_k": item["expected_source"] in sources,
            }
        )

    out_rows = []
    for question in data["out_of_scope"]:
        results = retriever.search(question, k=1)
        out_rows.append({"question": question, "top_score": results[0].score if results else 0.0})

    in_scores = [r["top_score"] for r in in_rows]
    out_scores = [r["top_score"] for r in out_rows]
    separable = max(out_scores) < min(in_scores)
    suggested = (max(out_scores) + min(in_scores)) / 2 if separable else (mean(out_scores) + mean(in_scores)) / 2

    return {
        "in_scope": in_rows,
        "out_of_scope": out_rows,
        "hit_at_1": mean(r["hit_at_1"] for r in in_rows),
        "hit_at_k": mean(r["hit_at_k"] for r in in_rows),
        "in_min": min(in_scores),
        "in_mean": mean(in_scores),
        "out_max": max(out_scores),
        "out_mean": mean(out_scores),
        "separable": separable,
        "suggested_min_score": round(suggested, 3),
        "k": k,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Outils de diagnostic de la recherche.")
    parser.add_argument("--calibrate", action="store_true", help="calibre le seuil de similarité")
    parser.add_argument("--questions", default=str(CALIBRATION_FILE))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if not args.calibrate:
        parser.print_help()
        return

    report = calibrate(get_retriever(), Path(args.questions), k=args.k)
    print(f"\nQuestions DANS le corpus (hit@1={report['hit_at_1']:.0%}, hit@{report['k']}={report['hit_at_k']:.0%})")
    for row in report["in_scope"]:
        mark = "ok " if row["hit_at_k"] else "RATE"
        print(f"  {row['top_score']:.3f}  {mark}  {row['question']}")
    print("\nQuestions HORS corpus")
    for row in report["out_of_scope"]:
        print(f"  {row['top_score']:.3f}        {row['question']}")
    print(
        f"\nIn-scope  : min={report['in_min']:.3f} moyenne={report['in_mean']:.3f}"
        f"\nOut-scope : max={report['out_max']:.3f} moyenne={report['out_mean']:.3f}"
    )
    if report["separable"]:
        print(f"Les deux groupes sont séparables. Seuil suggéré : RAG_MIN_SCORE={report['suggested_min_score']}")
    else:
        print(
            "ATTENTION : les scores se chevauchent (une question hors sujet score plus haut qu'une question valide).\n"
            f"Seuil indicatif : RAG_MIN_SCORE={report['suggested_min_score']}. "
            "Le prompt du LLM (« Je ne sais pas ») reste la seconde protection."
        )


if __name__ == "__main__":
    _main()