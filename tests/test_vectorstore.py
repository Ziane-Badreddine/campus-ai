import numpy as np
import pytest

from rag.chunking import chunk_corpus
from rag.vectorstore import VectorStore, corpus_fingerprint, load_or_build
from tests.fakes import FakeEmbedder


@pytest.fixture(scope="module")
def store():
    return VectorStore.build(chunk_corpus(), FakeEmbedder())


def test_index_has_one_vector_per_chunk(store):
    assert store.index.ntotal == len(store.chunks) > 0
    assert store.index.d == FakeEmbedder.dimension


def test_search_returns_sorted_scores_and_ranks(store):
    results = store.search(FakeEmbedder().embed_query("absences non justifiées défaillant"), k=5)
    assert len(results) == 5
    assert [r.rank for r in results] == [1, 2, 3, 4, 5]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0001 for s in scores)


def test_search_finds_the_right_document(store):
    embedder = FakeEmbedder()
    results = store.search(embedder.embed_query("absences non justifiées défaillant TD TP"), k=3)
    assert "regulations/assiduite_absences.md" in {r.chunk.source for r in results}

    results = store.search(embedder.embed_query("délai attestation de scolarité 48 heures"), k=3)
    assert "procedures/procedure_attestation_scolarite.md" in {r.chunk.source for r in results}


def test_search_with_category_filter(store):
    results = store.search(FakeEmbedder().embed_query("examen date salle"), k=4, category="calendar")
    assert results and all(r.chunk.category == "calendar" for r in results)


def test_k_larger_than_index_and_invalid_k(store):
    query = FakeEmbedder().embed_query("rattrapage")
    assert len(store.search(query, k=10_000)) == len(store.chunks)
    assert store.search(query, k=0) == []


def test_query_dimension_is_checked(store):
    with pytest.raises(ValueError):
        store.search(np.ones(12, dtype="float32"), k=3)


def test_save_and_load_roundtrip(store, tmp_path):
    store.save(tmp_path / "idx")
    loaded = VectorStore.load(tmp_path / "idx", expected_model="fake-bow")
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in store.chunks]
    assert loaded.fingerprint == store.fingerprint

    query = FakeEmbedder().embed_query("réservation salle amphi 48 heures")
    original = [(r.chunk.chunk_id, round(r.score, 5)) for r in store.search(query, k=5)]
    restored = [(r.chunk.chunk_id, round(r.score, 5)) for r in loaded.search(query, k=5)]
    assert original == restored


def test_load_rejects_a_different_model(store, tmp_path):
    store.save(tmp_path / "idx")
    with pytest.raises(ValueError, match="Reconstruisez"):
        VectorStore.load(tmp_path / "idx", expected_model="autre-modele")


def test_fingerprint_changes_with_content():
    chunks = chunk_corpus()
    before = corpus_fingerprint(chunks)
    chunks[0].text += " modifié"
    assert corpus_fingerprint(chunks) != before


def test_load_or_build_reuses_then_rebuilds_when_corpus_changes(tmp_path):
    docs = tmp_path / "documents" / "regulations"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text("# Règle A\n\n## Article 1\n\n" + "Les étudiants doivent respecter le règlement. " * 6, encoding="utf-8")
    (docs / "b.md").write_text("# Règle B\n\n## Article 1\n\n" + "Les examens ont lieu en janvier et en juin. " * 6, encoding="utf-8")
    index_dir = tmp_path / "faiss_index"
    embedder = FakeEmbedder()

    first = load_or_build(embedder, index_dir, tmp_path / "documents")
    assert embedder.passage_calls == 1

    second = load_or_build(embedder, index_dir, tmp_path / "documents")
    assert embedder.passage_calls == 1  # chargé depuis le disque, pas de recalcul
    assert second.fingerprint == first.fingerprint

    (docs / "b.md").write_text("# Règle B\n\n## Article 1\n\nTexte complètement différent. " * 8, encoding="utf-8")
    third = load_or_build(embedder, index_dir, tmp_path / "documents")
    assert embedder.passage_calls == 2
    assert third.fingerprint != first.fingerprint

    load_or_build(embedder, index_dir, tmp_path / "documents", rebuild=True)
    assert embedder.passage_calls == 3


def test_build_rejects_empty_chunk_list():
    with pytest.raises(ValueError):
        VectorStore.build([], FakeEmbedder())


@pytest.mark.slow
def test_real_model_retrieves_relevant_chunks():
    """Nécessite sentence-transformers et l'accès à Hugging Face (téléchargement du modèle)."""
    pytest.importorskip("sentence_transformers")
    from rag.embeddings import Embedder

    embedder = Embedder()
    try:
        store = VectorStore.build(chunk_corpus(), embedder)
    except OSError as error:  # modèle non téléchargeable (hors-ligne)
        pytest.skip(f"Modèle indisponible : {error}")

    cases = {
        "Combien d'absences avant d'être défaillant ?": "regulations/assiduite_absences.md",
        "Quel est le délai pour obtenir une attestation de scolarité ?": "procedures/procedure_attestation_scolarite.md",
        "Quand ont lieu les examens de rattrapage d'hiver ?": "calendar/calendrier_examens_2027.md",
        "Qui peut réserver un amphi ?": "procedures/procedure_reservation_salle.md",
    }
    for question, expected_source in cases.items():
        results = store.search(embedder.embed_query(question), k=3)
        assert expected_source in {r.chunk.source for r in results}, question