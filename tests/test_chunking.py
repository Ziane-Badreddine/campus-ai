import pymupdf
import pytest

from rag.chunking import MAX_TOKENS, Chunk, chunk_corpus, chunk_document, estimate_tokens, split_text
from rag.ingestion import Document, Page, load_document, load_documents


@pytest.fixture(scope="module")
def corpus_chunks():
    return chunk_corpus()


def test_corpus_has_at_least_15_documents():
    assert len(load_documents()) >= 15


def test_all_chunks_respect_max_size(corpus_chunks):
    assert corpus_chunks
    assert all(c.tokens <= MAX_TOKENS for c in corpus_chunks)


def test_chunks_have_metadata_and_unique_ids(corpus_chunks):
    ids = [c.chunk_id for c in corpus_chunks]
    assert len(ids) == len(set(ids))
    for chunk in corpus_chunks:
        assert chunk.source and chunk.category and chunk.text.strip()
        assert chunk.section  # tous les documents du corpus sont en Markdown


def test_key_facts_are_findable_in_the_right_source(corpus_chunks):
    def sources_containing(fragment):
        return {c.source for c in corpus_chunks if fragment in c.text}

    assert "regulations/assiduite_absences.md" in sources_containing("3 absences non justifiées")
    assert "procedures/procedure_attestation_scolarite.md" in sources_containing("48 heures")
    assert "calendar/calendrier_examens_2027.md" in sources_containing("INF301 Bases de données")
    assert "regulations/regime_evaluation.md" in sources_containing("Session de rattrapage")


def test_article_stays_with_its_heading(corpus_chunks):
    chunk = next(c for c in corpus_chunks if "Une seule session de rattrapage" in c.text or "une seule session de rattrapage" in c.text)
    assert chunk.source == "regulations/regime_evaluation.md"
    assert "rattrapage" in chunk.section.lower()


def test_embed_text_includes_context(corpus_chunks):
    chunk = corpus_chunks[0]
    assert chunk.embed_text.startswith(chunk.section)


def test_split_text_overlap_and_size():
    paragraphs = [f"Paragraphe {i}. " + "mot " * 15 for i in range(12)]  # ~19 tokens chacun
    parts = split_text("\n\n".join(paragraphs), max_tokens=120, overlap_tokens=40)
    assert len(parts) > 1
    assert all(estimate_tokens(p) <= 120 + 40 for p in parts)
    # le début du chunk suivant reprend la fin du précédent
    assert parts[0].split("\n\n")[-1] in parts[1]


def test_split_text_handles_one_giant_paragraph():
    parts = split_text("mot " * 2000, max_tokens=100, overlap_tokens=10)
    assert len(parts) > 10
    assert all(estimate_tokens(p) <= 110 for p in parts)


def test_overlap_must_be_smaller_than_max():
    doc = Document("x.txt", "general", "x", [Page(None, "texte")])
    with pytest.raises(ValueError):
        chunk_document(doc, max_tokens=50, overlap_tokens=50)


def test_markdown_code_fence_headings_are_not_sections():
    text = "# Titre\n\nIntro assez longue " + "mot " * 40 + "\n\n```\n# pas un titre\n```\n"
    doc = Document("a.md", "general", "Titre", [Page(None, text)])
    chunks = chunk_document(doc)
    assert all("pas un titre" not in (c.section or "") for c in chunks)


def test_pdf_ingestion_keeps_page_numbers(tmp_path):
    pdf_path = tmp_path / "regles" / "demo.pdf"
    pdf_path.parent.mkdir()
    pdf = pymupdf.open()
    for number in (1, 2):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page {number} : le règlement prévoit une règle numéro {number}.")
    pdf.save(pdf_path)
    pdf.close()

    doc = load_document(pdf_path, root=tmp_path)
    assert doc.category == "regles"
    assert [p.number for p in doc.pages] == [1, 2]

    chunks = chunk_document(doc)
    assert [c.page for c in chunks] == [1, 2]
    assert all(isinstance(c, Chunk) and c.section is None for c in chunks)


def test_empty_and_unsupported_files_are_ignored(tmp_path):
    (tmp_path / "vide.txt").write_text("  \n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    assert load_document(tmp_path / "vide.txt", tmp_path) is None
    assert load_document(tmp_path / "image.png", tmp_path) is None