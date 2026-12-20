"""Découpage des documents en chunks pour l'indexation.

Stratégie :
- Markdown : découpage par titres (# / ## / ###). Chaque section garde son fil
  d'Ariane (ex. « Régime d'évaluation > Article 5 — Session de rattrapage »).
  Les sections trop courtes sont fusionnées avec les suivantes ; les sections
  trop longues sont redécoupées par paragraphes avec chevauchement.
- TXT / PDF : découpage par paragraphes, page par page (le numéro de page est
  conservé pour les citations), avec chevauchement.

La taille est estimée en tokens (~4 caractères par token), ce qui évite
de dépendre d'un tokenizer précis.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.ingestion import DEFAULT_DOCUMENTS_DIR, Document, load_documents

MAX_TOKENS = 400
MIN_TOKENS = 80
OVERLAP_TOKENS = 50

_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    category: str
    doc_title: str
    section: str | None
    page: int | None
    tokens: int

    @property
    def embed_text(self) -> str:
        """Texte à vectoriser : le contexte (document + section) améliore la recherche."""
        context = self.section or self.doc_title
        return f"{context}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


# ---------------------------------------------------------------- découpage générique

def _atomize(text: str, max_tokens: int) -> list[str]:
    """Découpe `text` en morceaux de taille <= max_tokens (paragraphes, lignes, phrases, mots)."""
    text = text.strip()
    if not text:
        return []
    if estimate_tokens(text) <= max_tokens:
        return [text]

    for separator in (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+"):
        parts = [p.strip() for p in re.split(separator, text) if p.strip()]
        if len(parts) > 1:
            atoms: list[str] = []
            for part in parts:
                atoms.extend(_atomize(part, max_tokens))
            return atoms

    # dernier recours : coupe par mots
    words, atoms, current = text.split(), [], []
    for word in words:
        current.append(word)
        if estimate_tokens(" ".join(current)) >= max_tokens:
            atoms.append(" ".join(current))
            current = []
    if current:
        atoms.append(" ".join(current))
    return atoms


def split_text(text: str, max_tokens: int = MAX_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[str]:
    """Regroupe les morceaux jusqu'à max_tokens, avec un chevauchement entre chunks consécutifs."""
    atoms = _atomize(text, max_tokens)
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    for atom in atoms:
        atom_size = estimate_tokens(atom)
        if current and size + atom_size > max_tokens:
            chunks.append("\n\n".join(current))
            # reprend la fin du chunk précédent comme contexte
            tail: list[str] = []
            tail_size = 0
            for previous in reversed(current):
                previous_size = estimate_tokens(previous)
                if tail_size + previous_size > overlap_tokens:
                    break
                tail.insert(0, previous)
                tail_size += previous_size
            current, size = tail, tail_size
        current.append(atom)
        size += atom_size

    if current:
        last = "\n\n".join(current)
        # évite un dernier chunk composé uniquement du chevauchement
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


# ---------------------------------------------------------------- Markdown

@dataclass
class _Section:
    breadcrumb: str
    text: str  # inclut la ligne de titre


def _markdown_sections(text: str, doc_title: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    breadcrumb = doc_title
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        # ignore les sections qui ne contiennent que leur titre
        has_content = any(line.strip() and not _HEADING.match(line) for line in body.splitlines())
        if has_content:
            sections.append(_Section(breadcrumb, body))
        buffer.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            # le titre H1 est déjà celui du document : pas de répétition
            names = [name for lvl, name in stack if not (lvl == 1 and name == doc_title)]
            breadcrumb = " > ".join([doc_title] + names) if names else doc_title
        buffer.append(line)
    flush()
    return sections


def _chunk_markdown(doc: Document, max_tokens: int, min_tokens: int, overlap_tokens: int) -> list[tuple[str, str | None, int | None]]:
    text = "\n\n".join(page.text for page in doc.pages)
    sections = _markdown_sections(text, doc.title)

    # fusion des sections courtes avec les suivantes
    merged: list[_Section] = []
    for section in sections:
        if merged:
            previous = merged[-1]
            combined = estimate_tokens(previous.text) + estimate_tokens(section.text)
            if estimate_tokens(previous.text) < min_tokens and combined <= max_tokens:
                # l'introduction (titre seul) prend le nom de la première vraie section
                if previous.breadcrumb == doc.title:
                    label = section.breadcrumb
                else:  # citation exacte : on liste aussi les sections fusionnées
                    label = f"{previous.breadcrumb} + {section.breadcrumb.split(' > ')[-1]}"
                merged[-1] = _Section(label, previous.text + "\n\n" + section.text)
                continue
        merged.append(section)

    # une toute dernière section courte est rattachée à la précédente
    if len(merged) > 1 and estimate_tokens(merged[-1].text) < min_tokens:
        last = merged.pop()
        if estimate_tokens(merged[-1].text) + estimate_tokens(last.text) <= max_tokens:
            label = f"{merged[-1].breadcrumb} + {last.breadcrumb.split(' > ')[-1]}"
            merged[-1] = _Section(label, merged[-1].text + "\n\n" + last.text)
        else:
            merged.append(last)

    pieces: list[tuple[str, str | None, int | None]] = []
    for section in merged:
        for part in split_text(section.text, max_tokens, overlap_tokens):
            pieces.append((part, section.breadcrumb, None))
    return pieces


# ---------------------------------------------------------------- TXT / PDF

def _chunk_plain(doc: Document, max_tokens: int, overlap_tokens: int) -> list[tuple[str, str | None, int | None]]:
    pieces: list[tuple[str, str | None, int | None]] = []
    for page in doc.pages:
        for part in split_text(page.text, max_tokens, overlap_tokens):
            pieces.append((part, None, page.number))
    return pieces


# ---------------------------------------------------------------- API publique

def chunk_document(
    doc: Document,
    max_tokens: int = MAX_TOKENS,
    min_tokens: int = MIN_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens doit être inférieur à max_tokens")

    if doc.is_markdown:
        pieces = _chunk_markdown(doc, max_tokens, min_tokens, overlap_tokens)
    else:
        pieces = _chunk_plain(doc, max_tokens, overlap_tokens)

    chunks = []
    for index, (text, section, page) in enumerate(pieces):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.source}::{index:03d}",
                text=text,
                source=doc.source,
                category=doc.category,
                doc_title=doc.title,
                section=section,
                page=page,
                tokens=estimate_tokens(text),
            )
        )
    return chunks


def chunk_documents(documents: list[Document], **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        chunks.extend(chunk_document(doc, **kwargs))
    return chunks


def chunk_corpus(root: Path = DEFAULT_DOCUMENTS_DIR, **kwargs) -> list[Chunk]:
    """Raccourci : charge tous les documents de `root` et les découpe."""
    return chunk_documents(load_documents(root), **kwargs)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Découpe le corpus et affiche des statistiques.")
    parser.add_argument("root", nargs="?", default=str(DEFAULT_DOCUMENTS_DIR))
    parser.add_argument("--show", action="store_true", help="affiche chaque chunk")
    args = parser.parse_args()

    documents = load_documents(Path(args.root))
    chunks = chunk_documents(documents)
    sizes = [c.tokens for c in chunks]
    print(f"{len(documents)} documents -> {len(chunks)} chunks")
    print(f"tokens/chunk : min={min(sizes)} moyenne={sum(sizes) // len(sizes)} max={max(sizes)}")
    if args.show:
        for chunk in chunks:
            print(f"\n--- {chunk.chunk_id} | {chunk.section} | {chunk.tokens} tokens ---\n{chunk.text}")


if __name__ == "__main__":
    _main()