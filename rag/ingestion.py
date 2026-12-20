"""Ingestion des documents du corpus (Markdown, TXT, PDF).

Chaque fichier devient un `Document` composé d'une ou plusieurs `Page`.
Les fichiers Markdown et TXT n'ont qu'une page (numéro `None`) ; les PDF
sont lus page par page avec PyMuPDF pour pouvoir citer le numéro de page.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"


@dataclass
class Page:
    number: int | None  # None pour les fichiers sans pagination (MD, TXT)
    text: str


@dataclass
class Document:
    source: str  # chemin relatif au dossier documents/, ex. "regulations/regime_evaluation.md"
    category: str  # premier sous-dossier : regulations, courses, calendar, procedures
    title: str
    pages: list[Page]

    @property
    def is_markdown(self) -> bool:
        return self.source.lower().endswith(".md")


def _normalize(text: str) -> str:
    """Uniformise les fins de ligne et retire les espaces superflus."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_pdf(path: Path) -> list[Page]:
    import pymupdf  # PyMuPDF

    pages: list[Page] = []
    with pymupdf.open(path) as pdf:
        for index, page in enumerate(pdf, start=1):
            text = _normalize(page.get_text("text"))
            if text:
                pages.append(Page(number=index, text=text))
            else:
                logger.warning("%s : page %d sans texte (PDF scanné ?)", path.name, index)
    return pages


def _guess_title(pages: list[Page], fallback: str) -> str:
    for page in pages:
        for line in page.text.splitlines():
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
            if line:
                return line[:120]
    return fallback


def load_document(path: Path, root: Path = DEFAULT_DOCUMENTS_DIR) -> Document | None:
    """Charge un fichier ; retourne None si le format n'est pas supporté ou s'il est vide."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return None

    if suffix == ".pdf":
        pages = _read_pdf(path)
    else:
        text = _normalize(path.read_text(encoding="utf-8"))
        pages = [Page(number=None, text=text)] if text else []

    if not pages:
        logger.warning("%s : aucun texte extrait, fichier ignoré", path)
        return None

    try:
        relative = path.resolve().relative_to(Path(root).resolve())
    except ValueError:
        relative = Path(path.name)
    category = relative.parts[0] if len(relative.parts) > 1 else "general"
    return Document(
        source=relative.as_posix(),
        category=category,
        title=_guess_title(pages, fallback=path.stem),
        pages=pages,
    )


def load_documents(root: Path = DEFAULT_DOCUMENTS_DIR) -> list[Document]:
    """Charge tous les documents supportés sous `root`, triés par chemin."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier de documents introuvable : {root}")
    documents = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            document = load_document(path, root)
            if document is not None:
                documents.append(document)
    logger.info("%d documents chargés depuis %s", len(documents), root)
    return documents