# Module RAG — Campus AI

> Responsable : **Badr** · Tâches **T03 à T06** · Branche `feature/rag`
> Version 2 du document (intégration avec l'agent de Mouad). Dernière mise à jour : 2026-12-26.

Le module RAG répond aux questions sur les documents de l'université (règlements, syllabus, calendrier, procédures) **avec des sources**, et dit « Je ne sais pas » quand le corpus ne couvre pas la question.

## 1. Pipeline

```mermaid
flowchart TD
    subgraph ING ["Indexation"]
        docs["documents/*.md, .txt, .pdf"]
        pages["Document / Page"]
        chunks["Chunk (texte, source, section, page) — 61 chunks, 80 à 249 tokens"]
        store[("VectorStore — FAISS IndexFlatIP (faiss_index/)")]

        docs -->|"ingestion.load_documents() — PyMuPDF"| pages
        pages -->|"chunking.chunk_documents() — titres Markdown"| chunks
        chunks -->|"Embedder.embed_passages() — multilingual-e5-small, 384 dim"| store
    end

    subgraph QA ["Recherche et génération"]
        question(["Question"])
        retriever["Retriever"]
        threshold{"Seuil RAG_MIN_SCORE (0.845)"}
        no_answer["« Je ne sais pas » (LLM non appelé)"]
        prompt["Prompt + extraits"]
        llm["LLM"]
        answer(["Réponse [1] [2] + sources vérifiées"])

        question -->|"Embedder.embed_query(question)"| retriever
        store -.->|"passages top-k"| retriever
        retriever --> threshold
        threshold -->|"aucun passage au-dessus"| no_answer
        threshold -->|"des passages au-dessus"| prompt
        prompt --> llm
        llm --> answer
    end
```

## 2. Fichiers

| Fichier                                 | Rôle                                                                                       |
| --------------------------------------- | ------------------------------------------------------------------------------------------ |
| `rag/ingestion.py`                      | Lecture des fichiers : `Document`, `Page`, `load_document`, `load_documents`               |
| `rag/chunking.py`                       | Découpage : `Chunk`, `chunk_document`, `chunk_documents`, `chunk_corpus`                   |
| `rag/embeddings.py`                     | `Embedder` : `embed_passages`, `embed_query` (préfixes E5 ajoutés automatiquement)         |
| `rag/vectorstore.py`                    | `VectorStore` : `build`, `search`, `save`, `load` ; `load_or_build()`                      |
| `rag/retriever.py`                      | `Retriever` : `search` (brut), `retrieve` (avec seuil) ; `get_retriever()` ; `calibrate()` |
| `rag/qa.py`                             | `answer_question()`, `Answer`, `Source`, `SYSTEM_PROMPT`, `NO_ANSWER_TEXT`                 |
| `evaluation/calibration_questions.json` | 12 questions du corpus + 16 hors corpus, pour calibrer le seuil                            |
| `tests/`                                | `test_chunking.py`, `test_vectorstore.py`, `test_retriever_qa.py`, `fakes.py`              |

## 3. Installation et configuration

```powershell
conda activate campus-ai
pip install -r requirements.txt
```

Variables d'environnement (`.env`, jamais commité) :

| Variable          | Valeur                           | Rôle                                                                 |
| ----------------- | -------------------------------- | -------------------------------------------------------------------- |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modèle d'embedding (téléchargé au premier lancement, environ 470 Mo) |
| `RAG_MIN_SCORE`   | `0.845`                          | Seuil de similarité en dessous duquel on répond « Je ne sais pas »   |

> Si `RAG_MIN_SCORE` n'est pas défini dans `.env`, `rag/retriever.py` utilise `0.80` (valeur **provisoire**), alors que `config.py` annonce `0.845`. Toujours copier `.env.example` vers `.env`, qui définit `RAG_MIN_SCORE=0.845`.

## 4. Utilisation

### Récupérer des passages (pour l'outil de recherche de l'agent)

```python
from rag.retriever import get_retriever

passages = get_retriever().retrieve("Combien d'absences avant d'être défaillant ?", k=5)
# [{"text", "source", "section", "page", "score", "chunk_id"}, ...]
# Liste vide = aucun passage assez proche : répondre « Je ne sais pas ».
```

`get_retriever()` charge l'index une seule fois et le reconstruit automatiquement si les documents ou le modèle ont changé. Un filtre existe : `retrieve(question, category="procedures")` (`regulations`, `courses`, `calendar`, `procedures`).

### Obtenir une réponse sourcée

```python
from rag.qa import answer_question
from rag.retriever import get_retriever

from core.llm import generate

answer = answer_question(question, get_retriever(), generate)

answer.text                 # réponse avec citations [1], [2]
answer.sources              # sources réellement citées (fichier, section, page, score, extrait)
answer.sources_markdown()   # "[1] regulations/assiduite_absences.md — Article 3 — ..."
answer.answerable           # False si « Je ne sais pas »
```

`llm` est une fonction `llm(system: str, user: str) -> str`. Le RAG ne dépend d'aucun fournisseur : `core.llm.generate` (Groq, écrit par Mouad) respecte déjà cette signature.

## 5. Intégration dans l'application

Le RAG est utilisé de deux façons :

| Chemin                                                            | Utilisé par                               | LLM appelé quand aucun passage n'est assez proche ?                                                                                                              |
| ----------------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `answer_question(question, retriever, llm)` (`rag/qa.py`)         | Tests, démonstration du RAG seul          | **Non** : réponse « Je ne sais pas » directe                                                                                                                     |
| Outil `search_university_docs` du `CampusAgent` (`core/agent.py`) | Le chat de l'application (agent de Mouad) | **Oui** : l'outil renvoie `found: false` et le prompt `agent-v1` impose « Je ne sais pas : cette information ne figure pas dans les documents de l'université. » |

### Flux dans le chat

```mermaid
sequenceDiagram
    participant UI as Streamlit (Brahim)
    participant A as CampusAgent (Mouad)
    participant L as LLM Groq
    participant R as Retriever (Badr)

    UI->>A: run_agent(user, message)
    A->>L: chat(messages, outils du rôle)
    L-->>A: appel de search_university_docs(query, category, k)
    A->>R: get_retriever().retrieve(query, k, category)
    R-->>A: passages au-dessus du seuil, ou liste vide
    A->>L: résultat de l'outil (passages numérotés)
    L-->>A: réponse avec [1] [2], ou « Je ne sais pas »
    A-->>UI: answer, sources, tool_calls, error
```

### L'outil `search_university_docs`

| Élément         | Valeur                                                                                                                                         |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Arguments       | `query` (obligatoire), `category` (`regulations`, `courses`, `calendar`, `procedures`), `k` (limité entre 1 et 10, défaut `RAG_TOP_K` = 5)     |
| Rôles autorisés | Étudiant, enseignant et scolarité (les documents sont publics dans l'université)                                                               |
| Appel au RAG    | `get_retriever().retrieve(query, k=k, category=category)`                                                                                      |
| Retour          | `{"found": true, "passages": [{"index", "source", "section", "page", "score", "text"}]}` ou `{"found": false, "message": ..., "passages": []}` |
| Sécurité        | Les balises `<contexte>` sont retirées du texte des passages avant de les donner au LLM                                                        |

### Sources renvoyées à l'interface

`run_agent` retourne `{"answer", "sources", "tool_calls", "error"}`. Chaque source a la forme `{"index", "source", "section", "page", "score", "excerpt"}` (extrait de 220 caractères au maximum, comme `rag.qa.Source`). Les numéros `[n]` sont cumulés sur toute la conversation d'un tour (plusieurs recherches possibles). Si la réponse cite des numéros, seules ces sources sont renvoyées ; sinon, toutes les sources récupérées.

### Configuration partagée

`config.py` (Mouad) centralise `EMBEDDING_MODEL`, `RAG_MIN_SCORE` et `RAG_TOP_K`, lus dans `.env`. Le seuil lui-même est lu par `rag/retriever.py` directement dans l'environnement : sans `.env`, la valeur effective est `0.80` et non `0.845` (voir la section 3).

## 6. Garde-fous contre les réponses inventées

1. **Seuil de similarité** : aucun passage au-dessus de `RAG_MIN_SCORE` → réponse « Je ne sais pas » **sans appeler le LLM** (chemin `answer_question`). Dans l'agent, l'outil renvoie `found: false` et la règle 2 du prompt `agent-v1` impose la même réponse.
2. **Prompt** (`SYSTEM_PROMPT`, version `rag-v1`, et `agent-v1` côté agent) : réponse uniquement à partir des extraits, citations `[n]` obligatoires, aucun chiffre ni règle inventés, extraits traités comme des données et jamais comme des ordres.
3. **Sources construites par le code**, à partir des numéros `[n]` écrits par le LLM. Un numéro inexistant est ignoré, le LLM ne peut pas inventer un nom de fichier.
4. **Injection** : les balises `<contexte>` sont retirées des extraits et de la question.

## 7. Qualité mesurée

| Mesure                                         | Résultat                   |
| ---------------------------------------------- | -------------------------- |
| Recherche sur 12 questions du corpus           | hit@1 = 83 %, hit@3 = 92 % |
| Scores des questions du corpus                 | 0.859 à 0.899              |
| Scores des questions hors sujet (10)           | 0.745 à 0.833              |
| Scores des questions proches mais absentes (6) | 0.816 à 0.871              |

Le seuil `0.845` refuse toutes les questions clairement hors sujet. Les questions proches mais absentes (cantine, bourse, master) peuvent le dépasser : c'est le prompt du LLM qui doit alors refuser.

## 8. Commandes

| Commande                              | Effet                                                                                                  |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `pytest`                              | Tous les tests (RAG, sécurité, outils, agent) : 67 tests rapides. Le test `slow` charge le vrai modèle |
| `pytest -m "not slow"`                | Tous les tests sauf celui qui charge le vrai modèle                                                    |
| `pytest -m slow -v`                   | Test avec le vrai modèle d'embedding                                                                   |
| `python -m rag.chunking --show`       | Affiche les chunks                                                                                     |
| `python -m rag.vectorstore --rebuild` | Reconstruit l'index FAISS                                                                              |
| `python -m rag.retriever --calibrate` | Calibre le seuil sur `calibration_questions.json`                                                      |

## 9. Limites et suite

- **À vérifier avec le vrai LLM Groq** (`core/llm.py` est maintenant disponible), en passant par l'agent (`run_agent`) puisque c'est le chemin utilisé par l'application : les questions proches mais absentes (cantine, bourse, master) doivent être refusées.
- **Deux chemins de réponse** : `answer_question` (`rag/qa.py`) et l'outil `search_university_docs` de l'agent (`core/agent.py`). Seul le second est utilisé par le chat. Les deux construisent les sources à partir des `[n]` avec une logique proche ; à garder cohérentes (ou à unifier) avant l'évaluation T15.
- **Seuil à recalibrer** si on ajoute des documents ou si on change de modèle.
- **Évaluation (T15)** : P@k et MRR sur 20 questions annotées par passage (et non par fichier, car les syllabus répètent des règles du régime d'évaluation).
- **MLflow (T15)** : `Answer` expose déjà `retrieval_ms`, `generation_ms` et `best_score`.
- **Bonus** : recherche hybride BM25 plus vecteurs, ou reranking.
- PDF scannés non supportés (pas d'OCR).
