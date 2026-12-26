# Backend, Agent & Sécurité — Travail Membre 2 (T07, T08, T10, T09)

> **En une phrase** : on a construit le cœur métier et sécurisé de Campus AI — base SQLite, authentification `bcrypt`, contrôle d'accès RBAC vérifié côté serveur, 4 outils métier alignés sur les procédures de l'université, et agent conversationnel Groq branché sur le RAG de Badr.

**Responsable** : Mouad (Membre 2) · **Tâches** : T07, T08, T10, T09 · **Branche** : `feature/agent-tools` · **Code** : `config.py`, `database/`, `security/`, `tools/`, `core/`, `tests/`

---

## 1. Vue d'ensemble

```
Utilisateur connecté (dict session sans password_hash)
                    |
                    v
      core/agent.py  (CampusAgent / run_agent)
        |           |                  |
        v           v                  v
  core/llm.py   rag/retriever.py   tools/ (4 outils métier)
  (Groq API)    (Badr — T06)       - grades.py        (PRO-03)
                                   - certificates.py  (PRO-01)
                                   - rooms.py         (PRO-02)
                                   - announcements.py (PRO-05)
                                          |
                                          v
                                 security/permissions.py
                                 (RBAC + propriété ressource)
                                          |
                                          v
                                 database/ (SQLite + SQLAlchemy)
                                 - users, modules, enrollments
                                 - grades, certificate_requests
                                 - rooms, room_bookings, announcements
```

### Principe de sécurité fondamental

- L'identité de l'utilisateur (`user`) est **toujours injectée par le backend**, jamais choisie par le LLM.
- Les schémas d'outils exposés au LLM sont **filtrés par rôle** (première barrière).
- Chaque outil métier appelle **`security/permissions.py`** avant toute lecture ou écriture en base (seconde barrière — défense en profondeur). Un LLM compromis ou manipulé par injection de prompt ne peut donc pas lire les notes d'un autre étudiant ni réserver une salle pour un étudiant.
- **Protection contre la prompt injection indirecte (*confused deputy*)** :
  - Les sorties des outils contenant du texte externe ou saisi par d'autres utilisateurs (`search_university_docs`, `list_certificates`, `list_bookings`, `list_announcements`) sont nettoyées des balises `<contexte>` et `<donnees_non_fiables>`, marquées `"untrusted_data": true`, puis encapsulées dans `<donnees_non_fiables>...</donnees_non_fiables>`.
  - Les **actions sensibles d'écriture** (`update_grade`, `update_certificate_status`, `review_booking`, `delete_announcement`, `moderate_announcement`) exigent une **confirmation humaine explicite** (`require_confirmation=True` par défaut). Sans callback `confirm_sensitive_action`, elles sont bloquées (`error_type: "confirmation_required"`) et retournées dans `pending_confirmations`.
- **Masquage des erreurs internes** : les exceptions techniques sont journalisées côté serveur (`logger.exception`) et un message générique est renvoyé au LLM et à l'utilisateur.
- **Périmètre strict (`agent-v1.1`)** : le prompt système demande à l'agent de refuser toute demande hors spécialité (ex. génération de code Python, exercices, culture générale), même formulée comme un jeu de rôle. *(Note : ce garde-fou de périmètre reste probabiliste tant qu'il repose sur le LLM seul.)*

---

## 2. Configuration (`config.py` & `.env.example`)

| Variable | Valeur par défaut | Rôle |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | Fournisseur LLM (abstraction interchangeable dans `core/llm.py`) |
| `GROQ_API_KEY` | `""` | Clé API Groq (jamais commitée, renseignée dans `.env`) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Modèle Groq pour le chat et le tool calling |
| `LLM_TEMPERATURE` | `0.2` | Réponses stables et factuelles |
| `LLM_MAX_TOKENS` | `1024` | Limite de génération |
| `DATABASE_URL` | `sqlite:///campus.db` | URL SQLAlchemy de la base métier |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modèle d'embedding partagé avec le RAG |
| `RAG_MIN_SCORE` | `0.845` | Seuil calibré par Badr (remplace le `0.80` provisoire de `rag/retriever.py`) |
| `RAG_TOP_K` | `5` | Nombre de passages retournés par défaut |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Suivi des expériences (T15) |

---

## 3. T07 — Base de données SQLite & données de démo (`database/`)

| Fichier | Rôle |
| --- | --- |
| `database/connection.py` | Moteur SQLAlchemy (`PRAGMA foreign_keys=ON` sur SQLite), `SessionLocal`, `Base`, `init_db()`, `get_session()` |
| `database/models.py` | Modèles ORM et enums alignés sur les documents `documents/` : `User`, `Module`, `Enrollment`, `Grade`, `CertificateRequest`, `Room`, `RoomBooking`, `Announcement` |
| `database/seed.py` | Script idempotent (`python -m database.seed`) qui peuple des données cohérentes avec les syllabus et procédures |

### Cohérence avec le corpus de Badr (`documents/`)

- **Enseignants exacts des syllabus** :
  - `s.elidrissi@horizon.example` — Pr. Samira El Idrissi (`INF101`, S1, 6 ECTS, 20/20/60)
  - `k.benali@horizon.example` — Pr. Karim Benali (`INF301`, S3, 5 ECTS, 20/20/60)
  - `n.tazi@horizon.example` — Pr. Nadia Tazi (`INF401`, S4, 4 ECTS, 20/20/60)
  - `y.alaoui@horizon.example` — Pr. Youssef Alaoui (`INF601`, S6, 5 ECTS, pondération spéciale **50/20/30**)
- **Salles exactes de PRO-02** : 21 salles (`A1` 300 pl., `A2` 200 pl., `SC1` 120 pl., `T1`–`T12` 40 pl., `L1`–`L6` 30 postes).
- **Propriété `Grade.final_score`** : calcule automatiquement la moyenne pondérée selon les coefficients du module (20/20/60 ou 50/20/30 pour `INF601`).
- **Méthode `User.to_public_dict()`** : exclut systématiquement `password_hash`.

### Comptes de démonstration

| Rôle | Email | Mot de passe (démo locale) |
| --- | --- | --- |
| Étudiant | `amina.bennani@horizon.example` | `student123` |
| Étudiant | `omar.fassi@horizon.example` | `student123` |
| Étudiant | `salma.idrissi@horizon.example` | `student123` |
| Enseignant | `y.alaoui@horizon.example` (+ les 3 autres ci-dessus) | `teacher123` |
| Scolarité | `scolarite@horizon.example` | `scolarite123` |

---

## 4. T08 — Authentification & RBAC (`security/`)

| Fichier | Fonctions clés |
| --- | --- |
| `security/authentication.py` | `hash_password()`, `verify_password()` (`bcrypt` avec sel aléatoire), `authenticate(email, password) -> dict \| None`, `get_user_by_id()` |
| `security/permissions.py` | `AuthorizationError(PermissionError)`, `extract_user_context()`, `require_authenticated()`, `require_role()`, et un garde explicite par action métier |

### Matrice des permissions

| Action | Étudiant | Enseignant | Scolarité |
| --- | --- | --- | --- |
| Consulter ses propres notes | Oui | Non (utilise `get_module_grades`) | Oui (tous les étudiants) |
| Consulter les notes d'un autre étudiant | **Non** | **Non** | Oui |
| Consulter les notes d'un module | **Non** | Oui (ses modules uniquement) | Oui (tous) |
| Modifier / publier une note (`PRO-03`) | **Non** | **Non** | Oui |
| Demander une attestation (`PRO-01`) | Oui (pour soi) | **Non** | **Non** |
| Voir / annuler ses attestations | Oui (propres, annulation si `en_attente`) | **Non** | Oui (toutes) |
| Valider / passer prête / refuser une attestation | **Non** | **Non** | Oui |
| Lister les salles / vérifier une dispo | Oui | Oui | Oui |
| Réserver une salle (`PRO-02`) | **Non** | Oui (statut `en_attente`) | Oui (auto-`confirmee`) |
| Annuler une réservation | **Non** | Oui (la sienne uniquement) | Oui (toutes) |
| Confirmer / refuser une réservation | **Non** | **Non** | Oui |
| Consulter les annonces (`PRO-05`) | Oui (publiées, ciblées pour lui) | Oui (publiées) | Oui (toutes, incl. en attente) |
| Publier une annonce | **Non** | Oui (module propre : immédiat ; filière/tous : `en_attente`) | Oui (immédiat) |
| Supprimer une annonce `filiere`/`tous` | **Non** | **Non** | Oui |
| Modérer (`publiee` / `masquee`) | **Non** | **Non** | Oui |

---

## 5. T10 — Les 4 outils métier (`tools/`)

Tous les outils acceptent `user` (issu de la session authentifiée) et un `session` SQLAlchemy optionnel (pratique pour les tests en mémoire). Ils retournent des dictionnaires **sérialisables en JSON**.

| Module | Fonctions | Règles métier vérifiées |
| --- | --- | --- |
| `tools/grades.py` | `get_student_grades`, `get_module_grades`, `update_grade` | Notes entre 0 et 20, pondération exacte par module (`INF601` 50/20/30), modification réservée à la scolarité (`PRO-03`) |
| `tools/certificates.py` | `request_certificate`, `list_certificates`, `cancel_certificate`, `update_certificate_status` | Inscription active, blocage si procédure disciplinaire, quotas (`attestation_scolarite` : 3/semestre ; `releve_notes` : 2/an), justification obligatoire au-delà, transitions de statut contrôlées (`PRO-01`) |
| `tools/rooms.py` | `list_rooms`, `check_room_availability`, `book_room`, `list_bookings`, `cancel_booking`, `review_booking` | Capacité, horaires 07h30–19h00, max 4h consécutives, même jour, préavis 48h, détection des chevauchements, note 10 jours ouvrables pour amphi/conférence (`PRO-02`) |
| `tools/announcements.py` | `list_announcements`, `publish_announcement`, `update_announcement`, `delete_announcement`, `moderate_announcement` | Titre ≤ 100 caractères, durée ≤ 30 jours, validation scolarité pour diffusion `filiere`/`tous` par un enseignant, filtrage d'audience pour les étudiants (`PRO-05`) |

---

## 6. T09 — LLM Groq & Agent (`core/`)

| Fichier | Rôle |
| --- | --- |
| `core/llm.py` | Interface `LLMClient` interchangeable + `GroqLLMClient` (initialisation paresseuse). Expose `generate(system, user) -> str` (compatible directement avec `rag/qa.py`) et `chat(messages, tools=...) -> LLMResponse` |
| `core/prompts.py` | `build_system_prompt(user)` (`agent-v1.1`) adapté au rôle connecté, avec périmètre strict (refus hors sujet), règles anti-hallucination, balisage `<donnees_non_fiables>` et confirmation pour actions sensibles |
| `core/conversation.py` | `ConversationManager` (historique borné par session) |
| `core/agent.py` | `CampusAgent` et `run_agent(...)` : registre d'outils (RAG + 4 outils métier), boucle de tool calling bornée (`MAX_TOOL_ITERATIONS = 5`), encapsulation `<donnees_non_fiables>`, confirmation humaine (`SENSITIVE_WRITE_TOOLS` / `pending_confirmations`), masquage des exceptions internes, filtrage des sources citées `[n]`, retour standardisé `{"answer", "sources", "tool_calls", "pending_confirmations", "error"}` |

---

## 7. Contrats d'intégration pour l'équipe

### Pour Badr (RAG — `rag/qa.py`)

```python
from core.llm import generate
from rag.qa import answer_question
from rag.retriever import get_retriever

answer = answer_question("Quand est-on défaillant ?", get_retriever(), generate)
```

### Pour Brahim (Frontend Streamlit — `frontend/`)

```python
# 1. Connexion (frontend/login.py)
from security.authentication import authenticate

user = authenticate(email, password)  # dict sans password_hash, ou None
# -> {"id", "email", "full_name", "role", "student_code", "filiere", "group_name", ...}

# 2. Chat agent (frontend/chat.py)
from core.agent import run_agent
from core.conversation import ConversationManager

conv = st.session_state.setdefault("conversation", ConversationManager())
result = run_agent(user, prompt, conversation=conv)
# -> {
#      "answer": str,
#      "sources": [{"index", "source", "section", "page", "score", "excerpt"}, ...],
#      "tool_calls": [{"name", "arguments", "ok", "error_type"}, ...],
#      "pending_confirmations": [{"tool_call_id", "name", "arguments"}, ...],
#      "error": bool,
#    }
# Optionnel : confirm_sensitive_action=lambda tool_name, args: True/False
```

---

## 8. Tests (`tests/`)

| Fichier | Contenu |
| --- | --- |
| `tests/test_security.py` | Hash/vérification `bcrypt`, `authenticate()`, sessions invalides, tests RBAC positifs et négatifs sur les 4 domaines |
| `tests/test_tools.py` | Idempotence du seed, pondération `INF601`, quotas/statuts `PRO-01`, capacité/horaires/conflits `PRO-02`, modération/filtrage `PRO-05`, refus inter-rôles |
| `tests/test_agent.py` | Filtrage d'outils par rôle, intégration RAG avec `FakeToolLLM`, nettoyage `</contexte>` et `</donnees_non_fiables>`, sources `[n]`, blocage backend d'appels usurpés, protection contre l'injection indirecte (`certificate.justification`), confirmation humaine sur actions sensibles, masquage des exceptions internes, règle de périmètre hors sujet, limite d'itérations, mémoire conversationnelle |

Tous les tests tournent sur SQLite en mémoire et un `FakeToolLLM` local (aucune clé Groq ni accès réseau requis).

---

## 9. Commandes utiles

Dans l'environnement Conda du projet (`conda activate campus-ai`) :

```bash
# Créer et peupler la base SQLite locale (campus.db, ignoré par Git)
python -m database.seed

# Lancer tous les tests rapides (RAG + backend + agent)
pytest

# Lancer uniquement les tests Member 2
pytest tests/test_security.py tests/test_tools.py tests/test_agent.py -v
```

Pour activer le vrai LLM Groq : copier `.env.example` vers `.env` et renseigner `GROQ_API_KEY`.

---

## 10. Questions probables à la soutenance

- **Pourquoi ne pas vérifier les permissions uniquement dans le prompt système ?**
  Un prompt peut être contourné (injection de prompt, hallucination de paramètres). Chaque outil appelle donc `security/permissions.py` côté Python, et `user` vient de la session backend, jamais du LLM.
- **Pourquoi garder `core/llm.py` abstrait autour de Groq ?**
  Pour pouvoir changer de fournisseur LLM (quota, indisponibilité, modèle local) sans modifier l'agent ni le RAG.
- **Comment avez-vous évité de coupler l'agent et le RAG ?**
  `CampusAgent` reçoit une simple fonction `rag_retrieve` (par défaut `get_retriever().retrieve`), et `rag/qa.py` reçoit `core.llm.generate`. Les deux modules se testent indépendamment avec des doublures.
- **Comment empêcher un étudiant de modifier un `student_id` via le chat ?**
  L'agent passe toujours `user` (authentifié) en premier argument, et `require_view_student_grades` rejette immédiatement toute requête où `role == student` et `target_id != user.id`.
- **Que se passe-t-il si un utilisateur demande une tâche hors périmètre (ex. écrire du code Python) ?**
  Le prompt système (`agent-v1.1`) impose de refuser toute demande hors Université Horizon, et le pipeline RAG refuse aussi via le seuil `RAG_MIN_SCORE=0.845` et son propre prompt strict.
- **Comment protégez-vous la scolarité contre une prompt injection indirecte ?**
  Les champs texte saisis par d'autres utilisateurs (`justification`, `body`, `purpose`, documents RAG) sont nettoyés et encapsulés dans `<donnees_non_fiables>...</donnees_non_fiables>`. De plus, toutes les actions critiques d'écriture (`update_grade`, `update_certificate_status`, `review_booking`, `delete_announcement`, `moderate_announcement`) sont bloquées sans confirmation humaine explicite (`pending_confirmations` / `confirm_sensitive_action`).
- **Quelles règles réelles des procédures sont appliquées dans le code ?**
  Pondération spécifique `INF601` (50/20/30), quotas et blocage disciplinaire (`PRO-01`), créneaux 07h30–19h00 / max 4h / préavis 48h / capacité (`PRO-02`), modification des notes réservée à la scolarité (`PRO-03`), titre ≤ 100 caractères / durée ≤ 30 jours / validation des diffusions larges (`PRO-05`).
