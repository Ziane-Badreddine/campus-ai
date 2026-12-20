# Campus AI — Project Hub (Sujet 4)

> **Document de travail — à valider en équipe**
Sujet 4 · Équipe de 3 membres · Les responsables sont désignés Membre 1, 2 et 3 en attendant vos noms. Le planning est une proposition relative (J1, J2…), pas des dates déjà confirmées.
> 

## 1. Présentation du projet

**Campus AI – Université Horizon** est un assistant intelligent destiné aux étudiants, enseignants et agents de scolarité. Il doit répondre aux questions à partir des documents universitaires, exécuter des actions métier autorisées et proposer des fonctionnalités de génération IA.

### Objectifs

- Répondre aux questions sur les règlements, syllabus, calendrier et procédures avec des sources.
- Fournir un assistant conversationnel qui utilise des outils métier.
- Protéger les données selon le rôle : étudiant, enseignant, scolarité.
- Générer des quiz structurés en JSON à partir des cours.
- Proposer la génération d'affiches avec Stable Diffusion, comme fonctionnalité complémentaire.
- Mesurer et tester la qualité des réponses et du système.

### Périmètre fonctionnel

| Domaine | Fonctionnalités |
| --- | --- |
| Utilisateurs | Connexion, rôles et permissions |
| RAG | Recherche dans les PDF et réponses avec références |
| Agent | Compréhension de la demande et choix d'outils |
| Outils métier | Consultation des notes, demande d'attestation, réservation de salle, annonces |
| Génération | Quiz JSON, affiches IA |
| Qualité | Tests, métriques RAG, suivi MLflow |

## 2. Stack technologique proposée

| Couche | Technologie | Rôle |
| --- | --- | --- |
| Langage | Python 3.11 | Langage principal |
| Interface | Streamlit | Application web |
| LLM | Groq API | Génération et tool calling |
| Validation | Pydantic | Validation des entrées/sorties et JSON |
| Extraction | PyMuPDF | Lecture des PDF |
| Embeddings | Sentence Transformers | Vectorisation des passages |
| Recherche vectorielle | FAISS | Recherche sémantique |
| Base métier | SQLite + SQLAlchemy | Utilisateurs, notes, salles, annonces |
| Sécurité | bcrypt + RBAC | Authentification et autorisations |
| Évaluation | MLflow + pytest | Suivi des expériences et tests |
| Génération d'images | Stable Diffusion / Diffusers | Affiches IA (option complémentaire) |
| Versioning | Git + GitHub | Collaboration et historique |

**Décision à confirmer :** Groq est le fournisseur LLM initial. Garder un module `core/llm.py` pour pouvoir remplacer le fournisseur plus tard. FAISS reste le moteur vectoriel conformément au socle du projet.

## 3. Architecture globale

### Vue d'ensemble

```jsx
UTILISATEURS
  Étudiant | Enseignant | Scolarité
          |
          v
STREAMLIT — Interface (login, chat, dashboard, quiz)
          |
          v
AUTHENTIFICATION + RBAC
          |
          v
CAMPUS AI AGENT — orchestration / prompts / tool calling
     |             |                 |
     v             v                 v
    RAG        OUTILS MÉTIER       GÉNÉRATEURS
     |             |                 |
     v             v                 +--> Quiz JSON + Pydantic
Documents PDF   SQLite              +--> Stable Diffusion
     |          - notes
PyMuPDF         - attestations
     |          - salles
Chunking        - annonces
     |
Embeddings
     |
FAISS
     |
Passages pertinents + sources
     |
LLM --> Réponse contextualisée

MLflow + pytest : évaluation, traçage et tests transversaux
```

### Architecture en couches

1. **Presentation** : pages Streamlit, composants UI, chat et tableaux de bord.
2. **Application** : agent, orchestration, gestion des conversations et prompts.
3. **AI services** : LLM, ingestion RAG, embeddings, retriever et générateurs.
4. **Business logic** : services notes, attestations, salles et annonces.
5. **Security** : authentification, rôles et vérification des permissions.
6. **Data** : SQLite, documents sources et index FAISS.
7. **Evaluation** : MLflow, tests et métriques.

### Règle de sécurité essentielle

Les permissions doivent être vérifiées dans le backend de chaque outil métier, pas seulement dans le prompt du LLM. Un étudiant ne doit pouvoir consulter que ses propres notes. Toute action sensible doit vérifier l'identité, le rôle et la propriété de la ressource.

## 4. Structure du dépôt GitHub

```
campus-ai/
├── app.py
├── config.py
├── requirements.txt
├── environment.yml
├── .env.example
├── .gitignore
├── README.md
├── frontend/
│   ├── login.py
│   ├── chat.py
│   ├── dashboard.py
│   └── components/
├── core/
│   ├── agent.py
│   ├── llm.py
│   ├── prompts.py
│   └── conversation.py
├── rag/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retriever.py
│   └── vectorstore.py
├── tools/
│   ├── grades.py
│   ├── certificates.py
│   ├── rooms.py
│   └── announcements.py
├── security/
│   ├── authentication.py
│   └── permissions.py
├── generators/
│   ├── quiz_generator.py
│   └── poster_generator.py
├── database/
│   ├── connection.py
│   ├── models.py
│   └── seed.py
├── documents/
│   ├── regulations/
│   ├── courses/
│   ├── calendar/
│   └── procedures/
├── evaluation/
│   ├── dataset.json
│   └── metrics.py
└── tests/
```

## 5. Installation de l'environnement — Windows / PowerShell

### Prérequis

- Miniconda ou Anaconda installé.
- Git installé.
- Python géré par Conda (version 3.11).
- Clé API Groq disponible pour le membre qui configure l'intégration.

### Étapes de création

```powershell
mkdir campus-ai
cd campus-ai
git init

conda create -n campus-ai python=3.11 pip -y
conda activate campus-ai
python --version
```

La version attendue est Python 3.11.x.

### Fichier environment.yml

```yaml
name: campus-ai
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - pip
```

### Fichier requirements.txt

```
streamlit
groq
python-dotenv
pydantic
sentence-transformers
faiss-cpu
pymupdf
numpy
pandas
bcrypt
sqlalchemy
mlflow
pytest
```

Installer les bibliothèques :

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Variables d'environnement — .env

```
LLM_PROVIDER=groq
GROQ_API_KEY=replace_with_your_key
DATABASE_URL=sqlite:///campus.db
EMBEDDING_MODEL=intfloat/multilingual-e5-small
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Ne jamais committer le fichier `.env`. Ajouter `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `*.db`, `mlruns/` et `faiss_index/` dans `.gitignore`.

### Vérification rapide

```powershell
python -c "import streamlit, groq, faiss, sentence_transformers, mlflow; print('Campus AI READY')"
```

### Lancer l'application et MLflow

```powershell
streamlit run app.py
```

Dans un second terminal :

```powershell
conda activate campus-ai
mlflow server --host 127.0.0.1 --port 5000
```

Application : http://localhost:8501
MLflow : http://127.0.0.1:5000

### Synchroniser l'environnement entre les 3 membres

Chaque membre clone le dépôt, puis exécute :

```powershell
git clone <URL_DU_DEPOT>
cd campus-ai
conda env create -f environment.yml
conda activate campus-ai
pip install -r requirements.txt
```

Conserver `environment.yml` et `requirements.txt` comme fichiers de référence versionnés. Ne pas les remplacer automatiquement par `conda env export --from-history` : cette commande peut omettre les packages installés avec pip. Pour figer les versions exactes plus tard, produire un lock/fichier de versions contrôlé après validation de l'environnement sur les trois machines.

## 6. Répartition du travail — équipe de 3

| Responsable provisoire | Domaine | Tâches principales | Livrables |
| --- | --- | --- | --- |
| Membre 1 | RAG / IA documentaire | Corpus de documents, extraction PDF, chunking, embeddings, FAISS, retrieval, réponses sourcées, métriques | Pipeline RAG testé |
| Membre 2 | Backend / Agent / Sécurité | LLM Groq, agent et tool calling, SQLite, 4 outils métier, authentification, RBAC | Agent et services métier |
| Membre 3 | Frontend / Génération / Intégration | Interface Streamlit, chat, dashboards, quiz JSON, intégration image en complément, intégration globale et tests UI | Application intégrée |

**Travail collectif :** définir les interfaces entre modules, relire les Pull Requests, tester les permissions et préparer la démonstration. Les noms réels des membres et les responsables finaux restent à compléter.

## 7. Backlog des tâches

| ID | Tâche | Responsable | Priorité | Dépendance |
| --- | --- | --- | --- | --- |
| T01 | Créer dépôt GitHub, branches et règles de PR | Tous | Haute | — |
| T02 | Valider architecture, stack et interfaces de modules | Tous | Haute | — |
| T03 | Préparer corpus universitaire et documents de test | Membre 1 | Haute | T02 |
| T04 | Implémenter ingestion PDF et chunking | Membre 1 | Haute | T03 |
| T05 | Générer embeddings et construire index FAISS | Membre 1 | Haute | T04 |
| T06 | Implémenter recherche et réponses avec sources | Membre 1 | Haute | T05 |
| T07 | Créer schéma SQLite et données de démonstration | Membre 2 | Haute | T02 |
| T08 | Implémenter authentification et RBAC | Membre 2 | Haute | T07 |
| T09 | Intégrer Groq et l'agent | Membre 2 | Haute | T02 |
| T10 | Implémenter outils notes, attestations, salles, annonces | Membre 2 | Haute | T07, T08, T09 |
| T11 | Créer interface Streamlit et navigation par rôle | Membre 3 | Haute | T02, T08 |
| T12 | Intégrer chat, RAG et agent dans l'interface | Tous | Haute | T06, T09, T11 |
| T13 | Générer quiz JSON et valider avec Pydantic | Membre 3 | Moyenne | T09 |
| T14 | Ajouter génération d'affiches IA si le temps le permet | Membre 3 | Basse | T12 |
| T15 | Ajouter tests, métriques et suivi MLflow | Tous | Haute | T06, T10, T12 |
| T16 | Préparer README, rapport et démonstration | Tous | Haute | T15 |

Les responsables sont des propositions basées sur les rôles, à confirmer ensemble.

## 8. Timeline proposée

Planning relatif à partir du lancement du projet. Ajuster selon la date limite officielle.

| Période | Objectif | Résultat attendu |
| --- | --- | --- |
| J1–J2 | Setup, GitHub, architecture, corpus et schéma DB | Environnement reproductible et contrats de modules |
| J3–J5 | Développer RAG, LLM et premières pages Streamlit | Première démonstration de questions/réponses documentaires |
| J6–J8 | Agent, 4 outils métier, authentification et RBAC | Parcours métier fonctionnels et sécurisés |
| J9 | Quiz JSON, intégration et tests transversaux | Fonctionnalités intégrées |
| J10 | MLflow, évaluation, corrections, README et démo | Version candidate à livrer |

### Jalons

- **M1 — Setup validé :** les trois membres lancent le projet localement.
- **M2 — Démo RAG :** une question reçoit une réponse appuyée par les bons passages.
- **M3 — Démo agent :** l'agent appelle les outils métier appropriés.
- **M4 — Sécurité validée :** les tests prouvent qu'un rôle ne peut pas effectuer une action interdite.
- **M5 — Livraison :** tests, documentation et scénario de démonstration prêts.

## 9. Definition of Done — critères de validation

- [ ]  L'application démarre sur les machines des trois membres.
- [ ]  Les documents du corpus sont indexés et retrouvables.
- [ ]  Les réponses RAG affichent leurs sources et évitent d'inventer quand le contexte manque.
- [ ]  Les quatre outils métier sont accessibles via l'agent.
- [ ]  Les permissions sont contrôlées côté backend et couvertes par des tests.
- [ ]  Les notes d'un étudiant ne sont visibles que par la personne autorisée.
- [ ]  Le générateur produit un JSON valide conforme au schéma Pydantic.
- [ ]  MLflow enregistre les expériences ou métriques prévues.
- [ ]  Le README décrit l'installation, les variables d'environnement et le lancement.
- [ ]  Une démonstration de bout en bout est répétée par l'équipe.

## 10. Git workflow et conventions

Branches proposées :

- `main` : version stable.
- `develop` : intégration.
- `feature/rag` : pipeline documentaire.
- `feature/agent-tools` : agent et outils.
- `feature/frontend` : interface et intégration.

Workflow :

1. Créer une branche depuis `develop`.
2. Faire des commits courts et descriptifs.
3. Ouvrir une Pull Request vers `develop`.
4. Faire relire et tester par au moins un autre membre.
5. Fusionner après validation.
6. Garder `main` stable.

Conventions de commits : `feat:`, `fix:`, `docs:`, `test:`, `chore:`.

## 11. Première réunion d'équipe — agenda proposé

Durée suggérée : 30 à 45 minutes. Date et participants à définir par l'équipe.

1. Confirmer le périmètre du sujet et les contraintes de l'enseignant.
2. Valider la stack et l'architecture.
3. Confirmer les trois responsables et les remplaçants/reviewers.
4. Valider les quatre outils métier et leurs règles d'accès.
5. Confirmer le planning relatif et les disponibilités.
6. Créer le dépôt GitHub, partager l'environnement Conda et lancer le squelette.
7. Lister les décisions ouvertes et les blocages.

### Notes et décisions à remplir

- Décisions validées :
- Décisions à prendre :
- Blocages :
- Actions, responsable et échéance :

## 12. Risques et décisions ouvertes

| Sujet | Risque / question | Action proposée |
| --- | --- | --- |
| Taille de l'équipe | Le cahier des charges peut imposer 4 à 5 personnes | Confirmer avec l'enseignant que l'équipe de 3 est autorisée |
| Corpus | Documents universitaires réels ou fictifs ? | Définir le corpus et les sources autorisées |
| LLM | Quotas et disponibilité de l'API | Garder une couche fournisseur interchangeable |
| Matériel | Stable Diffusion peut être lourd localement | Le traiter comme bonus ou utiliser une solution distante autorisée |
| Sécurité | Fuite de notes ou accès inter-rôles | Tests négatifs systématiques sur chaque outil |
| Planning | Durée réelle et date de remise non précisées | Remplacer J1–J10 par les dates officielles dès confirmation |

## 13. Ressources utiles

- Streamlit documentation
- Groq documentation
- Sentence Transformers
- FAISS
- Pydantic
- MLflow
- Conda environments

---

**Prochaine action :** confirmer la composition de l'équipe et les responsabilités, puis créer le dépôt GitHub et faire réussir le setup Conda sur les trois postes.