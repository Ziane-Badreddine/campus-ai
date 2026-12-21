# Syllabus — INF601 Intelligence artificielle générative et modèles de langue

**Référence :** SYL-INF601 · **Semestre :** S6 · **Année :** 2026-2027

## Informations générales

- **Responsable :** Pr. Youssef Alaoui (y.alaoui@horizon.example)
- **Permanence :** lundi de 15h à 17h, bureau C305
- **Crédits :** 5 ECTS
- **Volume horaire :** 54 h (CM 20 h, TD 8 h, TP 26 h)
- **Prérequis :** INF101, MAT301 (Probabilités et statistiques), bases de Python
- **Langue :** français, supports en anglais

## Objectifs

L'étudiant sait intégrer un modèle de langue (LLM) dans une application, construire un pipeline RAG avec des réponses sourcées, concevoir un agent qui utilise des outils métier, et évaluer et sécuriser le système.

## Programme

1. Fondements : architecture Transformer, tokenisation, embeddings.
2. Utilisation d'un LLM par API : paramètres (température), prompts système, sorties structurées JSON avec validation Pydantic.
3. RAG : découpage en chunks, embeddings, index vectoriel FAISS, réponses avec citation des sources, refus de répondre hors contexte.
4. Agents : appel d'outils (tool calling), boucle d'agent, introduction au protocole MCP.
5. Évaluation de la recherche (précision@k, MRR) et de la réponse ; suivi des expériences avec MLflow.
6. Sécurité : contrôle d'accès côté outils, injection de prompt, protection des données sensibles.
7. Modèles de diffusion : principe de Stable Diffusion et génération d'images.

## Évaluation (pondération particulière)

Le module suit une pondération spécifique approuvée par le conseil de département : projet intégrateur 50 %, TP 20 %, examen final 30 %.

- **Projet intégrateur « Enterprise AI Challenge 2026/2027 »** : durée de 2 semaines, par équipes, avec dépôt Git, rapport de 8 à 12 pages et soutenance de 20 minutes (10 min de présentation, 5 min de démonstration, 5 min de questions).
- TP : TP notés sur le RAG et le tool calling.
- Examen final : épreuve écrite d'1h30 prévue le 10 juin 2027 à 14h (date provisoire, planning définitif publié le 17 mai 2027).

Conformément à REG-04, l'usage de l'IA générative est autorisé pour le projet s'il est déclaré dans une annexe « Usage de l'IA ». Il est interdit pendant l'examen final.

## Bibliographie

- Jurafsky, Martin, *Speech and Language Processing*.
- Documentation de Sentence Transformers, FAISS, Pydantic et MLflow.
