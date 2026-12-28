"""Page « Quiz » : génération, réponses, correction et export."""

from __future__ import annotations

import streamlit as st

from generators.quiz_generator import generate_quiz
from rag.ingestion import load_documents


def render(user: dict) -> None:
    st.title("Quiz")
    st.caption("Choisissez un cours et personnalisez votre quiz.")
    st.divider()

    courses = {d.source: d.title for d in load_documents() if d.category == "courses"}
    with st.container(border=True):
        course_column, options_column = st.columns([1.6, 1])
        with course_column:
            source = st.selectbox("Cours", list(courses), format_func=courses.get)
        with options_column:
            count = st.slider("Nombre de questions", 3, 10, 5)
        topic = st.text_input("Thème (facultatif)")

        generate = st.button("Générer le quiz", icon=":material/auto_awesome:")

    if generate:
        try:
            with st.spinner("Génération en cours..."):
                st.session_state["quiz"] = generate_quiz(source, count, topic)
            st.session_state["quiz_id"] = st.session_state.get("quiz_id", 0) + 1
        except Exception as error:
            st.error(f"Génération impossible : {error}")

    quiz = st.session_state.get("quiz")
    if quiz is None:
        return

    quiz_id = st.session_state["quiz_id"]
    with st.form(f"quiz_{quiz_id}"):
        answers = [
            st.radio(
                f"{n}. {q.question}",
                range(4),
                format_func=lambda i, q=q: q.choices[i],
                index=None,
                key=f"q_{quiz_id}_{n}",
            )
            for n, q in enumerate(quiz.questions, start=1)
        ]
        submitted = st.form_submit_button("Corriger", icon=":material/task_alt:")

    if submitted:
        score = sum(a == q.answer_index for a, q in zip(answers, quiz.questions))
        st.metric("Score", f"{score} / {len(quiz.questions)}")
        for n, (answer, q) in enumerate(zip(answers, quiz.questions), start=1):
            show = st.success if answer == q.answer_index else st.error
            show(f"{n}. {q.choices[q.answer_index]} : {q.explanation}")

    st.download_button(
        "Exporter en JSON",
        quiz.model_dump_json(indent=2),
        "quiz.json",
        "application/json",
        icon=":material/download:",
    )