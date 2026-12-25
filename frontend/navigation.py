"""Pages accessibles selon le rôle."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from frontend import chat, dashboard, posters, quiz
from frontend.login import logout

ROLE_LABELS = {
    "student": "Étudiant",
    "teacher": "Enseignant",
    "scolarite": "Service de scolarité",
}

# (identifiant d'URL, titre, icône, fonction d'affichage, rôles autorisés)
PAGES: list[tuple[str, str, str, Callable[[dict], None], frozenset[str]]] = [
    ("chat", "Assistant", "💬", chat.render, frozenset(ROLE_LABELS)),
    ("dashboard", "Tableau de bord", "📊", dashboard.render, frozenset(ROLE_LABELS)),
    ("quiz", "Quiz", "📝", quiz.render, frozenset({"student", "teacher"})),
    ("affiches", "Affiches", "🖼️", posters.render, frozenset({"teacher", "scolarite"})),
]


def pages_for_role(role: str) -> list[tuple]:
    return [page for page in PAGES if role in page[4]]


def build_pages(user: dict) -> list:
    """Seules les pages du rôle sont enregistrées : les autres URL ne sont pas accessibles."""
    return [
        st.Page(lambda render=render: render(user), title=title, icon=icon, url_path=path)
        for path, title, icon, render, _ in pages_for_role(user["role"])
    ]


def render_sidebar(user: dict) -> None:
    with st.sidebar:
        st.markdown(f"**{user['full_name']}**")
        st.caption(ROLE_LABELS[user["role"]])
        st.button("Se déconnecter", on_click=logout, use_container_width=True)
