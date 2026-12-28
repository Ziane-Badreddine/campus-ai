"""Campus AI : point d'entrée Streamlit (``streamlit run app.py``)."""

from __future__ import annotations

import os

import streamlit as st

import config

# rag/retriever.py lit directement la variable d'environnement : on lui transmet
# le seuil calibré de config.py, même si aucun fichier .env n'est présent.
os.environ.setdefault("RAG_MIN_SCORE", str(config.RAG_MIN_SCORE))

from database.connection import init_db  # noqa: E402
from frontend.login import current_user, render_login  # noqa: E402
from frontend.navigation import build_pages, render_sidebar  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Campus AI", page_icon=":material/school:", layout="wide")
    init_db()

    user = current_user()
    if user is None:
        st.navigation([st.Page(render_login, title="Connexion")], position="hidden").run()
        return

    page = st.navigation(build_pages(user))
    render_sidebar(user)
    page.run()


main()
