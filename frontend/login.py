"""Connexion, déconnexion et lecture de l'utilisateur connecté."""

from __future__ import annotations

import streamlit as st

from security.authentication import authenticate, get_user_by_id

USER_KEY = "user_id"


def current_user() -> dict | None:
    """Relit l'utilisateur en base à chaque exécution : rôle et statut toujours à jour."""
    user_id = st.session_state.get(USER_KEY)
    if user_id is None:
        return None
    user = get_user_by_id(user_id)
    if user is None:
        st.session_state.clear()
    return user


def logout() -> None:
    """Vide toute la session (conversation comprise) pour ne rien laisser au suivant."""
    st.session_state.clear()


def render_login() -> None:
    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.container(border=True):
            st.title(":material/school: Campus AI")
            st.caption("Université Horizon")
            st.divider()
            with st.form("login"):
                email = st.text_input("Identifiant (email)")
                password = st.text_input("Mot de passe", type="password")
                submitted = st.form_submit_button(
                    "Se connecter", icon=":material/login:", width="stretch"
                )

            if submitted:
                user = authenticate(email, password)
                if user is None:
                    # Même message dans les deux cas : on ne révèle pas si le compte existe.
                    st.error("Identifiant ou mot de passe incorrect.")
                else:
                    st.session_state.clear()
                    st.session_state[USER_KEY] = user["id"]
                    st.rerun()
