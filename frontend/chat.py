"""Page « Assistant » : conversation avec Campus AI."""

from __future__ import annotations

import streamlit as st
from core.agent import run_agent
from core.conversation import ConversationManager

def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources", icon=":material/menu_book:"):
        for s in sources:
            st.markdown(f"**[{s['index']}] {s['source']}** : {s['section'] or ''}")
            st.caption(s["excerpt"])

def render(user: dict) -> None:
    st.title("Assistant")
    st.caption("Campus AI · Université Horizon")
    st.divider()
    messages = st.session_state.setdefault("messages", [])
    conversation = st.session_state.setdefault("conversation", ConversationManager())

    for message in messages:
        avatar = ":material/person:" if message["role"] == "user" else ":material/school:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))

    prompt = st.chat_input("Posez votre question...")
    if not prompt:
        return

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant", avatar=":material/school:"):
        placeholder = st.empty()   # zone qu'on peut réécrire
        received = []

        def on_token(token: str) -> None:
            received.append(token)
            placeholder.markdown("".join(received) + "▌")

        with st.spinner("Recherche en cours..."):
            result = run_agent(
                user, prompt, conversation=conversation, on_token=on_token
            )

        if result["error"]:
            placeholder.error(result["answer"])
            return

        placeholder.markdown(result["answer"])   # version finale, sans curseur
        show_sources(result["sources"])

    messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )