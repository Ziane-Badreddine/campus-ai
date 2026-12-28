"""Page « Assistant » : conversation avec Campus AI."""

from __future__ import annotations

import streamlit as st

from core.agent import execute_confirmed_action, run_agent
from core.conversation import ConversationManager

ACTION_LABELS: dict[str, str] = {
    "update_grade": "Modifier une note",
    "update_certificate_status": "Mettre à jour une demande d'attestation",
    "review_booking": "Confirmer ou refuser une réservation de salle",
    "delete_announcement": "Supprimer une annonce",
    "moderate_announcement": "Modérer une annonce",
}


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources", icon=":material/menu_book:"):
        for s in sources:
            st.markdown(f"**[{s['index']}] {s['source']}** : {s['section'] or ''}")
            st.caption(s["excerpt"])


def _format_action_args(arguments: dict) -> str:
    return ", ".join(f"`{k}` = `{v}`" for k, v in arguments.items()) or "aucun paramètre"


def _render_pending_confirmations(
    user: dict,
    messages: list[dict],
    conversation: ConversationManager,
) -> None:
    pending: list[dict] = st.session_state.setdefault("pending_confirmations", [])
    if not pending:
        return

    for idx, action in enumerate(list(pending)):
        label = ACTION_LABELS.get(action["name"], action["name"])
        details = _format_action_args(action.get("arguments", {}))
        with st.container(border=True):
            st.warning(f"**Confirmation requise** : {label}\n\n{details}", icon=":material/shield:")
            col_ok, col_cancel, _ = st.columns([1, 1, 3])
            if col_ok.button("Confirmer", key=f"confirm_{idx}_{action['tool_call_id']}", type="primary"):
                outcome = execute_confirmed_action(user, action["name"], action.get("arguments", {}))
                if outcome["ok"]:
                    msg = f"Action confirmée et exécutée : **{label}** ({details})."
                else:
                    msg = f"Impossible d'exécuter l'action : {outcome['error']}"
                messages.append({"role": "assistant", "content": msg, "sources": []})
                conversation.add_assistant(msg)
                pending.pop(idx)
                st.rerun()
            if col_cancel.button("Annuler", key=f"cancel_{idx}_{action['tool_call_id']}"):
                msg = f"Action annulée : **{label}** ({details})."
                messages.append({"role": "assistant", "content": msg, "sources": []})
                conversation.add_assistant(msg)
                pending.pop(idx)
                st.rerun()


def render(user: dict) -> None:
    st.title("Assistant")
    st.caption("Campus AI · Université Horizon")
    st.divider()
    messages = st.session_state.setdefault("messages", [])
    conversation = st.session_state.setdefault("conversation", ConversationManager())
    pending = st.session_state.setdefault("pending_confirmations", [])

    for message in messages:
        avatar = ":material/person:" if message["role"] == "user" else ":material/school:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))

    _render_pending_confirmations(user, messages, conversation)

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

    if result.get("pending_confirmations"):
        pending.clear()
        pending.extend(result["pending_confirmations"])
        st.rerun()
