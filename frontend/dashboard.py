"""Page « Tableau de bord » : vue selon le rôle."""

from __future__ import annotations

import streamlit as st

from security.permissions import AuthorizationError
from tools import (
    cancel_certificate,
    get_student_grades,
    list_certificates,
    request_certificate,
    list_announcements,
)

DOC_LABELS = {
    "attestation_scolarite": "Attestation de scolarité",
    "releve_notes": "Relevé de notes",
    "attestation_reussite": "Attestation de réussite",
    "attestation_stage": "Attestation de stage",
}


def show_grades(user: dict) -> None:
    data = get_student_grades(user)

    if not data["grades"]:
        st.info("Aucune note disponible.")
        return

    if data["average"] is not None:
        st.metric("Moyenne", f"{data['average']:.2f} / 20")

    rows = [
        {
            "Code": g["module_code"],
            "Module": g["module_name"],
            "CC": g["cc_score"],
            "TP": g["tp_score"],
            "Examen": g["exam_score"],
            "Note finale": g["final_score"],
        }
        for g in data["grades"]
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

def show_certificates(user: dict) -> None:
    st.subheader("Nouvelle demande")
    with st.form("certificate", clear_on_submit=True):
        doc_type = st.selectbox("Document", list(DOC_LABELS), format_func=DOC_LABELS.get)
        recipient = st.text_input("Organisme destinataire")
        justification = st.text_input("Justification (si le quota est dépassé)")
        submitted = st.form_submit_button("Envoyer la demande", icon=":material/send:")

    if submitted:
        try:
            request_certificate(user, doc_type, recipient, justification=justification)
            st.success("Demande enregistrée.")
        except (ValueError, AuthorizationError) as error:
            st.error(str(error))

    st.subheader("Mes demandes")
    requests = list_certificates(user)["requests"]
    if not requests:
        st.info("Aucune demande.")
        return

    rows = [
        {
            "N°": r["id"],
            "Document": DOC_LABELS[r["doc_type"]],
            "Destinataire": r["recipient"],
            "Statut": r["status"],
            "Délai": r["estimated_delay"],
        }
        for r in requests
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

    pending = [r["id"] for r in requests if r["status"] == "en_attente"]
    if pending:
        request_id = st.selectbox("Demande en attente à annuler", pending)
        if st.button("Annuler la demande", icon=":material/cancel:"):
            cancel_certificate(user, request_id)
            st.rerun()

def show_announcements(user: dict) -> None:
    announcements = list_announcements(user)["announcements"]
    if not announcements:
        st.info("Aucune annonce pour le moment.")
        return

    for a in announcements:
        with st.container(border=True):
            if a["is_urgent"]:
                st.badge("Urgent", icon=":material/priority_high:", color="red")
            st.subheader(a["title"])
            st.write(a["body"])
            st.caption(
                f"{a['author_name']} · du {a['starts_at']} au {a['ends_at']}"
            )

def render(user: dict) -> None:
    st.title("Tableau de bord")

    if user["role"] != "student":
        st.info("Vue en cours de développement.")
        return

    grades_tab, certificates_tab, announcements_tab = st.tabs(
        ["Mes notes", "Mes attestations", "Annonces"]
    )
    with grades_tab:
        show_grades(user)
    with certificates_tab:
        show_certificates(user)
    with announcements_tab:
        show_announcements(user)