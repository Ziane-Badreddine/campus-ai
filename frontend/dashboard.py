"""Page « Tableau de bord » : vue selon le rôle."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import select

from database.connection import SessionLocal
from database.models import Module
from datetime import date, datetime, time, timedelta

from security.permissions import AuthorizationError
from tools import (
    cancel_certificate,
    get_student_grades,
    get_module_grades,
    list_certificates,
    request_certificate,
    list_announcements,
    publish_announcement,
    book_room, 
    cancel_booking, 
    list_bookings,
    list_rooms,
    review_booking,
    update_certificate_status,
    moderate_announcement,
    update_grade,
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

    st.divider()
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

def teacher_modules(user: dict) -> list[str]:
    """Modules de l'enseignant ; tous les modules pour la scolarité."""
    query = select(Module.code)
    if user["role"] == "teacher":
        query = query.where(Module.teacher_id == user["id"])
    with SessionLocal() as db:
        return list(db.scalars(query))


def show_module_grades(user: dict) -> None:
    codes = teacher_modules(user)
    if not codes:
        st.info("Aucun module attribué.")
        return

    code = st.selectbox("Module", codes)
    data = get_module_grades(user, code)

    st.subheader(data["module_name"])
    if data["module_average"] is not None:
        st.metric("Moyenne du module", f"{data['module_average']:.2f} / 20")

    rows = [
        {
            "Code étudiant": g["student_code"],
            "Nom": g["student_name"],
            "CC": g["cc_score"],
            "TP": g["tp_score"],
            "Examen": g["exam_score"],
            "Note finale": g["final_score"],
        }
        for g in data["grades"]
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

def show_publish_form(user: dict) -> None:
    st.subheader("Nouvelle annonce")

    # Hors du formulaire : le champ suivant doit changer dès qu'on choisit le public
    audience = st.selectbox("Public", ["module", "filiere", "tous"])

    with st.form("announcement", clear_on_submit=True):
        value = None
        if audience == "module":
            value = st.selectbox("Module", teacher_modules(user))
        elif audience == "filiere":
            value = st.text_input("Filière", "INFO")

        title = st.text_input("Titre", max_chars=100)
        body = st.text_area("Message")
        ends_at = st.date_input(
            "Visible jusqu'au",
            date.today() + timedelta(days=7),
            min_value=date.today(),
        )
        is_urgent = st.checkbox("Urgent")
        submitted = st.form_submit_button("Publier", icon=":material/campaign:")

    if not submitted:
        return

    try:
        result = publish_announcement(
            user,
            title,
            body,
            audience,
            audience_value=value,
            ends_at=ends_at,
            is_urgent=is_urgent,
        )
    except (ValueError, AuthorizationError) as error:
        st.error(str(error))
        return

    if result["status"] == "en_attente":
        st.warning("Annonce envoyée à la scolarité pour validation.")
    else:
        st.success("Annonce publiée.")

def show_rooms(user: dict) -> None:
    st.subheader("Réserver une salle")
    rooms = {r["code"]: r for r in list_rooms(user)["rooms"]}

    with st.form("booking"):
        code = st.selectbox(
            "Salle",
            list(rooms),
            format_func=lambda c: f"{c} ({rooms[c]['capacity']} places)",
        )
        day = st.date_input("Date", date.today() + timedelta(days=3), min_value=date.today())
        start = st.time_input("Début", time(10, 0))
        end = st.time_input("Fin", time(12, 0))
        participants = st.number_input("Participants", min_value=1, value=30)
        purpose = st.text_input("Motif")
        submitted = st.form_submit_button("Réserver", icon=":material/event_available:")

    if submitted:
        try:
            result = book_room(
                user,
                code,
                datetime.combine(day, start),
                datetime.combine(day, end),
                purpose,
                participants,
            )
            st.success(f"Demande enregistrée (statut : {result['status']}).")
            if "note" in result:
                st.info(result["note"])
        except (ValueError, AuthorizationError) as error:
            st.error(str(error))

    st.divider()
    st.subheader("Mes réservations")
    bookings = list_bookings(user, mine_only=True)["bookings"]
    if not bookings:
        st.info("Aucune réservation.")
        return

    rows = [
        {
            "N°": b["id"],
            "Salle": b["room_code"],
            "Début": b["start_time"][:16].replace("T", " "),
            "Fin": b["end_time"][11:16],
            "Motif": b["purpose"],
            "Statut": b["status"],
        }
        for b in bookings
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

    active = [b["id"] for b in bookings if b["status"] in ("en_attente", "confirmee")]
    if active:
        booking_id = st.selectbox("Réservation à annuler", active)
        if st.button("Annuler la réservation", icon=":material/event_busy:"):
            cancel_booking(user, booking_id)
            st.rerun()

def apply(action, *args) -> None:
    """Exécute une action métier puis rafraîchit la page, ou affiche l'erreur."""
    try:
        action(*args)
    except (ValueError, AuthorizationError) as error:
        st.error(str(error))
    else:
        st.rerun()


def show_certificate_reviews(user: dict) -> None:
    requests = [
        r for r in list_certificates(user)["requests"]
        if r["status"] in ("en_attente", "validee")
    ]
    if not requests:
        st.info("Aucune demande à traiter.")

    for r in requests:
        with st.container(border=True):
            st.markdown(f"**N° {r['id']} · {DOC_LABELS[r['doc_type']]}**")
            st.caption(
                f"{r['student_name']} · {r['recipient']} · statut : {r['status']}"
            )
            if r["justification"]:
                st.write(f"Justification : {r['justification']}")

            next_status = "validee" if r["status"] == "en_attente" else "prete"
            label = "Valider" if next_status == "validee" else "Marquer prête"

            left, right = st.columns(2)
            if left.button(label, key=f"ok_cert_{r['id']}", icon=":material/check:"):
                apply(update_certificate_status, user, r["id"], next_status)
            if right.button("Refuser", key=f"no_cert_{r['id']}", icon=":material/close:"):
                apply(update_certificate_status, user, r["id"], "refusee")


def show_booking_reviews(user: dict) -> None:
    bookings = [
        b for b in list_bookings(user)["bookings"] if b["status"] == "en_attente"
    ]
    if not bookings:
        st.info("Aucune réservation en attente.")

    for b in bookings:
        with st.container(border=True):
            st.markdown(f"**Salle {b['room_code']} · {b['purpose']}**")
            st.caption(
                f"{b['requester_name']} · {b['start_time'][:16].replace('T', ' ')} "
                f"à {b['end_time'][11:16]} · {b['expected_participants']} participants"
            )
            left, right = st.columns(2)
            if left.button("Confirmer", key=f"ok_book_{b['id']}", icon=":material/check:"):
                apply(review_booking, user, b["id"], "confirmee")
            if right.button("Refuser", key=f"no_book_{b['id']}", icon=":material/close:"):
                apply(review_booking, user, b["id"], "refusee")

def show_moderation(user: dict) -> None:
    announcements = list_announcements(user, include_non_published=True)["announcements"]
    if not announcements:
        st.info("Aucune annonce.")

    for a in announcements:
        with st.container(border=True):
            st.markdown(f"**{a['title']}** · statut : `{a['status']}`")
            st.write(a["body"])
            st.caption(
                f"{a['author_name']} · public : {a['audience_type']} "
                f"{a['audience_value'] or ''}"
            )
            left, right = st.columns(2)
            if a["status"] != "publiee":
                if left.button("Publier", key=f"pub_{a['id']}", icon=":material/check:"):
                    apply(moderate_announcement, user, a["id"], "publiee")
            if a["status"] != "masquee":
                if right.button("Masquer", key=f"hide_{a['id']}", icon=":material/visibility_off:"):
                    apply(moderate_announcement, user, a["id"], "masquee")

def show_grade_entry(user: dict) -> None:
    code = st.selectbox("Module", teacher_modules(user), key="entry_module")
    grades = get_module_grades(user, code)["grades"]
    if not grades:
        st.info("Aucune note pour ce module.")
        return

    by_id = {g["student_id"]: g for g in grades}
    student_id = st.selectbox(
        "Étudiant",
        list(by_id),
        format_func=lambda i: f"{by_id[i]['student_code']} · {by_id[i]['student_name']}",
        key="entry_student",
    )
    grade = by_id[student_id]

    # Une clé par module et par étudiant : les champs se rechargent au changement
    with st.form(f"grade_{code}_{student_id}"):
        cc = st.number_input("CC", 0.0, 20.0, grade["cc_score"], step=0.25)
        tp = st.number_input("TP", 0.0, 20.0, grade["tp_score"], step=0.25)
        exam = st.number_input("Examen", 0.0, 20.0, grade["exam_score"], step=0.25)
        submitted = st.form_submit_button("Enregistrer et publier", icon=":material/save:")

    if submitted:
        try:
            result = update_grade(
                user, student_id, code,
                cc_score=cc, tp_score=tp, exam_score=exam, publish=True,
            )
            st.success(f"Note enregistrée. Note finale : {result['final_score']}")
        except (ValueError, AuthorizationError) as error:
            st.error(str(error))

def render(user: dict) -> None:
    st.title("Tableau de bord")
    descriptions = {
        "teacher": "Gestion des notes, des annonces et des salles.",
        "scolarite": "Traitement des attestations, réservations et annonces.",
        "student": "Notes, attestations et annonces.",
    }
    if description := descriptions.get(user["role"]):
        st.caption(description)
    st.divider()
    if user["role"] == "teacher":
        grades_tab, announcements_tab, rooms_tab = st.tabs(
            ["Notes de mes modules", "Annonces", "Salles"]
        )
        with grades_tab:
            with st.container(border=True):
                show_module_grades(user)
        with announcements_tab:
            with st.container(border=True):
                show_publish_form(user)
                st.divider()
                show_announcements(user)
        with rooms_tab:
            with st.container(border=True):
                show_rooms(user)
        return
    
    if user["role"] == "scolarite":
        certificates_tab, bookings_tab, announcements_tab, grades_tab = st.tabs(
            ["Attestations", "Réservations", "Annonces", "Notes"]
        )
        with certificates_tab:
            with st.container(border=True):
                show_certificate_reviews(user)
        with bookings_tab:
            with st.container(border=True):
                show_booking_reviews(user)
        with announcements_tab:
            with st.container(border=True):
                show_publish_form(user)
                st.divider()
                show_moderation(user)
        with grades_tab:
            with st.container(border=True):
                show_grade_entry(user)
        return
    
    if user["role"] != "student":
        st.info("Vue en cours de développement.")
        return

    grades_tab, certificates_tab, announcements_tab = st.tabs(
        ["Mes notes", "Mes attestations", "Annonces"]
    )
    with grades_tab:
        with st.container(border=True):
            show_grades(user)
    with certificates_tab:
        with st.container(border=True):
            show_certificates(user)
    with announcements_tab:
        with st.container(border=True):
            show_announcements(user)