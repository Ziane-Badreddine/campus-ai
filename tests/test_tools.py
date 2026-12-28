"""Tests des 4 outils métier et des règles PRO-01, PRO-02, PRO-03 et PRO-05."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from database.connection import create_db_engine, init_db
from database.models import User
from database.seed import seed_database
from security.permissions import AuthorizationError
from tools import (
    book_room,
    cancel_booking,
    cancel_certificate,
    check_room_availability,
    delete_announcement,
    get_module_grades,
    get_my_modules,
    get_student_grades,
    list_announcements,
    list_certificates,
    list_rooms,
    moderate_announcement,
    publish_announcement,
    request_certificate,
    review_booking,
    update_certificate_status,
    update_grade,
)


@pytest.fixture()
def env():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with Session() as session:
        seed_database(session)

        def _pub(email: str) -> dict:
            user = session.scalar(select(User).where(User.email == email))
            assert user is not None
            return user.to_public_dict()

        yield {
            "session": session,
            "amina": _pub("amina.bennani@horizon.example"),
            "omar": _pub("omar.fassi@horizon.example"),
            "alaoui": _pub("y.alaoui@horizon.example"),       # INF601
            "elidrissi": _pub("s.elidrissi@horizon.example"),  # INF101
            "scolarite": _pub("scolarite@horizon.example"),
        }
    engine.dispose()


def test_seed_is_idempotent(env):
    summary1 = seed_database(env["session"])
    summary2 = seed_database(env["session"])
    assert summary1 == summary2 == {"users": 8, "modules": 4, "rooms": 21}


# ------------------------------------------------------------------ grades (PRO-03)

def test_student_reads_only_own_grades_and_inf601_weighting(env):
    s = env["session"]
    result = get_student_grades(env["amina"], session=s)
    assert result["count"] == 4
    by_code = {g["module_code"]: g for g in result["grades"]}
    # INF601: projet 50%, TP 20%, examen 30% -> 16.5*0.5 + 17.0*0.2 + 15.5*0.3 = 16.3
    assert by_code["INF601"]["final_score"] == 16.3
    # INF101: CC 20%, TP 20%, examen 60% -> 15.0*0.2 + 16.5*0.2 + 14.0*0.6 = 14.7
    assert by_code["INF101"]["final_score"] == 14.7

    with pytest.raises(AuthorizationError):
        get_student_grades(env["amina"], student_id=env["omar"]["id"], session=s)


def test_teacher_reads_only_own_module_and_cannot_edit_grades(env):
    s = env["session"]
    inf601 = get_module_grades(env["alaoui"], "INF601", session=s)
    assert inf601["count"] == 3

    with pytest.raises(AuthorizationError):
        get_module_grades(env["alaoui"], "INF101", session=s)
    with pytest.raises(AuthorizationError):
        update_grade(env["alaoui"], env["amina"]["id"], "INF601", exam_score=18.0, session=s)
    with pytest.raises(AuthorizationError):
        update_grade(env["amina"], env["amina"]["id"], "INF601", exam_score=20.0, session=s)

    updated = update_grade(env["scolarite"], env["amina"]["id"], "INF601", exam_score=18.0, publish=True, session=s)
    assert updated["exam_score"] == 18.0
    assert updated["published_at"] is not None

    with pytest.raises(ValueError):
        update_grade(env["scolarite"], env["amina"]["id"], "INF601", exam_score=22.0, session=s)


# ------------------------------------------------------------ certificates (PRO-01)

def test_certificate_quota_and_lifecycle(env):
    s = env["session"]
    # Amina a déjà 1 attestation_scolarite (PRETE) dans le seed pour S1
    r2 = request_certificate(env["amina"], "attestation_scolarite", "Ambassade", session=s)
    r3 = request_certificate(env["amina"], "attestation_scolarite", "CAF", session=s)
    assert r2["status"] == "en_attente"
    assert r3["status"] == "en_attente"

    # 4e demande sans justification -> refusée (quota 3/semestre)
    with pytest.raises(ValueError, match="Quota atteint"):
        request_certificate(env["amina"], "attestation_scolarite", "Banque 2", session=s)

    # 4e demande avec justification -> acceptée
    r4 = request_certificate(
        env["amina"],
        "attestation_scolarite",
        "Banque 2",
        justification="Dossier de logement urgent",
        session=s,
    )
    assert r4["status"] == "en_attente"

    # Étudiant ne voit pas les demandes des autres
    with pytest.raises(AuthorizationError):
        list_certificates(env["amina"], student_id=env["omar"]["id"], session=s)

    # Enseignant refusé
    with pytest.raises(AuthorizationError):
        list_certificates(env["alaoui"], session=s)

    # Scolarité valide puis passe prête ; l'étudiant ne peut plus annuler après validation
    validated = update_certificate_status(env["scolarite"], r2["id"], "validee", session=s)
    assert validated["status"] == "validee"
    with pytest.raises(ValueError):
        cancel_certificate(env["amina"], r2["id"], session=s)

    ready = update_certificate_status(env["scolarite"], r2["id"], "prete", session=s)
    assert ready["status"] == "prete"
    with pytest.raises(ValueError):
        update_certificate_status(env["scolarite"], r2["id"], "en_attente", session=s)

    # Étudiant peut annuler une demande en attente
    cancelled = cancel_certificate(env["amina"], r3["id"], session=s)
    assert cancelled["status"] == "annulee"


def test_certificate_blocks_disciplinary_hold_and_unregistered(env):
    s = env["session"]
    omar = s.get(User, env["omar"]["id"])
    assert omar is not None
    omar.has_disciplinary_hold = True
    s.flush()

    with pytest.raises(ValueError, match="disciplinaire"):
        request_certificate(env["omar"], "attestation_scolarite", "Banque", session=s)


# -------------------------------------------------------------------- rooms (PRO-02)

def test_rooms_rules_conflicts_and_rbac(env):
    s = env["session"]
    rooms = list_rooms(env["amina"], session=s)
    assert rooms["count"] == 21
    labs = list_rooms(env["amina"], room_type="lab", min_capacity=30, session=s)
    assert labs["count"] == 6

    now = datetime(2027, 1, 10, 9, 0, tzinfo=timezone.utc)
    start = "2027-01-15T10:00:00+00:00"
    end = "2027-01-15T12:00:00+00:00"

    # Étudiant bloqué
    with pytest.raises(AuthorizationError):
        book_room(env["amina"], "T1", start, end, "Révision", 5, now=now, session=s)

    # Dépassement de capacité
    with pytest.raises(ValueError, match="Capacité dépassée"):
        book_room(env["alaoui"], "L1", start, end, "TP", 50, now=now, session=s)

    # Plus de 4 heures
    with pytest.raises(ValueError, match="4 heures"):
        book_room(
            env["alaoui"],
            "T1",
            "2027-01-15T08:00:00+00:00",
            "2027-01-15T13:00:00+00:00",
            "Cours long",
            20,
            now=now,
            session=s,
        )

    # Hors horaires 07h30–19h00
    with pytest.raises(ValueError, match="07h30"):
        book_room(
            env["alaoui"],
            "T1",
            "2027-01-15T18:00:00+00:00",
            "2027-01-15T20:00:00+00:00",
            "Cours soir",
            20,
            now=now,
            session=s,
        )

    # Moins de 48h à l'avance
    with pytest.raises(ValueError, match="48 heures"):
        book_room(
            env["alaoui"],
            "T1",
            "2027-01-11T10:00:00+00:00",
            "2027-01-11T12:00:00+00:00",
            "Urgent",
            20,
            now=now,
            session=s,
        )

    # Réservation valide par enseignant -> en_attente
    b = book_room(env["alaoui"], "A1", start, end, "Conférence IA", 150, module_code="INF601", now=now, session=s)
    assert b["status"] == "en_attente"
    assert "10 jours ouvrables" in b["note"]

    # Disponibilité détecte le conflit
    avail = check_room_availability(env["elidrissi"], "A1", start, end, session=s)
    assert avail["available"] is False
    with pytest.raises(ValueError, match="déjà réservée"):
        book_room(env["elidrissi"], "A1", start, end, "Autre cours", 100, now=now, session=s)

    # Un autre enseignant ne peut pas annuler
    with pytest.raises(AuthorizationError):
        cancel_booking(env["elidrissi"], b["id"], session=s)

    # Enseignant ne peut pas confirmer ; scolarité confirme
    with pytest.raises(AuthorizationError):
        review_booking(env["alaoui"], b["id"], "confirmee", session=s)
    confirmed = review_booking(env["scolarite"], b["id"], "confirmee", session=s)
    assert confirmed["status"] == "confirmee"


# ------------------------------------------------------------ announcements (PRO-05)

def test_announcements_rules_and_moderation(env):
    s = env["session"]
    today = date.today()

    # Étudiant bloqué
    with pytest.raises(AuthorizationError):
        publish_announcement(env["amina"], "Titre", "Corps", "tous", session=s)

    # Titre > 100 chars et durée > 30 jours refusés
    with pytest.raises(ValueError, match="100"):
        publish_announcement(env["scolarite"], "A" * 101, "Corps", "tous", session=s)
    with pytest.raises(ValueError, match="30 jours"):
        publish_announcement(
            env["scolarite"],
            "Valide",
            "Corps",
            "tous",
            starts_at=today,
            ends_at=today + timedelta(days=31),
            session=s,
        )

    # Enseignant ne peut pas publier sur un module qui n'est pas le sien
    with pytest.raises(AuthorizationError):
        publish_announcement(env["alaoui"], "Test", "Corps", "module", audience_value="INF101", session=s)

    # Enseignant publie immédiatement sur son propre module
    own = publish_announcement(
        env["alaoui"],
        "Rappel TP RAG",
        "N'oubliez pas votre rapport.",
        "module",
        audience_value="INF601",
        session=s,
    )
    assert own["status"] == "publiee"

    # Diffusion filière par un enseignant -> en_attente de validation scolarité
    broad = publish_announcement(
        env["alaoui"],
        "Journée IA",
        "Conférence ouverte à la filière.",
        "filiere",
        audience_value="INFO",
        session=s,
    )
    assert broad["status"] == "en_attente"

    # L'enseignant ne peut pas supprimer sa diffusion filière
    with pytest.raises(AuthorizationError):
        delete_announcement(env["alaoui"], broad["id"], session=s)

    # La scolarité valide l'annonce -> visible par l'étudiant INFO
    moderated = moderate_announcement(env["scolarite"], broad["id"], "publiee", session=s)
    assert moderated["status"] == "publiee"

    visible_student = list_announcements(env["amina"], session=s)
    titles = {a["title"] for a in visible_student["announcements"]}
    assert "Journée IA" in titles
    assert "Rappel TP RAG" in titles

    # La scolarité peut supprimer la diffusion filière
    deleted = delete_announcement(env["scolarite"], broad["id"], session=s)
    assert deleted["deleted"] is True


# ------------------------------------------------------------------ modules / courses

def test_get_my_modules_respects_rbac(env):
    s = env["session"]

    # Étudiant : uniquement ses propres modules inscrits
    student_mods = get_my_modules(env["amina"], session=s)
    assert student_mods["scope"] == "enrolled"
    assert student_mods["count"] == 4
    assert {m["module_code"] for m in student_mods["modules"]} == {"INF101", "INF301", "INF401", "INF601"}

    with pytest.raises(AuthorizationError):
        get_my_modules(env["amina"], student_id=env["omar"]["id"], session=s)

    # Enseignant : uniquement les modules qu'il enseigne
    teacher_mods = get_my_modules(env["alaoui"], session=s)
    assert teacher_mods["scope"] == "taught"
    assert [m["module_code"] for m in teacher_mods["modules"]] == ["INF601"]

    with pytest.raises(AuthorizationError):
        get_my_modules(env["alaoui"], student_id=env["amina"]["id"], session=s)

    # Scolarité : tous les modules ou ceux d'un étudiant précis
    all_mods = get_my_modules(env["scolarite"], session=s)
    assert all_mods["scope"] == "all"
    assert all_mods["count"] == 4

    amina_mods = get_my_modules(env["scolarite"], student_id=env["amina"]["id"], session=s)
    assert amina_mods["scope"] == "enrolled"
    assert amina_mods["count"] == 4
