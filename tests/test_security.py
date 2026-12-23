"""Tests d'authentification (bcrypt) et tests RBAC négatifs/positifs."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import sessionmaker

from database.connection import create_db_engine, init_db
from database.models import AnnouncementAudience, Role
from database.seed import DEMO_PASSWORD_STUDENT, seed_database
from security.authentication import authenticate, get_user_by_id, hash_password, verify_password
from security.permissions import (
    AuthorizationError,
    require_authenticated,
    require_book_room,
    require_cancel_booking,
    require_cancel_certificate,
    require_delete_announcement,
    require_edit_announcement,
    require_moderate_announcement,
    require_publish_announcement,
    require_request_certificate,
    require_review_booking,
    require_update_grade,
    require_validate_certificate,
    require_view_certificate,
    require_view_module_grades,
    require_view_student_grades,
)


@pytest.fixture()
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with Session() as session:
        seed_database(session)
        yield session
    engine.dispose()


def _make_user(user_id: int, role: Role, email: str = "u@horizon.example") -> dict:
    return {"id": user_id, "role": role.value, "email": email, "full_name": f"User {user_id}"}


# ---------------------------------------------------------------- authentication

def test_hash_and_verify_password():
    h1 = hash_password("Secret123!")
    h2 = hash_password("Secret123!")
    assert h1 != h2  # sel aléatoire bcrypt
    assert verify_password("Secret123!", h1) is True
    assert verify_password("Wrong!", h1) is False
    assert verify_password("", h1) is False
    assert verify_password("Secret123!", "not-a-bcrypt-hash") is False


def test_authenticate_returns_public_dict_without_password_hash(db_session):
    user = authenticate("  AMINA.BENNANI@HORIZON.EXAMPLE ", DEMO_PASSWORD_STUDENT, session=db_session)
    assert user is not None
    assert user["email"] == "amina.bennani@horizon.example"
    assert user["role"] == Role.STUDENT.value
    assert "password_hash" not in user


def test_authenticate_rejects_bad_credentials(db_session):
    assert authenticate("amina.bennani@horizon.example", "mauvais", session=db_session) is None
    assert authenticate("inconnu@horizon.example", DEMO_PASSWORD_STUDENT, session=db_session) is None
    assert authenticate("", "", session=db_session) is None


def test_get_user_by_id(db_session):
    user = authenticate("amina.bennani@horizon.example", DEMO_PASSWORD_STUDENT, session=db_session)
    assert user is not None
    loaded = get_user_by_id(user["id"], session=db_session)
    assert loaded is not None and loaded["email"] == user["email"]
    assert "password_hash" not in loaded
    assert get_user_by_id(999999, session=db_session) is None


# ------------------------------------------------------------ RBAC negative/positive

def test_require_authenticated_rejects_invalid_sessions():
    with pytest.raises(AuthorizationError):
        require_authenticated(None)
    with pytest.raises(AuthorizationError):
        require_authenticated({"id": 1})
    with pytest.raises(AuthorizationError):
        require_authenticated({"id": 1, "role": "admin_invalide"})


def test_grades_permissions():
    student1 = _make_user(1, Role.STUDENT)
    student2 = _make_user(2, Role.STUDENT)
    teacher1 = _make_user(10, Role.TEACHER)
    teacher2 = _make_user(11, Role.TEACHER)
    scolarite = _make_user(99, Role.SCOLARITE)

    # Lecture des notes d'un étudiant
    assert require_view_student_grades(student1, 1).id == 1
    assert require_view_student_grades(scolarite, 1).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_view_student_grades(student1, 2)
    with pytest.raises(AuthorizationError):
        require_view_student_grades(teacher1, 1)

    # Lecture des notes d'un module
    assert require_view_module_grades(teacher1, 10).id == 10
    assert require_view_module_grades(scolarite, 10).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_view_module_grades(teacher2, 10)
    with pytest.raises(AuthorizationError):
        require_view_module_grades(student1, 10)

    # Modification des notes : scolarité uniquement
    assert require_update_grade(scolarite).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_update_grade(student1)
    with pytest.raises(AuthorizationError):
        require_update_grade(teacher1)


def test_certificates_permissions():
    student1 = _make_user(1, Role.STUDENT)
    teacher = _make_user(10, Role.TEACHER)
    scolarite = _make_user(99, Role.SCOLARITE)

    assert require_request_certificate(student1).id == 1
    with pytest.raises(AuthorizationError):
        require_request_certificate(teacher)
    with pytest.raises(AuthorizationError):
        require_request_certificate(scolarite)

    assert require_view_certificate(student1, 1).id == 1
    assert require_view_certificate(scolarite, 1).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_view_certificate(student1, 2)
    with pytest.raises(AuthorizationError):
        require_view_certificate(teacher, 1)

    assert require_cancel_certificate(student1, 1).id == 1
    with pytest.raises(AuthorizationError):
        require_cancel_certificate(student1, 2)

    assert require_validate_certificate(scolarite).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_validate_certificate(student1)
    with pytest.raises(AuthorizationError):
        require_validate_certificate(teacher)


def test_rooms_permissions():
    student = _make_user(1, Role.STUDENT)
    teacher1 = _make_user(10, Role.TEACHER)
    teacher2 = _make_user(11, Role.TEACHER)
    scolarite = _make_user(99, Role.SCOLARITE)

    assert require_book_room(teacher1).role == Role.TEACHER
    assert require_book_room(scolarite).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_book_room(student)

    assert require_cancel_booking(teacher1, 10).id == 10
    assert require_cancel_booking(scolarite, 10).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_cancel_booking(teacher2, 10)

    assert require_review_booking(scolarite).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_review_booking(teacher1)
    with pytest.raises(AuthorizationError):
        require_review_booking(student)


def test_announcements_permissions():
    student = _make_user(1, Role.STUDENT)
    teacher1 = _make_user(10, Role.TEACHER)
    teacher2 = _make_user(11, Role.TEACHER)
    scolarite = _make_user(99, Role.SCOLARITE)

    with pytest.raises(AuthorizationError):
        require_publish_announcement(student, AnnouncementAudience.TOUS)
    with pytest.raises(AuthorizationError):
        require_publish_announcement(teacher1, AnnouncementAudience.MODULE, teaches_target_module=False)

    assert require_publish_announcement(teacher1, AnnouncementAudience.MODULE, teaches_target_module=True).id == 10
    assert require_publish_announcement(teacher1, AnnouncementAudience.FILIERE).id == 10
    assert require_publish_announcement(scolarite, AnnouncementAudience.TOUS).role == Role.SCOLARITE

    assert require_edit_announcement(teacher1, 10).id == 10
    with pytest.raises(AuthorizationError):
        require_edit_announcement(teacher2, 10)

    assert require_delete_announcement(teacher1, 10, AnnouncementAudience.MODULE).id == 10
    with pytest.raises(AuthorizationError):
        require_delete_announcement(teacher1, 10, AnnouncementAudience.TOUS)
    with pytest.raises(AuthorizationError):
        require_delete_announcement(teacher1, 10, AnnouncementAudience.FILIERE)
    assert require_delete_announcement(scolarite, 10, AnnouncementAudience.TOUS).role == Role.SCOLARITE

    assert require_moderate_announcement(scolarite).role == Role.SCOLARITE
    with pytest.raises(AuthorizationError):
        require_moderate_announcement(teacher1)
    with pytest.raises(AuthorizationError):
        require_moderate_announcement(student)
