"""Tests de l'interface : connexion, rôles et déconnexion (base SQLite temporaire)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

import database.connection as connection
import security.authentication as authentication
from database.seed import seed_database
from frontend.navigation import pages_for_role

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    engine = connection.create_db_engine(f"sqlite:///{tmp_path / 'ui.db'}")
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(connection, "engine", engine)
    monkeypatch.setattr(authentication, "SessionLocal", factory)
    connection.init_db(engine)
    with factory() as session:
        seed_database(session)


def login(email: str, password: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].input(email)
    app.text_input[1].input(password)
    app.button[0].click().run()
    return app


@pytest.mark.parametrize(
    ("email", "password", "label"),
    [
        ("amina.bennani@horizon.example", "student123", "Étudiant"),
        ("y.alaoui@horizon.example", "teacher123", "Enseignant"),
        ("scolarite@horizon.example", "scolarite123", "Service de scolarité"),
    ],
)
def test_login_shows_role(email, password, label):
    app = login(email, password)
    assert not app.exception
    assert app.sidebar.caption[0].value == label


def test_wrong_password_is_rejected():
    app = login("amina.bennani@horizon.example", "mauvais")
    assert app.error[0].value == "Identifiant ou mot de passe incorrect."
    assert "user_id" not in app.session_state


def test_logout_clears_the_session():
    app = login("amina.bennani@horizon.example", "student123")
    app.session_state["conversation"] = "secret"
    app.sidebar.button[0].click().run()
    assert "user_id" not in app.session_state
    assert "conversation" not in app.session_state


def test_pages_by_role():
    def paths(role):
        return [page[0] for page in pages_for_role(role)]

    assert paths("student") == ["chat", "dashboard", "quiz"]
    assert paths("teacher") == ["chat", "dashboard", "quiz", "affiches"]
    assert paths("scolarite") == ["chat", "dashboard", "affiches"]
