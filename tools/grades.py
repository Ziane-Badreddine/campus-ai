"""Grades business tool (aligned with PRO-03 and course syllabi)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from database.connection import SessionLocal
from database.models import Grade, Module, Role, User
from security.permissions import (
    extract_user_context,
    require_update_grade,
    require_view_module_grades,
    require_view_student_grades,
)


@contextmanager
def _session_scope(session: Session | None, *, commit: bool = False):
    if session is not None:
        yield session
        if commit:
            session.flush()
        return
    with SessionLocal() as db:
        try:
            yield db
            if commit:
                db.commit()
        except Exception:
            if commit:
                db.rollback()
            raise


def _grade_to_dict(grade: Grade) -> dict:
    module = grade.module
    student = grade.student
    return {
        "grade_id": grade.id,
        "student_id": student.id,
        "student_name": student.full_name,
        "student_code": student.student_code,
        "module_code": module.code,
        "module_name": module.name,
        "semester": module.semester,
        "credits": module.credits,
        "cc_score": grade.cc_score,
        "tp_score": grade.tp_score,
        "exam_score": grade.exam_score,
        "weights": {
            "cc": module.cc_weight,
            "tp": module.tp_weight,
            "exam": module.exam_weight,
        },
        "final_score": grade.final_score,
        "published_at": grade.published_at.isoformat() if grade.published_at else None,
        "updated_at": grade.updated_at.isoformat() if grade.updated_at else None,
    }


def _validate_score(name: str, value: float | None) -> None:
    if value is not None and not (0.0 <= float(value) <= 20.0):
        raise ValueError(f"La note '{name}' doit être comprise entre 0 et 20 (reçu : {value}).")


def get_student_grades(
    user: dict | User | None,
    student_id: int | None = None,
    module_code: str | None = None,
    session: Session | None = None,
) -> dict:
    """Return grades for a student.

    - Students can read only their own grades (``student_id`` defaults to themselves).
    - Scolarité can read any student's grades.
    - Teachers are denied here and should use ``get_module_grades`` for their own modules.
    """
    ctx = extract_user_context(user)
    target_id = ctx.id if student_id is None else int(student_id)
    require_view_student_grades(user, target_id)

    with _session_scope(session) as db:
        student = db.get(User, target_id)
        if student is None or student.role != Role.STUDENT:
            raise ValueError(f"Étudiant introuvable (id={target_id}).")

        stmt = (
            select(Grade)
            .options(joinedload(Grade.module), joinedload(Grade.student))
            .join(Module, Grade.module_id == Module.id)
            .where(Grade.student_id == target_id)
            .order_by(Module.code)
        )
        if module_code:
            stmt = stmt.where(Module.code == module_code.strip().upper())

        grades = list(db.scalars(stmt).all())
        items = [_grade_to_dict(g) for g in grades]
        completed = [g.final_score for g in grades if g.final_score is not None]
        average = round(sum(completed) / len(completed), 2) if completed else None

        return {
            "student_id": student.id,
            "student_name": student.full_name,
            "student_code": student.student_code,
            "grades": items,
            "average": average,
            "count": len(items),
        }


def get_module_grades(
    user: dict | User | None,
    module_code: str,
    session: Session | None = None,
) -> dict:
    """Return all grades for a module (assigned teacher or scolarité only)."""
    extract_user_context(user)
    code = (module_code or "").strip().upper()
    if not code:
        raise ValueError("Le code du module est obligatoire.")

    with _session_scope(session) as db:
        module = db.scalar(select(Module).where(Module.code == code))
        if module is None:
            raise ValueError(f"Module introuvable : {code}.")

        require_view_module_grades(user, module.teacher_id)

        grades = list(
            db.scalars(
                select(Grade)
                .options(joinedload(Grade.module), joinedload(Grade.student))
                .join(User, Grade.student_id == User.id)
                .where(Grade.module_id == module.id)
                .order_by(User.full_name)
            ).all()
        )
        items = [_grade_to_dict(g) for g in grades]
        completed = [g.final_score for g in grades if g.final_score is not None]
        return {
            "module_code": module.code,
            "module_name": module.name,
            "semester": module.semester,
            "grades": items,
            "module_average": round(sum(completed) / len(completed), 2) if completed else None,
            "count": len(items),
        }


def update_grade(
    user: dict | User | None,
    student_id: int,
    module_code: str,
    *,
    cc_score: float | None = None,
    tp_score: float | None = None,
    exam_score: float | None = None,
    publish: bool = False,
    session: Session | None = None,
) -> dict:
    """Update official grades for a student/module (scolarité only, per PRO-03)."""
    require_update_grade(user)

    code = (module_code or "").strip().upper()
    if not code:
        raise ValueError("Le code du module est obligatoire.")
    if cc_score is None and tp_score is None and exam_score is None and not publish:
        raise ValueError("Aucune note à mettre à jour.")

    _validate_score("cc_score", cc_score)
    _validate_score("tp_score", tp_score)
    _validate_score("exam_score", exam_score)

    with _session_scope(session, commit=True) as db:
        student = db.get(User, int(student_id))
        if student is None or student.role != Role.STUDENT:
            raise ValueError(f"Étudiant introuvable (id={student_id}).")

        module = db.scalar(select(Module).where(Module.code == code))
        if module is None:
            raise ValueError(f"Module introuvable : {code}.")

        grade = db.scalar(
            select(Grade)
            .options(joinedload(Grade.module), joinedload(Grade.student))
            .where(Grade.student_id == student.id, Grade.module_id == module.id)
        )
        if grade is None:
            grade = Grade(student_id=student.id, module_id=module.id)
            db.add(grade)
            db.flush()
            grade = db.scalar(
                select(Grade)
                .options(joinedload(Grade.module), joinedload(Grade.student))
                .where(Grade.id == grade.id)
            )
            assert grade is not None

        if cc_score is not None:
            grade.cc_score = float(cc_score)
        if tp_score is not None:
            grade.tp_score = float(tp_score)
        if exam_score is not None:
            grade.exam_score = float(exam_score)
        if publish:
            grade.published_at = datetime.now(timezone.utc)

        db.flush()
        return _grade_to_dict(grade)
