"""Modules / courses business tool (aligned with course syllabi and enrollments)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from database.models import Enrollment, Module, Role, User
from security.permissions import AuthorizationError, extract_user_context, require_view_student_modules
from tools.grades import _session_scope


def _module_to_dict(module: Module, *, academic_year: str | None = None) -> dict:
    data = {
        "module_code": module.code,
        "module_name": module.name,
        "semester": module.semester,
        "credits": module.credits,
        "teacher_name": module.teacher.full_name if module.teacher else None,
        "weights": {
            "cc": module.cc_weight,
            "tp": module.tp_weight,
            "exam": module.exam_weight,
        },
    }
    if academic_year is not None:
        data["academic_year"] = academic_year
    return data


def get_my_modules(
    user: dict | User | None,
    student_id: int | None = None,
    session: Session | None = None,
) -> dict:
    """Return modules relevant to the authenticated user.

    - Students: only their own enrolled modules (``student_id`` defaults to themselves).
    - Teachers: only modules they teach (cannot inspect a student's enrollments here).
    - Scolarité: all modules, or a specific student's enrolled modules if ``student_id`` is given.
    """
    ctx = extract_user_context(user)

    with _session_scope(session) as db:
        if ctx.role == Role.STUDENT:
            target_id = ctx.id if student_id is None else int(student_id)
            require_view_student_modules(user, target_id)
            rows = list(
                db.scalars(
                    select(Enrollment)
                    .options(joinedload(Enrollment.module).joinedload(Module.teacher))
                    .join(Module, Enrollment.module_id == Module.id)
                    .where(Enrollment.student_id == target_id)
                    .order_by(Module.code)
                ).all()
            )
            items = [_module_to_dict(e.module, academic_year=e.academic_year) for e in rows]
            return {
                "scope": "enrolled",
                "student_id": target_id,
                "modules": items,
                "count": len(items),
            }

        if ctx.role == Role.TEACHER:
            if student_id is not None:
                raise AuthorizationError(
                    "Accès refusé : un enseignant ne peut consulter que ses propres modules."
                )
            modules = list(
                db.scalars(
                    select(Module)
                    .options(joinedload(Module.teacher))
                    .where(Module.teacher_id == ctx.id)
                    .order_by(Module.code)
                ).all()
            )
            items = [_module_to_dict(m) for m in modules]
            return {
                "scope": "taught",
                "teacher_id": ctx.id,
                "modules": items,
                "count": len(items),
            }

        # Scolarité
        if student_id is not None:
            target_id = int(student_id)
            student = db.get(User, target_id)
            if student is None or student.role != Role.STUDENT:
                raise ValueError(f"Étudiant introuvable (id={target_id}).")
            rows = list(
                db.scalars(
                    select(Enrollment)
                    .options(joinedload(Enrollment.module).joinedload(Module.teacher))
                    .join(Module, Enrollment.module_id == Module.id)
                    .where(Enrollment.student_id == target_id)
                    .order_by(Module.code)
                ).all()
            )
            items = [_module_to_dict(e.module, academic_year=e.academic_year) for e in rows]
            return {
                "scope": "enrolled",
                "student_id": target_id,
                "student_name": student.full_name,
                "modules": items,
                "count": len(items),
            }

        modules = list(
            db.scalars(
                select(Module)
                .options(joinedload(Module.teacher))
                .order_by(Module.code)
            ).all()
        )
        items = [_module_to_dict(m) for m in modules]
        return {
            "scope": "all",
            "modules": items,
            "count": len(items),
        }
