"""Backend-enforced RBAC and resource-ownership guards.

All business tools MUST call these helpers before reading or mutating protected data.
Never rely solely on LLM prompts for authorization.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from database.models import AnnouncementAudience, Role, User


class AuthorizationError(PermissionError):
    """Raised when an authenticated user lacks permission for an action."""


@dataclass(frozen=True)
class UserContext:
    id: int
    role: Role
    email: str = ""
    full_name: str = ""


def _parse_role(raw_role: object) -> Role:
    if isinstance(raw_role, Role):
        return raw_role
    try:
        return Role(str(raw_role).strip().lower())
    except ValueError as exc:
        raise AuthorizationError(f"Rôle invalide : {raw_role!r}.") from exc


def extract_user_context(user: dict | User | None) -> UserContext:
    """Normalize a public user dict or ORM ``User`` into a validated ``UserContext``."""
    if user is None:
        raise AuthorizationError("Authentification requise.")

    if isinstance(user, User):
        user_id = user.id
        role = _parse_role(user.role)
        email = user.email or ""
        full_name = user.full_name or ""
    elif isinstance(user, dict):
        if "id" not in user or "role" not in user:
            raise AuthorizationError("Session utilisateur invalide.")
        user_id = int(user["id"])
        role = _parse_role(user["role"])
        email = str(user.get("email", ""))
        full_name = str(user.get("full_name", ""))
    else:
        raise AuthorizationError("Session utilisateur invalide.")

    return UserContext(id=user_id, role=role, email=email, full_name=full_name)


def require_authenticated(user: dict | User | None) -> UserContext:
    """Ensure a valid authenticated user is present."""
    return extract_user_context(user)


def require_role(user: dict | User | None, allowed_roles: Iterable[Role]) -> UserContext:
    """Ensure the user has one of ``allowed_roles``."""
    ctx = extract_user_context(user)
    allowed = set(allowed_roles)
    if ctx.role not in allowed:
        raise AuthorizationError(
            f"Accès refusé : le rôle '{ctx.role.value}' n'est pas autorisé pour cette action."
        )
    return ctx


# ---------------------------------------------------------------------- grades (PRO-03)

def require_view_student_modules(user: dict | User | None, target_student_id: int) -> UserContext:
    """Students can view only their own enrolled modules; scolarité can view any student's."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.STUDENT and ctx.id == target_student_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez consulter que vos propres modules."
    )


def require_view_student_grades(user: dict | User | None, target_student_id: int) -> UserContext:
    """Students can view only their own grades; scolarité can view any student's grades."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.STUDENT and ctx.id == target_student_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez consulter que vos propres notes."
    )


def require_view_module_grades(user: dict | User | None, module_teacher_id: int) -> UserContext:
    """Teachers can view grades only for modules they teach; scolarité can view all."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.TEACHER and ctx.id == module_teacher_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : seuls l'enseignant responsable du module et la scolarité peuvent consulter ces notes."
    )


def require_update_grade(user: dict | User | None) -> UserContext:
    """Only scolarité can modify official grades (PRO-03)."""
    return require_role(user, (Role.SCOLARITE,))


# ---------------------------------------------------------------- certificates (PRO-01)

def require_request_certificate(user: dict | User | None) -> UserContext:
    """Only students can request their own official documents (PRO-01)."""
    return require_role(user, (Role.STUDENT,))


def require_view_certificate(user: dict | User | None, owner_student_id: int) -> UserContext:
    """Students can view only their own requests; scolarité can view all."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.STUDENT and ctx.id == owner_student_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez consulter que vos propres demandes d'attestation."
    )


def require_cancel_certificate(user: dict | User | None, owner_student_id: int) -> UserContext:
    """Students can cancel their own pending requests; scolarité can manage any."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.STUDENT and ctx.id == owner_student_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez annuler que vos propres demandes d'attestation."
    )


def require_validate_certificate(user: dict | User | None) -> UserContext:
    """Only scolarité can validate, mark ready, or refuse certificates (PRO-01)."""
    return require_role(user, (Role.SCOLARITE,))


# ---------------------------------------------------------------------- rooms (PRO-02)

def require_book_room(user: dict | User | None) -> UserContext:
    """Only teachers and scolarité can book teaching rooms directly (PRO-02)."""
    ctx = extract_user_context(user)
    if ctx.role in (Role.TEACHER, Role.SCOLARITE):
        return ctx
    raise AuthorizationError(
        "Accès refusé : les étudiants ne peuvent pas réserver directement une salle de cours "
        "(utilisez les salles de groupe de la bibliothèque, ou passez par un enseignant référent)."
    )


def require_cancel_booking(user: dict | User | None, requester_id: int) -> UserContext:
    """Requesters can cancel their own bookings; scolarité can cancel any booking."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE or ctx.id == requester_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez annuler que vos propres réservations de salle."
    )


def require_review_booking(user: dict | User | None) -> UserContext:
    """Only scolarité can confirm or refuse room bookings (PRO-02)."""
    return require_role(user, (Role.SCOLARITE,))


# -------------------------------------------------------------- announcements (PRO-05)

def require_publish_announcement(
    user: dict | User | None,
    audience_type: AnnouncementAudience,
    *,
    teaches_target_module: bool = False,
) -> UserContext:
    """Enforce PRO-05 publishing rights.

    - Students cannot publish announcements.
    - Teachers can publish immediately for their own module, or submit filière/tous
      announcements for scolarité validation.
    - Scolarité can publish any announcement directly.
    """
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.STUDENT:
        raise AuthorizationError(
            "Accès refusé : les étudiants ne peuvent pas publier d'annonces (PRO-05)."
        )
    if audience_type == AnnouncementAudience.MODULE and not teaches_target_module:
        raise AuthorizationError(
            "Accès refusé : un enseignant ne peut publier que pour ses propres modules."
        )
    return ctx


def require_edit_announcement(user: dict | User | None, author_id: int) -> UserContext:
    """Authors can edit their own active announcement; scolarité can edit any."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE or ctx.id == author_id:
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous ne pouvez modifier que vos propres annonces."
    )


def require_delete_announcement(
    user: dict | User | None,
    author_id: int,
    audience_type: AnnouncementAudience,
) -> UserContext:
    """Scolarité can delete any announcement; teachers cannot delete broad broadcasts (PRO-05)."""
    ctx = extract_user_context(user)
    if ctx.role == Role.SCOLARITE:
        return ctx
    if ctx.role == Role.TEACHER and ctx.id == author_id:
        if audience_type in (AnnouncementAudience.FILIERE, AnnouncementAudience.TOUS):
            raise AuthorizationError(
                "Accès refusé : seule la scolarité peut supprimer une annonce diffusée à une filière ou à tous."
            )
        return ctx
    raise AuthorizationError(
        "Accès refusé : vous n'êtes pas autorisé à supprimer cette annonce."
    )


def require_moderate_announcement(user: dict | User | None) -> UserContext:
    """Only scolarité can validate or hide announcements (PRO-05)."""
    return require_role(user, (Role.SCOLARITE,))
