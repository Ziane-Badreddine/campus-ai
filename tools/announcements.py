"""Announcements business tool (aligned with PRO-05)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from database.connection import SessionLocal
from database.models import (
    Announcement,
    AnnouncementAudience,
    AnnouncementStatus,
    Enrollment,
    Module,
    Role,
    User,
)
from security.permissions import (
    require_authenticated,
    require_delete_announcement,
    require_edit_announcement,
    require_moderate_announcement,
    require_publish_announcement,
)

MAX_TITLE_LENGTH = 100
MAX_DISPLAY_DAYS = 30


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


def _parse_audience(raw: str | AnnouncementAudience) -> AnnouncementAudience:
    if isinstance(raw, AnnouncementAudience):
        return raw
    try:
        return AnnouncementAudience(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(a.value for a in AnnouncementAudience)
        raise ValueError(f"Public cible invalide : {raw!r}. Valeurs acceptées : {valid}.") from exc


def _parse_status(raw: str | AnnouncementStatus) -> AnnouncementStatus:
    if isinstance(raw, AnnouncementStatus):
        return raw
    try:
        return AnnouncementStatus(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(s.value for s in AnnouncementStatus)
        raise ValueError(f"Statut invalide : {raw!r}. Valeurs acceptées : {valid}.") from exc


def _parse_date(raw: str | date | None, default: date) -> date:
    if raw is None:
        return default
    if isinstance(raw, date):
        return raw
    try:
        return date.fromisoformat(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"Date invalide : {raw!r}. Format attendu : YYYY-MM-DD.") from exc


def _announcement_to_dict(announcement: Announcement) -> dict:
    return {
        "id": announcement.id,
        "author_id": announcement.author_id,
        "author_name": announcement.author.full_name if announcement.author else None,
        "title": announcement.title,
        "body": announcement.body,
        "audience_type": announcement.audience_type.value,
        "audience_value": announcement.audience_value,
        "is_urgent": announcement.is_urgent,
        "status": announcement.status.value,
        "starts_at": announcement.starts_at.isoformat(),
        "ends_at": announcement.ends_at.isoformat(),
    }


def _validate_content(title: str, body: str, starts_at: date, ends_at: date) -> tuple[str, str]:
    clean_title = (title or "").strip()
    clean_body = (body or "").strip()
    if not clean_title:
        raise ValueError("Le titre est obligatoire.")
    if len(clean_title) > MAX_TITLE_LENGTH:
        raise ValueError(f"Le titre ne doit pas dépasser {MAX_TITLE_LENGTH} caractères (PRO-05).")
    if not clean_body:
        raise ValueError("Le contenu de l'annonce est obligatoire.")
    if ends_at < starts_at:
        raise ValueError("La date de fin doit être postérieure ou égale à la date de début.")
    if (ends_at - starts_at) > timedelta(days=MAX_DISPLAY_DAYS):
        raise ValueError(f"La durée d'affichage maximale est de {MAX_DISPLAY_DAYS} jours (PRO-05).")
    return clean_title, clean_body


def list_announcements(
    user: dict | User | None,
    *,
    audience_type: str | AnnouncementAudience | None = None,
    audience_value: str | None = None,
    include_non_published: bool = False,
    session: Session | None = None,
) -> dict:
    """List announcements visible to the authenticated user."""
    ctx = require_authenticated(user)
    audience_filter = _parse_audience(audience_type) if audience_type is not None else None
    clean_value = (audience_value or "").strip().upper() or None

    with _session_scope(session) as db:
        stmt = (
            select(Announcement)
            .options(joinedload(Announcement.author))
            .order_by(Announcement.is_urgent.desc(), Announcement.starts_at.desc(), Announcement.id.desc())
        )
        if not (include_non_published and ctx.role == Role.SCOLARITE):
            stmt = stmt.where(Announcement.status == AnnouncementStatus.PUBLIEE)
        if audience_filter is not None:
            stmt = stmt.where(Announcement.audience_type == audience_filter)
        if clean_value is not None:
            stmt = stmt.where(Announcement.audience_value == clean_value)

        announcements = list(db.scalars(stmt).all())

        # Filter student visibility to matching audience
        if ctx.role == Role.STUDENT:
            student = db.get(User, ctx.id)
            enrolled_codes = set(
                db.scalars(
                    select(Module.code)
                    .join(Enrollment, Enrollment.module_id == Module.id)
                    .where(Enrollment.student_id == ctx.id)
                ).all()
            )
            filtered: list[Announcement] = []
            for ann in announcements:
                if ann.audience_type == AnnouncementAudience.TOUS:
                    filtered.append(ann)
                elif ann.audience_type == AnnouncementAudience.MODULE and ann.audience_value in enrolled_codes:
                    filtered.append(ann)
                elif student and ann.audience_type == AnnouncementAudience.FILIERE and (
                    (ann.audience_value or "").upper() == (student.filiere or "").upper()
                ):
                    filtered.append(ann)
                elif student and ann.audience_type == AnnouncementAudience.GROUPE and (
                    (ann.audience_value or "").upper() == (student.group_name or "").upper()
                ):
                    filtered.append(ann)
            announcements = filtered

        items = [_announcement_to_dict(a) for a in announcements]
        return {"announcements": items, "count": len(items)}


def publish_announcement(
    user: dict | User | None,
    title: str,
    body: str,
    audience_type: str | AnnouncementAudience,
    *,
    audience_value: str | None = None,
    is_urgent: bool = False,
    starts_at: str | date | None = None,
    ends_at: str | date | None = None,
    session: Session | None = None,
) -> dict:
    """Publish an announcement following PRO-05 rules."""
    aud = _parse_audience(audience_type)
    today = date.today()
    start_date = _parse_date(starts_at, today)
    end_date = _parse_date(ends_at, start_date + timedelta(days=7))
    clean_title, clean_body = _validate_content(title, body, start_date, end_date)
    clean_value = (audience_value or "").strip().upper() or None

    if aud != AnnouncementAudience.TOUS and not clean_value:
        raise ValueError(f"La valeur cible est obligatoire pour le public '{aud.value}'.")
    if aud == AnnouncementAudience.TOUS:
        clean_value = None

    with _session_scope(session, commit=True) as db:
        teaches_module = False
        if aud == AnnouncementAudience.MODULE:
            module = db.scalar(select(Module).where(Module.code == clean_value))
            if module is None:
                raise ValueError(f"Module introuvable : {clean_value}.")
            ctx_check = require_authenticated(user)
            teaches_module = module.teacher_id == ctx_check.id

        ctx = require_publish_announcement(user, aud, teaches_target_module=teaches_module)

        # PRO-05: teacher broadcasts to filière/tous require scolarité validation
        if ctx.role == Role.TEACHER and aud in (AnnouncementAudience.FILIERE, AnnouncementAudience.TOUS):
            status = AnnouncementStatus.EN_ATTENTE
        else:
            status = AnnouncementStatus.PUBLIEE

        announcement = Announcement(
            author_id=ctx.id,
            title=clean_title,
            body=clean_body,
            audience_type=aud,
            audience_value=clean_value,
            is_urgent=bool(is_urgent),
            status=status,
            starts_at=start_date,
            ends_at=end_date,
        )
        db.add(announcement)
        db.flush()
        loaded = db.scalar(
            select(Announcement)
            .options(joinedload(Announcement.author))
            .where(Announcement.id == announcement.id)
        )
        assert loaded is not None
        return _announcement_to_dict(loaded)


def update_announcement(
    user: dict | User | None,
    announcement_id: int,
    *,
    title: str | None = None,
    body: str | None = None,
    is_urgent: bool | None = None,
    session: Session | None = None,
) -> dict:
    """Edit an announcement (author while active, or scolarité)."""
    with _session_scope(session, commit=True) as db:
        ann = db.scalar(
            select(Announcement)
            .options(joinedload(Announcement.author))
            .where(Announcement.id == int(announcement_id))
        )
        if ann is None:
            raise ValueError(f"Annonce introuvable (id={announcement_id}).")

        require_edit_announcement(user, ann.author_id)
        new_title = ann.title if title is None else title
        new_body = ann.body if body is None else body
        clean_title, clean_body = _validate_content(new_title, new_body, ann.starts_at, ann.ends_at)
        ann.title = clean_title
        ann.body = clean_body
        if is_urgent is not None:
            ann.is_urgent = bool(is_urgent)
        db.flush()
        return _announcement_to_dict(ann)


def delete_announcement(
    user: dict | User | None,
    announcement_id: int,
    session: Session | None = None,
) -> dict:
    """Delete an announcement (per PRO-05, scolarité only for filière/tous broadcasts)."""
    with _session_scope(session, commit=True) as db:
        ann = db.scalar(
            select(Announcement)
            .options(joinedload(Announcement.author))
            .where(Announcement.id == int(announcement_id))
        )
        if ann is None:
            raise ValueError(f"Annonce introuvable (id={announcement_id}).")

        require_delete_announcement(user, ann.author_id, ann.audience_type)
        snapshot = _announcement_to_dict(ann)
        db.delete(ann)
        db.flush()
        return {"deleted": True, "announcement": snapshot}


def moderate_announcement(
    user: dict | User | None,
    announcement_id: int,
    new_status: str | AnnouncementStatus,
    session: Session | None = None,
) -> dict:
    """Approve (``publiee``) or hide (``masquee``) an announcement (scolarité only, per PRO-05)."""
    require_moderate_announcement(user)
    target = _parse_status(new_status)

    with _session_scope(session, commit=True) as db:
        ann = db.scalar(
            select(Announcement)
            .options(joinedload(Announcement.author))
            .where(Announcement.id == int(announcement_id))
        )
        if ann is None:
            raise ValueError(f"Annonce introuvable (id={announcement_id}).")

        ann.status = target
        db.flush()
        return _announcement_to_dict(ann)
