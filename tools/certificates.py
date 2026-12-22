"""Certificate request business tool (aligned with PRO-01)."""

from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

import config
from database.connection import SessionLocal
from database.models import (
    CertificateRequest,
    CertificateStatus,
    CertificateType,
    Role,
    User,
)
from security.permissions import (
    extract_user_context,
    require_cancel_certificate,
    require_request_certificate,
    require_role,
    require_validate_certificate,
    require_view_certificate,
)

# Delivery delays (business days / hours) documented in PRO-01
DELIVERY_DELAYS: dict[CertificateType, str] = {
    CertificateType.ATTESTATION_SCOLARITE: "48 heures (2 jours ouvrables)",
    CertificateType.RELEVE_NOTES: "3 jours ouvrables",
    CertificateType.ATTESTATION_REUSSITE: "5 jours ouvrables après signature du PV",
    CertificateType.ATTESTATION_STAGE: "7 jours ouvrables (convention signée requise)",
}

# Quotas documented in PRO-01 (active/non-cancelled requests)
QUOTAS: dict[CertificateType, tuple[str, int]] = {
    CertificateType.ATTESTATION_SCOLARITE: ("semester", 3),
    CertificateType.RELEVE_NOTES: ("academic_year", 2),
}

ALLOWED_TRANSITIONS: dict[CertificateStatus, set[CertificateStatus]] = {
    CertificateStatus.EN_ATTENTE: {
        CertificateStatus.VALIDEE,
        CertificateStatus.REFUSEE,
        CertificateStatus.ANNULEE,
    },
    CertificateStatus.VALIDEE: {CertificateStatus.PRETE, CertificateStatus.REFUSEE},
    CertificateStatus.PRETE: set(),
    CertificateStatus.ANNULEE: set(),
    CertificateStatus.REFUSEE: set(),
}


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


def _parse_doc_type(raw: str | CertificateType) -> CertificateType:
    if isinstance(raw, CertificateType):
        return raw
    try:
        return CertificateType(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(t.value for t in CertificateType)
        raise ValueError(f"Type de document invalide : {raw!r}. Valeurs acceptées : {valid}.") from exc


def _parse_status(raw: str | CertificateStatus) -> CertificateStatus:
    if isinstance(raw, CertificateStatus):
        return raw
    try:
        return CertificateStatus(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(s.value for s in CertificateStatus)
        raise ValueError(f"Statut invalide : {raw!r}. Valeurs acceptées : {valid}.") from exc


def _cert_to_dict(cert: CertificateRequest) -> dict:
    return {
        "id": cert.id,
        "student_id": cert.student_id,
        "student_name": cert.student.full_name if cert.student else None,
        "student_code": cert.student.student_code if cert.student else None,
        "doc_type": cert.doc_type.value,
        "recipient": cert.recipient,
        "semester": cert.semester,
        "academic_year": cert.academic_year,
        "justification": cert.justification,
        "status": cert.status.value,
        "estimated_delay": DELIVERY_DELAYS[cert.doc_type],
        "created_at": cert.created_at.isoformat() if cert.created_at else None,
        "updated_at": cert.updated_at.isoformat() if cert.updated_at else None,
    }


def request_certificate(
    user: dict | User | None,
    doc_type: str | CertificateType,
    recipient: str,
    *,
    semester: str | None = None,
    academic_year: str | None = None,
    justification: str | None = None,
    session: Session | None = None,
) -> dict:
    """Create a certificate request for the authenticated student (PRO-01)."""
    ctx = require_request_certificate(user)
    parsed_type = _parse_doc_type(doc_type)
    clean_recipient = (recipient or "").strip()
    if not clean_recipient:
        raise ValueError("L'organisme destinataire est obligatoire (ex. bourse, banque, entreprise).")

    target_semester = (semester or config.CURRENT_SEMESTER).strip().upper()
    target_year = (academic_year or config.CURRENT_ACADEMIC_YEAR).strip()
    clean_justification = (justification or "").strip() or None

    with _session_scope(session, commit=True) as db:
        student = db.get(User, ctx.id)
        if student is None:
            raise ValueError("Compte étudiant introuvable.")

        # PRO-01 eligibility checks
        if not student.is_registered:
            raise ValueError("Demande refusée : l'étudiant n'est pas inscrit administrativement pour l'année en cours.")
        if student.has_disciplinary_hold:
            raise ValueError("Demande refusée : une procédure disciplinaire est en cours sur ce dossier.")

        # PRO-01 quota checks
        if parsed_type in QUOTAS:
            scope, limit = QUOTAS[parsed_type]
            count_stmt = select(func.count(CertificateRequest.id)).where(
                CertificateRequest.student_id == student.id,
                CertificateRequest.doc_type == parsed_type,
                CertificateRequest.academic_year == target_year,
                CertificateRequest.status.not_in((CertificateStatus.ANNULEE, CertificateStatus.REFUSEE)),
            )
            if scope == "semester":
                count_stmt = count_stmt.where(CertificateRequest.semester == target_semester)
            used = db.scalar(count_stmt) or 0
            if used >= limit and not clean_justification:
                period_label = "ce semestre" if scope == "semester" else "cette année universitaire"
                raise ValueError(
                    f"Quota atteint ({used}/{limit} pour {period_label}). "
                    "Une justification est obligatoire pour toute demande supplémentaire (PRO-01)."
                )

        cert = CertificateRequest(
            student_id=student.id,
            doc_type=parsed_type,
            recipient=clean_recipient,
            semester=target_semester,
            academic_year=target_year,
            justification=clean_justification,
            status=CertificateStatus.EN_ATTENTE,
        )
        db.add(cert)
        db.flush()
        loaded = db.scalar(
            select(CertificateRequest)
            .options(joinedload(CertificateRequest.student))
            .where(CertificateRequest.id == cert.id)
        )
        assert loaded is not None
        return _cert_to_dict(loaded)


def list_certificates(
    user: dict | User | None,
    *,
    student_id: int | None = None,
    status: str | CertificateStatus | None = None,
    session: Session | None = None,
) -> dict:
    """List certificate requests (own for students; all for scolarité)."""
    ctx = require_role(user, (Role.STUDENT, Role.SCOLARITE))
    status_filter = _parse_status(status) if status is not None else None

    if ctx.role == Role.STUDENT:
        target_student_id = ctx.id if student_id is None else int(student_id)
        require_view_certificate(user, target_student_id)
    else:
        target_student_id = int(student_id) if student_id is not None else None

    with _session_scope(session) as db:
        stmt = (
            select(CertificateRequest)
            .options(joinedload(CertificateRequest.student))
            .order_by(CertificateRequest.created_at.desc(), CertificateRequest.id.desc())
        )
        if target_student_id is not None:
            stmt = stmt.where(CertificateRequest.student_id == target_student_id)
        if status_filter is not None:
            stmt = stmt.where(CertificateRequest.status == status_filter)

        items = [_cert_to_dict(c) for c in db.scalars(stmt).all()]
        return {"requests": items, "count": len(items)}


def cancel_certificate(
    user: dict | User | None,
    request_id: int,
    session: Session | None = None,
) -> dict:
    """Cancel a certificate request.

    Per PRO-01, students can cancel only their own requests while ``en_attente``.
    """
    ctx = extract_user_context(user)
    with _session_scope(session, commit=True) as db:
        cert = db.scalar(
            select(CertificateRequest)
            .options(joinedload(CertificateRequest.student))
            .where(CertificateRequest.id == int(request_id))
        )
        if cert is None:
            raise ValueError(f"Demande d'attestation introuvable (id={request_id}).")

        require_cancel_certificate(user, cert.student_id)

        if ctx.role == Role.STUDENT and cert.status != CertificateStatus.EN_ATTENTE:
            raise ValueError(
                f"Impossible d'annuler une demande au statut '{cert.status.value}' : "
                "seule la scolarité peut modifier une demande déjà traitée (PRO-01)."
            )
        if cert.status in (CertificateStatus.PRETE, CertificateStatus.ANNULEE, CertificateStatus.REFUSEE):
            raise ValueError(f"Impossible d'annuler une demande au statut '{cert.status.value}'.")

        cert.status = CertificateStatus.ANNULEE
        db.flush()
        return _cert_to_dict(cert)


def update_certificate_status(
    user: dict | User | None,
    request_id: int,
    new_status: str | CertificateStatus,
    session: Session | None = None,
) -> dict:
    """Transition a certificate request status (scolarité only, per PRO-01)."""
    require_validate_certificate(user)
    target_status = _parse_status(new_status)

    with _session_scope(session, commit=True) as db:
        cert = db.scalar(
            select(CertificateRequest)
            .options(joinedload(CertificateRequest.student))
            .where(CertificateRequest.id == int(request_id))
        )
        if cert is None:
            raise ValueError(f"Demande d'attestation introuvable (id={request_id}).")

        allowed = ALLOWED_TRANSITIONS.get(cert.status, set())
        if target_status not in allowed:
            raise ValueError(
                f"Transition invalide de '{cert.status.value}' vers '{target_status.value}'."
            )

        cert.status = target_status
        db.flush()
        return _cert_to_dict(cert)
