"""Room booking business tool (aligned with PRO-02)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from database.connection import SessionLocal
from database.models import (
    Module,
    Role,
    Room,
    RoomBooking,
    RoomBookingStatus,
    RoomType,
    User,
)
from security.permissions import (
    require_authenticated,
    require_book_room,
    require_cancel_booking,
    require_review_booking,
)

OPENING_TIME = time(7, 30)
CLOSING_TIME = time(19, 0)
MAX_DURATION = timedelta(hours=4)
MIN_ADVANCE_STANDARD = timedelta(hours=48)
ACTIVE_BOOKING_STATUSES = (RoomBookingStatus.EN_ATTENTE, RoomBookingStatus.CONFIRMEE)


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


def _parse_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(
                f"Date/heure invalide : {value!r}. Utilisez le format ISO (ex. 2027-01-15T10:00)."
            ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _room_to_dict(room: Room) -> dict:
    return {
        "id": room.id,
        "code": room.code,
        "room_type": room.room_type.value,
        "capacity": room.capacity,
    }


def _booking_to_dict(booking: RoomBooking) -> dict:
    return {
        "id": booking.id,
        "room_code": booking.room.code if booking.room else None,
        "room_type": booking.room.room_type.value if booking.room else None,
        "requester_id": booking.requester_id,
        "requester_name": booking.requester.full_name if booking.requester else None,
        "module_code": booking.module.code if booking.module else None,
        "purpose": booking.purpose,
        "expected_participants": booking.expected_participants,
        "start_time": _as_utc(booking.start_time).isoformat(),
        "end_time": _as_utc(booking.end_time).isoformat(),
        "status": booking.status.value,
    }


def _find_conflicts(
    db: Session,
    room_id: int,
    start_dt: datetime,
    end_dt: datetime,
    *,
    exclude_booking_id: int | None = None,
) -> list[RoomBooking]:
    stmt = (
        select(RoomBooking)
        .options(joinedload(RoomBooking.room), joinedload(RoomBooking.requester), joinedload(RoomBooking.module))
        .where(
            RoomBooking.room_id == room_id,
            RoomBooking.status.in_(ACTIVE_BOOKING_STATUSES),
            RoomBooking.start_time < end_dt,
            RoomBooking.end_time > start_dt,
        )
        .order_by(RoomBooking.start_time)
    )
    if exclude_booking_id is not None:
        stmt = stmt.where(RoomBooking.id != exclude_booking_id)
    return list(db.scalars(stmt).all())


def _validate_slot(start_dt: datetime, end_dt: datetime) -> None:
    if end_dt <= start_dt:
        raise ValueError("L'heure de fin doit être postérieure à l'heure de début.")
    if start_dt.date() != end_dt.date():
        raise ValueError("La réservation doit commencer et finir le même jour (PRO-02).")
    if end_dt - start_dt > MAX_DURATION:
        raise ValueError("La durée maximale d'une réservation est de 4 heures consécutives (PRO-02).")
    if start_dt.time() < OPENING_TIME or end_dt.time() > CLOSING_TIME:
        raise ValueError("Les réservations sont autorisées uniquement entre 07h30 et 19h00 (PRO-02).")


def list_rooms(
    user: dict | User | None,
    *,
    room_type: str | RoomType | None = None,
    min_capacity: int | None = None,
    session: Session | None = None,
) -> dict:
    """List rooms available on campus (accessible to any authenticated user)."""
    require_authenticated(user)
    type_filter = None
    if room_type is not None:
        if isinstance(room_type, RoomType):
            type_filter = room_type
        else:
            try:
                type_filter = RoomType(str(room_type).strip().lower())
            except ValueError as exc:
                valid = ", ".join(t.value for t in RoomType)
                raise ValueError(f"Type de salle invalide : {room_type!r}. Valeurs : {valid}.") from exc

    with _session_scope(session) as db:
        stmt = select(Room).order_by(Room.capacity.desc(), Room.code)
        if type_filter is not None:
            stmt = stmt.where(Room.room_type == type_filter)
        if min_capacity is not None:
            stmt = stmt.where(Room.capacity >= int(min_capacity))
        items = [_room_to_dict(r) for r in db.scalars(stmt).all()]
        return {"rooms": items, "count": len(items)}


def check_room_availability(
    user: dict | User | None,
    room_code: str,
    start_time: str | datetime,
    end_time: str | datetime,
    session: Session | None = None,
) -> dict:
    """Check whether a room is free for a given time slot."""
    require_authenticated(user)
    code = (room_code or "").strip().upper()
    start_dt = _parse_datetime(start_time)
    end_dt = _parse_datetime(end_time)
    _validate_slot(start_dt, end_dt)

    with _session_scope(session) as db:
        room = db.scalar(select(Room).where(Room.code == code))
        if room is None:
            raise ValueError(f"Salle introuvable : {code}.")

        conflicts = _find_conflicts(db, room.id, start_dt, end_dt)
        return {
            "room": _room_to_dict(room),
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat(),
            "available": len(conflicts) == 0,
            "conflicts": [_booking_to_dict(c) for c in conflicts],
        }


def book_room(
    user: dict | User | None,
    room_code: str,
    start_time: str | datetime,
    end_time: str | datetime,
    purpose: str,
    expected_participants: int,
    *,
    module_code: str | None = None,
    enforce_advance_notice: bool = True,
    now: datetime | None = None,
    session: Session | None = None,
) -> dict:
    """Submit a room booking request (teachers and scolarité only, per PRO-02)."""
    ctx = require_book_room(user)
    code = (room_code or "").strip().upper()
    clean_purpose = (purpose or "").strip()
    if not clean_purpose:
        raise ValueError("Le motif de la réservation est obligatoire.")
    participants = int(expected_participants)
    if participants <= 0:
        raise ValueError("Le nombre de participants doit être strictement positif.")

    start_dt = _parse_datetime(start_time)
    end_dt = _parse_datetime(end_time)
    _validate_slot(start_dt, end_dt)

    reference_now = _as_utc(now) if now is not None else datetime.now(timezone.utc)
    if enforce_advance_notice and (start_dt - reference_now) < MIN_ADVANCE_STANDARD:
        raise ValueError("La demande doit être faite au moins 48 heures à l'avance (PRO-02).")

    with _session_scope(session, commit=True) as db:
        room = db.scalar(select(Room).where(Room.code == code))
        if room is None:
            raise ValueError(f"Salle introuvable : {code}.")

        if participants > room.capacity:
            raise ValueError(
                f"Capacité dépassée : la salle {room.code} accueille {room.capacity} personnes "
                f"({participants} demandées)."
            )

        module_id = None
        if module_code:
            mod = db.scalar(select(Module).where(Module.code == module_code.strip().upper()))
            if mod is None:
                raise ValueError(f"Module introuvable : {module_code}.")
            module_id = mod.id

        conflicts = _find_conflicts(db, room.id, start_dt, end_dt)
        if conflicts:
            raise ValueError(f"La salle {room.code} est déjà réservée sur ce créneau.")

        status = (
            RoomBookingStatus.CONFIRMEE
            if ctx.role == Role.SCOLARITE
            else RoomBookingStatus.EN_ATTENTE
        )
        booking = RoomBooking(
            room_id=room.id,
            requester_id=ctx.id,
            module_id=module_id,
            purpose=clean_purpose,
            expected_participants=participants,
            start_time=start_dt,
            end_time=end_dt,
            status=status,
        )
        db.add(booking)
        db.flush()

        loaded = db.scalar(
            select(RoomBooking)
            .options(joinedload(RoomBooking.room), joinedload(RoomBooking.requester), joinedload(RoomBooking.module))
            .where(RoomBooking.id == booking.id)
        )
        assert loaded is not None
        result = _booking_to_dict(loaded)
        if room.room_type in (RoomType.AMPHI, RoomType.CONFERENCE) and ctx.role != Role.SCOLARITE:
            result["note"] = (
                "Pour un événement en amphi ou salle de conférences, prévoir 10 jours ouvrables "
                "d'avance et la validation du directeur (PRO-02)."
            )
        return result


def list_bookings(
    user: dict | User | None,
    *,
    room_code: str | None = None,
    mine_only: bool = False,
    session: Session | None = None,
) -> dict:
    """List room bookings (teachers see their own by default if ``mine_only=True``; scolarité sees all)."""
    ctx = require_authenticated(user)
    with _session_scope(session) as db:
        stmt = (
            select(RoomBooking)
            .options(joinedload(RoomBooking.room), joinedload(RoomBooking.requester), joinedload(RoomBooking.module))
            .order_by(RoomBooking.start_time.asc())
        )
        if room_code:
            stmt = stmt.join(Room, RoomBooking.room_id == Room.id).where(Room.code == room_code.strip().upper())
        if mine_only or ctx.role == Role.STUDENT:
            # Students have no personal bookings (or can't inspect other users' pending requests)
            if ctx.role == Role.STUDENT:
                stmt = stmt.where(RoomBooking.status == RoomBookingStatus.CONFIRMEE)
            else:
                stmt = stmt.where(RoomBooking.requester_id == ctx.id)

        items = [_booking_to_dict(b) for b in db.scalars(stmt).all()]
        return {"bookings": items, "count": len(items)}


def cancel_booking(
    user: dict | User | None,
    booking_id: int,
    *,
    enforce_notice: bool = False,
    now: datetime | None = None,
    session: Session | None = None,
) -> dict:
    """Cancel a room booking (requester or scolarité)."""
    with _session_scope(session, commit=True) as db:
        booking = db.scalar(
            select(RoomBooking)
            .options(joinedload(RoomBooking.room), joinedload(RoomBooking.requester), joinedload(RoomBooking.module))
            .where(RoomBooking.id == int(booking_id))
        )
        if booking is None:
            raise ValueError(f"Réservation introuvable (id={booking_id}).")

        ctx = require_cancel_booking(user, booking.requester_id)
        if booking.status in (RoomBookingStatus.ANNULEE, RoomBookingStatus.REFUSEE):
            raise ValueError(f"Réservation déjà au statut '{booking.status.value}'.")

        if enforce_notice and ctx.role != Role.SCOLARITE:
            reference_now = _as_utc(now) if now is not None else datetime.now(timezone.utc)
            if _as_utc(booking.start_time) - reference_now < timedelta(hours=24):
                raise ValueError("Une annulation doit être faite au moins 24 heures à l'avance (PRO-02).")

        booking.status = RoomBookingStatus.ANNULEE
        db.flush()
        return _booking_to_dict(booking)


def review_booking(
    user: dict | User | None,
    booking_id: int,
    decision: str,
    session: Session | None = None,
) -> dict:
    """Confirm or refuse a pending booking (scolarité only, per PRO-02)."""
    require_review_booking(user)
    normalized = (decision or "").strip().lower()
    mapping = {
        "confirmee": RoomBookingStatus.CONFIRMEE,
        "confirm": RoomBookingStatus.CONFIRMEE,
        "refusee": RoomBookingStatus.REFUSEE,
        "refuse": RoomBookingStatus.REFUSEE,
    }
    if normalized not in mapping:
        raise ValueError("Décision invalide : utilisez 'confirmee' ou 'refusee'.")
    target_status = mapping[normalized]

    with _session_scope(session, commit=True) as db:
        booking = db.scalar(
            select(RoomBooking)
            .options(joinedload(RoomBooking.room), joinedload(RoomBooking.requester), joinedload(RoomBooking.module))
            .where(RoomBooking.id == int(booking_id))
        )
        if booking is None:
            raise ValueError(f"Réservation introuvable (id={booking_id}).")
        if booking.status != RoomBookingStatus.EN_ATTENTE:
            raise ValueError(f"Seule une réservation 'en_attente' peut être traitée (actuel : {booking.status.value}).")

        if target_status == RoomBookingStatus.CONFIRMEE:
            conflicts = _find_conflicts(
                db,
                booking.room_id,
                _as_utc(booking.start_time),
                _as_utc(booking.end_time),
                exclude_booking_id=booking.id,
            )
            if conflicts:
                raise ValueError("Impossible de confirmer : conflit avec une autre réservation.")

        booking.status = target_status
        db.flush()
        return _booking_to_dict(booking)
