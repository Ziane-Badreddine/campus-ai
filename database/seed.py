"""Idempotent seed script for Campus AI demo data.

Run directly with:
    python -m database.seed
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import bcrypt
from sqlalchemy import select
from sqlalchemy.orm import Session

import config
from database.connection import SessionLocal, init_db
from database.models import (
    Announcement,
    AnnouncementAudience,
    AnnouncementStatus,
    CertificateRequest,
    CertificateStatus,
    CertificateType,
    Enrollment,
    Grade,
    Module,
    Role,
    Room,
    RoomBooking,
    RoomBookingStatus,
    RoomType,
    User,
)

# Demo passwords (for local academic presentation only)
DEMO_PASSWORD_STUDENT = "student123"
DEMO_PASSWORD_TEACHER = "teacher123"
DEMO_PASSWORD_SCOLARITE = "scolarite123"


def _hash_password(plain_password: str) -> str:
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _upsert_user(
    session: Session,
    *,
    email: str,
    password: str,
    full_name: str,
    role: Role,
    student_code: str | None = None,
    filiere: str | None = None,
    group_name: str | None = None,
    is_registered: bool = True,
    has_disciplinary_hold: bool = False,
) -> User:
    existing = session.scalar(select(User).where(User.email == email))
    if existing is not None:
        return existing
    user = User(
        email=email,
        password_hash=_hash_password(password),
        full_name=full_name,
        role=role,
        student_code=student_code,
        filiere=filiere,
        group_name=group_name,
        is_registered=is_registered,
        has_disciplinary_hold=has_disciplinary_hold,
    )
    session.add(user)
    session.flush()
    return user


def _seed_rooms(session: Session) -> dict[str, Room]:
    """Seed all rooms specified in PRO-02."""
    specs: list[tuple[str, RoomType, int]] = [
        ("A1", RoomType.AMPHI, 300),
        ("A2", RoomType.AMPHI, 200),
        ("SC1", RoomType.CONFERENCE, 120),
        *((f"T{i}", RoomType.TD, 40) for i in range(1, 13)),
        *((f"L{i}", RoomType.LAB, 30) for i in range(1, 7)),
    ]
    rooms: dict[str, Room] = {}
    for code, room_type, capacity in specs:
        room = session.scalar(select(Room).where(Room.code == code))
        if room is None:
            room = Room(code=code, room_type=room_type, capacity=capacity)
            session.add(room)
            session.flush()
        rooms[code] = room
    return rooms


def _seed_modules(session: Session, teachers: dict[str, User]) -> dict[str, Module]:
    """Seed the 4 modules matching the syllabi in documents/courses/."""
    specs = [
        ("INF101", "Algorithmique et programmation Python", "S1", 6, "s.elidrissi@horizon.example", 0.20, 0.20, 0.60),
        ("INF301", "Bases de données", "S3", 5, "k.benali@horizon.example", 0.20, 0.20, 0.60),
        ("INF401", "Réseaux informatiques", "S4", 4, "n.tazi@horizon.example", 0.20, 0.20, 0.60),
        # INF601 special weighting: project 50%, TP 20%, final exam 30%
        ("INF601", "Intelligence artificielle générative et modèles de langue", "S6", 5, "y.alaoui@horizon.example", 0.50, 0.20, 0.30),
    ]
    modules: dict[str, Module] = {}
    for code, name, semester, credits, teacher_email, cc_w, tp_w, exam_w in specs:
        module = session.scalar(select(Module).where(Module.code == code))
        if module is None:
            module = Module(
                code=code,
                name=name,
                semester=semester,
                credits=credits,
                teacher_id=teachers[teacher_email].id,
                cc_weight=cc_w,
                tp_weight=tp_w,
                exam_weight=exam_w,
            )
            session.add(module)
            session.flush()
        modules[code] = module
    return modules


def seed_database(session: Session) -> dict[str, int]:
    """Populate the database idempotently and return counts of core records."""
    # 1. Users (teachers match syllabus authors)
    teachers = {
        "s.elidrissi@horizon.example": _upsert_user(
            session,
            email="s.elidrissi@horizon.example",
            password=DEMO_PASSWORD_TEACHER,
            full_name="Pr. Samira El Idrissi",
            role=Role.TEACHER,
        ),
        "k.benali@horizon.example": _upsert_user(
            session,
            email="k.benali@horizon.example",
            password=DEMO_PASSWORD_TEACHER,
            full_name="Pr. Karim Benali",
            role=Role.TEACHER,
        ),
        "n.tazi@horizon.example": _upsert_user(
            session,
            email="n.tazi@horizon.example",
            password=DEMO_PASSWORD_TEACHER,
            full_name="Pr. Nadia Tazi",
            role=Role.TEACHER,
        ),
        "y.alaoui@horizon.example": _upsert_user(
            session,
            email="y.alaoui@horizon.example",
            password=DEMO_PASSWORD_TEACHER,
            full_name="Pr. Youssef Alaoui",
            role=Role.TEACHER,
        ),
    }

    scolarite = _upsert_user(
        session,
        email="scolarite@horizon.example",
        password=DEMO_PASSWORD_SCOLARITE,
        full_name="Service Scolarité (Bureau B12)",
        role=Role.SCOLARITE,
    )

    students = {
        "amina.bennani@horizon.example": _upsert_user(
            session,
            email="amina.bennani@horizon.example",
            password=DEMO_PASSWORD_STUDENT,
            full_name="Amina Bennani",
            role=Role.STUDENT,
            student_code="ETU2026001",
            filiere="INFO",
            group_name="G1",
        ),
        "omar.fassi@horizon.example": _upsert_user(
            session,
            email="omar.fassi@horizon.example",
            password=DEMO_PASSWORD_STUDENT,
            full_name="Omar Fassi",
            role=Role.STUDENT,
            student_code="ETU2026002",
            filiere="INFO",
            group_name="G1",
        ),
        "salma.idrissi@horizon.example": _upsert_user(
            session,
            email="salma.idrissi@horizon.example",
            password=DEMO_PASSWORD_STUDENT,
            full_name="Salma Idrissi",
            role=Role.STUDENT,
            student_code="ETU2026003",
            filiere="INFO",
            group_name="G2",
        ),
    }

    # 2. Rooms & Modules
    rooms = _seed_rooms(session)
    modules = _seed_modules(session, teachers)

    # 3. Enrollments & Grades
    grade_data = {
        "amina.bennani@horizon.example": {
            "INF101": (15.0, 16.5, 14.0),
            "INF301": (13.5, 15.0, 12.5),
            "INF401": (11.0, 13.0, 12.0),
            "INF601": (16.5, 17.0, 15.5),
        },
        "omar.fassi@horizon.example": {
            "INF101": (9.5, 11.0, 8.5),
            "INF301": (12.0, 14.0, 11.5),
            "INF401": (10.5, 12.0, 13.0),
            "INF601": (14.0, 15.5, 13.5),
        },
        "salma.idrissi@horizon.example": {
            "INF101": (17.0, 18.0, 16.5),
            "INF301": (15.5, 16.0, 15.0),
            "INF401": (14.0, 15.0, 14.5),
            "INF601": (17.5, 18.0, 16.0),
        },
    }
    now = datetime.now(timezone.utc)
    published_at = now - timedelta(days=2)

    for student_email, module_scores in grade_data.items():
        student = students[student_email]
        for mod_code, (cc, tp, exam) in module_scores.items():
            module = modules[mod_code]
            enrollment = session.scalar(
                select(Enrollment).where(
                    Enrollment.student_id == student.id,
                    Enrollment.module_id == module.id,
                    Enrollment.academic_year == config.CURRENT_ACADEMIC_YEAR,
                )
            )
            if enrollment is None:
                session.add(
                    Enrollment(
                        student_id=student.id,
                        module_id=module.id,
                        academic_year=config.CURRENT_ACADEMIC_YEAR,
                    )
                )

            grade = session.scalar(
                select(Grade).where(
                    Grade.student_id == student.id,
                    Grade.module_id == module.id,
                )
            )
            if grade is None:
                session.add(
                    Grade(
                        student_id=student.id,
                        module_id=module.id,
                        cc_score=cc,
                        tp_score=tp,
                        exam_score=exam,
                        published_at=published_at,
                    )
                )

    # 4. Sample certificate requests (only seed if empty)
    if session.scalar(select(CertificateRequest.id).limit(1)) is None:
        session.add_all(
            [
                CertificateRequest(
                    student_id=students["amina.bennani@horizon.example"].id,
                    doc_type=CertificateType.ATTESTATION_SCOLARITE,
                    recipient="Banque Horizon",
                    semester=config.CURRENT_SEMESTER,
                    academic_year=config.CURRENT_ACADEMIC_YEAR,
                    status=CertificateStatus.PRETE,
                ),
                CertificateRequest(
                    student_id=students["omar.fassi@horizon.example"].id,
                    doc_type=CertificateType.RELEVE_NOTES,
                    recipient="Dossier de bourse",
                    semester=config.CURRENT_SEMESTER,
                    academic_year=config.CURRENT_ACADEMIC_YEAR,
                    status=CertificateStatus.EN_ATTENTE,
                ),
            ]
        )

    # 5. Sample room bookings (only seed if empty)
    if session.scalar(select(RoomBooking.id).limit(1)) is None:
        next_week = (now + timedelta(days=7)).replace(hour=10, minute=0, second=0, microsecond=0)
        session.add_all(
            [
                RoomBooking(
                    room_id=rooms["L1"].id,
                    requester_id=teachers["y.alaoui@horizon.example"].id,
                    module_id=modules["INF601"].id,
                    purpose="TP supplémentaire RAG et FAISS",
                    expected_participants=25,
                    start_time=next_week,
                    end_time=next_week + timedelta(hours=2),
                    status=RoomBookingStatus.CONFIRMEE,
                ),
                RoomBooking(
                    room_id=rooms["T3"].id,
                    requester_id=teachers["k.benali@horizon.example"].id,
                    module_id=modules["INF301"].id,
                    purpose="Séance de soutien SQL",
                    expected_participants=30,
                    start_time=next_week + timedelta(days=1, hours=4),
                    end_time=next_week + timedelta(days=1, hours=6),
                    status=RoomBookingStatus.EN_ATTENTE,
                ),
            ]
        )

    # 6. Sample announcements (only seed if empty)
    if session.scalar(select(Announcement.id).limit(1)) is None:
        today = date.today()
        session.add_all(
            [
                Announcement(
                    author_id=scolarite.id,
                    title="Calendrier définitif des examens du semestre d'automne",
                    body="Le planning définitif est disponible à la scolarité (bureau B12) et via Campus AI.",
                    audience_type=AnnouncementAudience.TOUS,
                    audience_value=None,
                    is_urgent=False,
                    status=AnnouncementStatus.PUBLIEE,
                    starts_at=today - timedelta(days=3),
                    ends_at=today + timedelta(days=20),
                ),
                Announcement(
                    author_id=teachers["y.alaoui@horizon.example"].id,
                    title="INF601 — Soutenance projet intégrateur",
                    body="Pensez à déposer votre lien Git et votre rapport (8 à 12 pages) avant la soutenance.",
                    audience_type=AnnouncementAudience.MODULE,
                    audience_value="INF601",
                    is_urgent=True,
                    status=AnnouncementStatus.PUBLIEE,
                    starts_at=today,
                    ends_at=today + timedelta(days=14),
                ),
            ]
        )

    session.commit()
    return {
        "users": len(teachers) + len(students) + 1,
        "modules": len(modules),
        "rooms": len(rooms),
    }


def main() -> None:
    init_db()
    with SessionLocal() as session:
        summary = seed_database(session)
    print(
        f"Seed complete: {summary['users']} users, "
        f"{summary['modules']} modules, {summary['rooms']} rooms."
    )


if __name__ == "__main__":
    main()
