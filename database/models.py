"""ORM models for Campus AI (Université Horizon).

Aligned with the procedures and syllabi in ``documents/``:
- PRO-01: certificates, statuses, quotas, eligibility flags
- PRO-02: rooms (A1, A2, SC1, T1-T12, L1-L6) and bookings
- PRO-03 + syllabi: INF101, INF301, INF401 (20/20/60) and INF601 (50/20/30)
- PRO-05: announcements (title <= 100 chars, audience, moderation status)
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Role(StrEnum):
    STUDENT = "student"
    TEACHER = "teacher"
    SCOLARITE = "scolarite"


class CertificateType(StrEnum):
    ATTESTATION_SCOLARITE = "attestation_scolarite"
    RELEVE_NOTES = "releve_notes"
    ATTESTATION_REUSSITE = "attestation_reussite"
    ATTESTATION_STAGE = "attestation_stage"


class CertificateStatus(StrEnum):
    EN_ATTENTE = "en_attente"
    VALIDEE = "validee"
    PRETE = "prete"
    ANNULEE = "annulee"
    REFUSEE = "refusee"


class RoomType(StrEnum):
    AMPHI = "amphi"
    CONFERENCE = "conference"
    TD = "td"
    LAB = "lab"


class RoomBookingStatus(StrEnum):
    EN_ATTENTE = "en_attente"
    CONFIRMEE = "confirmee"
    REFUSEE = "refusee"
    ANNULEE = "annulee"


class AnnouncementAudience(StrEnum):
    MODULE = "module"
    GROUPE = "groupe"
    FILIERE = "filiere"
    TOUS = "tous"


class AnnouncementStatus(StrEnum):
    EN_ATTENTE = "en_attente"
    PUBLIEE = "publiee"
    MASQUEE = "masquee"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    role: Mapped[Role] = mapped_column(SAEnum(Role, native_enum=False), nullable=False, index=True)

    # Student-specific metadata (nullable for teachers/scolarite)
    student_code: Mapped[str | None] = mapped_column(String(30), unique=True, nullable=True)
    filiere: Mapped[str | None] = mapped_column(String(50), nullable=True)
    group_name: Mapped[str | None] = mapped_column(String(20), nullable=True)
    is_registered: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    has_disciplinary_hold: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    taught_modules: Mapped[list[Module]] = relationship(back_populates="teacher")
    enrollments: Mapped[list[Enrollment]] = relationship(back_populates="student", cascade="all, delete-orphan")
    grades: Mapped[list[Grade]] = relationship(back_populates="student", cascade="all, delete-orphan")
    certificate_requests: Mapped[list[CertificateRequest]] = relationship(
        back_populates="student",
        cascade="all, delete-orphan",
    )
    room_bookings: Mapped[list[RoomBooking]] = relationship(back_populates="requester")
    announcements: Mapped[list[Announcement]] = relationship(back_populates="author")

    def to_public_dict(self) -> dict:
        """Safe representation without password_hash for session/UI use."""
        return {
            "id": self.id,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role.value if isinstance(self.role, Role) else str(self.role),
            "student_code": self.student_code,
            "filiere": self.filiere,
            "group_name": self.group_name,
            "is_registered": self.is_registered,
            "has_disciplinary_hold": self.has_disciplinary_hold,
        }


class Module(Base):
    __tablename__ = "modules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(20), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    semester: Mapped[str] = mapped_column(String(10), nullable=False)
    credits: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    teacher_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)

    # Weightings from syllabi (sum = 1.0)
    cc_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.20)
    tp_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.20)
    exam_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.60)

    teacher: Mapped[User] = relationship(back_populates="taught_modules")
    enrollments: Mapped[list[Enrollment]] = relationship(back_populates="module", cascade="all, delete-orphan")
    grades: Mapped[list[Grade]] = relationship(back_populates="module", cascade="all, delete-orphan")


class Enrollment(Base):
    __tablename__ = "enrollments"
    __table_args__ = (
        UniqueConstraint("student_id", "module_id", "academic_year", name="uq_enrollment_student_module_year"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    module_id: Mapped[int] = mapped_column(ForeignKey("modules.id"), nullable=False, index=True)
    academic_year: Mapped[str] = mapped_column(String(15), nullable=False, default="2026-2027")

    student: Mapped[User] = relationship(back_populates="enrollments")
    module: Mapped[Module] = relationship(back_populates="enrollments")


class Grade(Base):
    __tablename__ = "grades"
    __table_args__ = (
        UniqueConstraint("student_id", "module_id", name="uq_grade_student_module"),
        CheckConstraint("cc_score IS NULL OR (cc_score >= 0 AND cc_score <= 20)", name="ck_grade_cc_range"),
        CheckConstraint("tp_score IS NULL OR (tp_score >= 0 AND tp_score <= 20)", name="ck_grade_tp_range"),
        CheckConstraint("exam_score IS NULL OR (exam_score >= 0 AND exam_score <= 20)", name="ck_grade_exam_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    module_id: Mapped[int] = mapped_column(ForeignKey("modules.id"), nullable=False, index=True)
    cc_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    tp_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    exam_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        nullable=False,
    )

    student: Mapped[User] = relationship(back_populates="grades")
    module: Mapped[Module] = relationship(back_populates="grades")

    @property
    def final_score(self) -> float | None:
        """Compute weighted average using the module's exact syllabus weights."""
        if self.cc_score is None or self.tp_score is None or self.exam_score is None:
            return None
        total = (
            self.cc_score * self.module.cc_weight
            + self.tp_score * self.module.tp_weight
            + self.exam_score * self.module.exam_weight
        )
        return round(total, 2)


class CertificateRequest(Base):
    __tablename__ = "certificate_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    doc_type: Mapped[CertificateType] = mapped_column(SAEnum(CertificateType, native_enum=False), nullable=False)
    recipient: Mapped[str] = mapped_column(String(150), nullable=False)
    semester: Mapped[str] = mapped_column(String(10), nullable=False, default="S1")
    academic_year: Mapped[str] = mapped_column(String(15), nullable=False, default="2026-2027")
    justification: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[CertificateStatus] = mapped_column(
        SAEnum(CertificateStatus, native_enum=False),
        nullable=False,
        default=CertificateStatus.EN_ATTENTE,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        nullable=False,
    )

    student: Mapped[User] = relationship(back_populates="certificate_requests")


class Room(Base):
    __tablename__ = "rooms"
    __table_args__ = (CheckConstraint("capacity > 0", name="ck_room_capacity_positive"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(10), unique=True, index=True, nullable=False)
    room_type: Mapped[RoomType] = mapped_column(SAEnum(RoomType, native_enum=False), nullable=False)
    capacity: Mapped[int] = mapped_column(Integer, nullable=False)

    bookings: Mapped[list[RoomBooking]] = relationship(back_populates="room", cascade="all, delete-orphan")


class RoomBooking(Base):
    __tablename__ = "room_bookings"
    __table_args__ = (
        CheckConstraint("expected_participants > 0", name="ck_booking_participants_positive"),
        CheckConstraint("end_time > start_time", name="ck_booking_time_order"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    room_id: Mapped[int] = mapped_column(ForeignKey("rooms.id"), nullable=False, index=True)
    requester_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    module_id: Mapped[int | None] = mapped_column(ForeignKey("modules.id"), nullable=True)
    purpose: Mapped[str] = mapped_column(String(255), nullable=False)
    expected_participants: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[RoomBookingStatus] = mapped_column(
        SAEnum(RoomBookingStatus, native_enum=False),
        nullable=False,
        default=RoomBookingStatus.EN_ATTENTE,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        nullable=False,
    )

    room: Mapped[Room] = relationship(back_populates="bookings")
    requester: Mapped[User] = relationship(back_populates="room_bookings")
    module: Mapped[Module | None] = relationship()


class Announcement(Base):
    __tablename__ = "announcements"
    __table_args__ = (CheckConstraint("ends_at >= starts_at", name="ck_announcement_date_order"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(100), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    audience_type: Mapped[AnnouncementAudience] = mapped_column(
        SAEnum(AnnouncementAudience, native_enum=False),
        nullable=False,
    )
    audience_value: Mapped[str | None] = mapped_column(String(50), nullable=True)
    is_urgent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[AnnouncementStatus] = mapped_column(
        SAEnum(AnnouncementStatus, native_enum=False),
        nullable=False,
        default=AnnouncementStatus.PUBLIEE,
    )
    starts_at: Mapped[date] = mapped_column(Date, nullable=False)
    ends_at: Mapped[date] = mapped_column(Date, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        nullable=False,
    )

    author: Mapped[User] = relationship(back_populates="announcements")
