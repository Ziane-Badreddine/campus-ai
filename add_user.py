from getpass import getpass

from database.connection import SessionLocal, init_db
from database.models import Role, User
from security.authentication import hash_password

init_db()

email = input("Email : ").strip().lower()
full_name = input("Nom complet : ").strip()
role = Role(input("Rôle (student / teacher / scolarite) : ").strip())
password = getpass("Mot de passe : ")

user = User(
    email=email,
    full_name=full_name,
    role=role,
    password_hash=hash_password(password),
)

if role == Role.STUDENT:
    user.student_code = input("Code étudiant (ex. ETU2026010) : ").strip()
    user.filiere = input("Filière (ex. INFO) : ").strip()
    user.group_name = input("Groupe (ex. G1) : ").strip()

with SessionLocal() as session:
    session.add(user)
    session.commit()

print("Compte créé :", email)