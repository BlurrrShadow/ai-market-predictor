import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.dependencies.container import get_database
from storage.models import User
from app.core.auth import get_password_hash

def create_users():
    db = get_database()
    with db.get_session() as session:
        users_to_create = [
            {"email": "basic@test.com", "plan": "basic", "password": "password"},
            {"email": "pro@test.com", "plan": "pro", "password": "password"},
            {"email": "ultra@test.com", "plan": "ultra", "password": "password"}
        ]
        
        for user_data in users_to_create:
            existing = session.query(User).filter(User.email == user_data["email"]).first()
            if not existing:
                user = User(
                    email=user_data["email"],
                    password_hash=get_password_hash(user_data["password"]),
                    plan=user_data["plan"]
                )
                session.add(user)
                print(f"Created user {user_data['email']} with plan {user_data['plan']}")
            else:
                print(f"User {user_data['email']} already exists.")
                
        session.commit()

if __name__ == "__main__":
    create_users()
