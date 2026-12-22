"""Create a StudyMind account without accepting secrets on the command line."""

from __future__ import annotations

import argparse
import getpass
import sys
from uuid import uuid4

BACKEND_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from api.auth import core as auth
from core import db


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a StudyMind user account")
    parser.add_argument("email")
    parser.add_argument("--display-name")
    args = parser.parse_args()
    try:
        email = auth.normalize_email(args.email)
        password = __import__("os").environ.get("STUDYMIND_PASSWORD") or getpass.getpass("Password: ")
        auth.validate_password(password, email)
        with db._connection() as connection:
            connection.execute(
                "INSERT INTO users(id,email,display_name,password_hash,created_at) VALUES (?,?,?,?,?)",
                (str(uuid4()), email, args.display_name, auth.hash_password(password), auth.iso(auth.now())),
            )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:
        print("Unable to create the account.", file=sys.stderr)
        return 1
    print(f"Created account for {email}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
