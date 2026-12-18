import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from argon2.exceptions import InvalidHashError, VerificationError
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "lms-backend"
JWT_AUDIENCE = "lms-api"
password_hash = PasswordHash.recommended()
dummy_password_hash = password_hash.hash(secrets.token_urlsafe(32))


def verify_password(password: str, encoded_hash: str | None) -> bool:
    try:
        matches = password_hash.verify(password, encoded_hash or dummy_password_hash)
    except (InvalidHashError, VerificationError, UnknownHashError):
        return False
    return encoded_hash is not None and matches


def signing_key() -> str:
    key = os.environ.get("JWT_SECRET_KEY", "")
    if len(key.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET_KEY must contain at least 32 bytes.")
    return key


def issue_access_token(user_id: str) -> str:
    lifetime = int(os.environ.get("JWT_ACCESS_TOKEN_TTL_MINUTES", "120"))
    if lifetime <= 0:
        raise RuntimeError("JWT_ACCESS_TOKEN_TTL_MINUTES must be positive.")
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": user_id,
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "iat": now,
            "exp": now + timedelta(minutes=lifetime),
        },
        signing_key(),
        algorithm=JWT_ALGORITHM,
    )


def read_access_token(token: str) -> str:
    return jwt.decode(
        token,
        signing_key(),
        algorithms=[JWT_ALGORITHM],
        issuer=JWT_ISSUER,
        audience=JWT_AUDIENCE,
        options={"require": ["sub", "iss", "aud", "iat", "exp"]},
    )["sub"]
