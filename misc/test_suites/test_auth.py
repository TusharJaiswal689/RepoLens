from uuid import uuid4

import pytest

from app.services.auth.user import (
    Authentication,
    InvalidCredentialsError,
)


@pytest.mark.asyncio
async def test_password_hash_round_trip():
    auth = Authentication()
    hashed = await auth.hash_password("strong-password")

    assert hashed != "strong-password"
    assert await auth.verify_password("strong-password", hashed)
    assert not await auth.verify_password("wrong-password", hashed)


def test_jwt_round_trip(monkeypatch):
    monkeypatch.setattr(
        "app.services.auth.user.SECRET",
        "test-secret-that-is-at-least-32-bytes",
    )
    monkeypatch.setattr("app.services.auth.user.ALGORITHM", "HS256")

    auth = Authentication()
    user_id = uuid4()
    token = auth.create_jwt(user_id)

    assert auth.decode_jwt(token) == user_id


def test_jwt_rejects_invalid_token(monkeypatch):
    monkeypatch.setattr(
        "app.services.auth.user.SECRET",
        "test-secret-that-is-at-least-32-bytes",
    )
    monkeypatch.setattr("app.services.auth.user.ALGORITHM", "HS256")

    with pytest.raises(InvalidCredentialsError):
        Authentication().decode_jwt("not-a-jwt")
