import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from support_agent.core import security
from support_agent.core.config import get_settings
from support_agent.core.errors import InvalidToken

SECRET = get_settings().jwt_secret.get_secret_value()


def _token(offset_seconds: int = 3600, **overrides) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": "u1",
        "email": "a@b.com",
        "ecom_customer_id": "CUS-ABC123",
        "typ": "access",
        "iss": "ecommerce-support-agent",
        "aud": "support-agent-api",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=offset_seconds)).timestamp()),
        "jti": uuid.uuid4().hex,
        **overrides,
    }
    return jwt.encode(payload, SECRET, algorithm="HS256")


def test_roundtrip():
    t = security.encode_access_token(user_id="u1", email="a@b.com", ecom_customer_id="CUS-1")
    c = security.decode_access_token(t)
    assert (c.user_id, c.email, c.ecom_customer_id) == ("u1", "a@b.com", "CUS-1")


def test_ecom_customer_id_can_be_null():
    t = security.encode_access_token(user_id="u1", email="a@b.com", ecom_customer_id=None)
    assert security.decode_access_token(t).ecom_customer_id is None


def test_expired_rejected():
    with pytest.raises(InvalidToken):
        security.decode_access_token(_token(offset_seconds=-1))


def test_wrong_audience_rejected():
    with pytest.raises(InvalidToken):
        security.decode_access_token(_token(aud="some-other-api"))


def test_wrong_issuer_rejected():
    with pytest.raises(InvalidToken):
        security.decode_access_token(_token(iss="someone-else"))


def test_wrong_typ_rejected():
    with pytest.raises(InvalidToken):
        security.decode_access_token(_token(typ="refresh"))


def test_tampered_signature_rejected():
    t = _token()
    head, payload, sig = t.split(".")
    tampered = f"{head}.{payload}.{'A' * len(sig)}"
    with pytest.raises(InvalidToken):
        security.decode_access_token(tampered)
