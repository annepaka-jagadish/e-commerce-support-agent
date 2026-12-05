from support_agent.auth.passwords import hash_password, verify_password


def test_roundtrip():
    h = hash_password("hunter2222")
    assert h.startswith("$2")
    assert verify_password("hunter2222", h)


def test_wrong_password():
    h = hash_password("hunter2222")
    assert not verify_password("wrongwrong", h)


def test_malformed_hash_is_false():
    assert not verify_password("hunter2222", "not-a-bcrypt-hash")
