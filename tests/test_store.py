import pytest

from bikefit.store import Store

SUMMARY = {"duration_s": 65, "mode": "comfort", "side": "left", "source": "clip", "model": "m",
           "cycles": 20, "knee_extension": 141.5, "knee_flexion": 66.0, "elbow": 155.0,
           "shoulder": 75.0, "torso": 45.0, "confidence": 0.93, "valid": 0.95}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def test_register_then_login(store):
    user = store.register("rider01", "long-enough-1")
    assert store.login("rider01", "long-enough-1") == user
    assert store.login("rider01", "wrong-password") is None
    assert store.login("nobody", "long-enough-1") is None


@pytest.mark.parametrize("name, password", [("ab", "long-enough-1"), ("rider01", "short"), (None, None)])
def test_register_rejects_bad_input(store, name, password):
    with pytest.raises(ValueError):
        store.register(name, password)


def test_duplicate_name_is_rejected(store):
    store.register("rider01", "long-enough-1")
    with pytest.raises(ValueError):
        store.register("rider01", "long-enough-2")


def test_password_is_not_stored_in_clear(store, tmp_path):
    store.register("rider01", "long-enough-1")
    assert b"long-enough-1" not in (tmp_path / "t.db").read_bytes()


def test_each_user_sees_only_own_sessions_newest_first(store):
    a = store.register("rider01", "long-enough-1")
    b = store.register("rider02", "long-enough-2")
    store.save(a, SUMMARY)
    store.save(a, dict(SUMMARY, mode="medium", knee_extension=None))
    store.save(b, SUMMARY)
    rows = store.sessions(a)
    assert [r["mode"] for r in rows] == ["medium", "comfort"]
    assert rows[0]["knee_extension"] is None and rows[1]["cycles"] == 20
