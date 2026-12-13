import os, re
import pytest
from etanim_inference.geometry import iou
from etanim_inference.timeutil import garden_date, next_mark, year_of
from etanim_inference.config import Settings, ConfigError

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_garden_date_at24():  # 16:30 UTC is already the next garden date
    ms = 1_800_000_000_000
    import datetime as d
    base = d.datetime(2027, 1, 10, 16, 30, tzinfo=d.timezone.utc)
    assert garden_date(int(base.timestamp() * 1000)) == "2027-01-11"
    assert garden_date(int((base - d.timedelta(minutes=31)).timestamp() * 1000)) == "2027-01-10"
    assert isinstance(ms, int)


def test_next_mark_and_year():
    assert next_mark(0) == 0
    assert next_mark(1) == 600_000
    assert next_mark(600_000) == 600_000
    assert year_of(1_798_761_600_000) == 2027


def test_settings_from_env_at4():
    with pytest.raises(ConfigError):
        Settings.from_env({})
    s = Settings.from_env({"ETANIM_SYSTEM_ID": "unit-1", "GOOGLE_APPLICATION_CREDENTIALS": "/k.json",
                           "ETANIM_DB_URL": "https://x", "ETANIM_BUCKET": "b", "ETANIM_CAMERAS": "0,1,2"})
    assert s.system_id == "unit-1" and s.key_path == "/k.json" and s.cameras == [0, 1, 2]


def test_no_secret_in_repo_at4():
    bad = re.compile(r"BEGIN (RSA )?PRIVATE KEY|\"private_key\"|AIza[0-9A-Za-z_-]{20,}|firebaseio\.com")
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in (".git", "__pycache__", ".pytest_cache")]
        for f in fn:
            assert not f.lower().endswith((".pem", ".p12")), f
            if f.endswith((".py", ".md", ".txt", ".json", ".example")) and f != "test_basics.py":
                assert not bad.search(open(os.path.join(dp, f), errors="ignore").read()), f
