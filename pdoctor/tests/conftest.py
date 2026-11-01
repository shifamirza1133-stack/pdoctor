import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import LOGIN_ATTEMPTS, create_app  # noqa: E402

VALID = dict(gender="Male", age="45", occupation="Nurse", sleep_duration="6.2", quality_of_sleep="5",
             physical_activity="40", stress_level="7", bmi_category="Obese", systolic="142", diastolic="92",
             heart_rate="80", daily_steps="4000")


@pytest.fixture()
def app(tmp_path):
    LOGIN_ATTEMPTS.clear()
    a = create_app({"TESTING": True, "DATABASE": str(tmp_path / "t.sqlite3")})
    a.config["INSTANCE_TMP"] = tmp_path
    return a


class Client:
    def __init__(self, app):
        self.c = app.test_client()

    def token(self):
        with self.c.session_transaction() as s:
            s.setdefault("_csrf", "test-token")
            return s["_csrf"]

    def post(self, url, data=None, **kw):
        data = dict(data or {}); data["csrf_token"] = self.token()
        return self.c.post(url, data=data, **kw)

    def get(self, url, **kw):
        return self.c.get(url, **kw)

    def register(self, username="alice", email="alice@example.com", password="Passw0rd1"):
        return self.post("/register", dict(username=username, full_name="Alice Test", email=email, phone="",
                                           password=password, confirm=password))

    def login(self, username="alice", password="Passw0rd1"):
        return self.post("/login", dict(username=username, password=password))


@pytest.fixture()
def client(app):
    return Client(app)


@pytest.fixture()
def authed(app):
    c = Client(app); c.register(); c.login()
    return c


def find_id(location):
    return int(re.search(r"/result/(\d+)", location).group(1))
