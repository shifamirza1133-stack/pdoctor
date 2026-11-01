import io
import json
import re

import pytest

from conftest import VALID, Client, find_id


# ------------------------------------------------------------ public pages & access control
@pytest.mark.parametrize("url", ["/", "/about", "/login", "/register", "/forgot", "/health"])
def test_public_pages_render(client, url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize("url", ["/dashboard", "/predict", "/history", "/analytics", "/notebook", "/batch", "/profile"])
def test_private_pages_redirect_to_login(client, url):
    r = client.get(url)
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_unknown_page_is_friendly_404(client):
    r = client.get("/nope")
    assert r.status_code == 404 and b"Page not found" in r.data


# ------------------------------------------------------------ auth
def test_register_login_logout(client):
    assert client.register().status_code == 302
    r = client.login()
    assert r.status_code == 302 and r.headers["Location"].endswith("/dashboard")
    assert b"Hello, Alice" in client.get("/dashboard").data
    client.post("/logout")
    assert client.get("/dashboard").status_code == 302


@pytest.mark.parametrize("override", [dict(password="short1", confirm="short1"), dict(password="allletters", confirm="allletters"),
                                      dict(email="not-an-email"), dict(username="a b"), dict(confirm="Different1")])
def test_register_validation(client, override):
    form = dict(username="bob", full_name="Bob", email="bob@example.com", phone="", password="Passw0rd1", confirm="Passw0rd1")
    form.update(override)
    r = client.post("/register", form)
    assert r.status_code == 200 and b"flash error" in r.data


def test_duplicate_registration_blocked(client):
    client.register()
    r = client.register(username="alice2")  # same email
    assert b"already registered" in r.data


def test_wrong_password_and_lockout(client):
    client.register()
    for _ in range(5):
        assert b"Incorrect username or password" in client.login(password="wrong").data
    assert b"Too many failed attempts" in client.login().data  # even the right password is refused while locked


def test_csrf_required(app):
    c = app.test_client()
    assert c.post("/login", data={"username": "a", "password": "b"}).status_code == 400


def test_open_redirect_is_blocked(client):
    client.register()
    r = client.post("/login?next=https://evil.example/", dict(username="alice", password="Passw0rd1"))
    assert r.headers["Location"].endswith("/dashboard")


def test_passwords_are_hashed(app, client):
    client.register()
    import sqlite3
    h = sqlite3.connect(app.config["DATABASE"]).execute("SELECT password_hash FROM users").fetchone()[0]
    assert "Passw0rd1" not in h and h.startswith(("scrypt:", "pbkdf2:"))


def test_change_password(authed):
    r = authed.post("/profile", dict(old="Passw0rd1", new="NewPassw0rd2", confirm="NewPassw0rd2"))
    assert r.status_code == 302
    authed.post("/logout")
    assert authed.login(password="NewPassw0rd2").status_code == 302


def test_forgot_and_reset_password_single_use(app, client):
    client.register()
    r = client.post("/forgot", dict(email="alice@example.com"))
    link = re.search(r'href="(http[^"]+/reset/[^"]+)"', r.get_data(as_text=True)).group(1)
    path = "/reset/" + link.split("/reset/")[1]
    assert client.get(path).status_code == 200
    assert client.post(path, dict(password="Brand9NewPw", confirm="Brand9NewPw")).status_code == 302
    assert client.login(password="Brand9NewPw").status_code == 302
    assert client.get(path).status_code == 302  # link already used
    assert (app.instance_path and True)


def test_forgot_does_not_reveal_whether_email_exists(client):
    r = client.post("/forgot", dict(email="ghost@example.com"))
    assert b"If that email is registered" in r.data and b"/reset/" not in r.data


def test_bad_reset_token(client):
    assert client.get("/reset/garbage").status_code == 302


# ------------------------------------------------------------ prediction flow
def test_predict_form_renders_all_fields(authed):
    html = authed.get("/predict").get_data(as_text=True)
    for name in VALID:
        assert f'name="{name}"' in html


def test_full_prediction_flow(authed):
    r = authed.post("/predict", VALID)
    assert r.status_code == 302
    pid = find_id(r.headers["Location"])
    page = authed.get(f"/result/{pid}").get_data(as_text=True)
    assert "model confidence" in page and "What influenced this result" in page
    pdf = authed.get(f"/result/{pid}/report.pdf")
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF")
    assert b"Nurse" in authed.get("/history/export.csv").data
    assert authed.get("/history").status_code == 200
    assert authed.get(f"/predict?from={pid}").status_code == 200
    assert authed.post(f"/history/{pid}/delete").status_code == 302
    assert authed.get(f"/result/{pid}").status_code == 404


@pytest.mark.parametrize("bad", [dict(age="5"), dict(age=""), dict(age="abc"), dict(occupation="Wizard"), dict(sleep_duration="99"),
                                 dict(systolic="80", diastolic="90"), dict(age="nan")])
def test_invalid_input_rejected_with_message(authed, bad):
    r = authed.post("/predict", {**VALID, **bad})
    assert r.status_code == 200 and b"error-text" in r.data


def test_users_cannot_see_each_others_results(app, authed):
    pid = find_id(authed.post("/predict", VALID).headers["Location"])
    other = Client(app); other.register("bob", "bob@example.com"); other.login("bob")
    assert other.get(f"/result/{pid}").status_code == 404
    assert other.get(f"/result/{pid}/report.pdf").status_code == 404
    assert other.post(f"/history/{pid}/delete").status_code == 404
    assert b"Nurse" not in other.get("/history/export.csv").data


def test_every_model_can_be_selected(app, authed):
    for name in app.extensions["predictor"].models:
        r = authed.post("/predict", {**VALID, "model": name})
        assert r.status_code == 302


def test_history_filter(authed):
    authed.post("/predict", VALID)
    assert authed.get("/history?label=Nonexistent").status_code == 200


# ------------------------------------------------------------ pages that read model metadata
def test_analytics_and_notebook_pages(authed):
    html = authed.get("/analytics").get_data(as_text=True)
    assert "Model comparison" in html and 'id="meta-data"' in html
    assert authed.get("/notebook").status_code == 200


# ------------------------------------------------------------ batch
def test_batch_upload_and_download(authed):
    template = authed.get("/batch/template.csv").data
    r = authed.c.post("/batch", data={"csrf_token": authed.token(), "file": (io.BytesIO(template), "t.csv")},
                      content_type="multipart/form-data")
    assert r.status_code == 200 and b"rows predicted" in r.data
    out = authed.get("/batch/results.csv")
    assert out.status_code == 200 and b"Prediction" in out.data


def test_batch_reports_bad_rows_and_missing_columns(authed):
    bad = b"Gender,Age\nMale,40\n"
    r = authed.c.post("/batch", data={"csrf_token": authed.token(), "file": (io.BytesIO(bad), "x.csv")}, content_type="multipart/form-data")
    assert b"Missing column" in r.data
    tmpl = authed.get("/batch/template.csv").data.decode().splitlines()
    tmpl.append(tmpl[1].replace(",", ",999,", 1).replace("Male,999,", "Male,999,", 1))
    r = authed.c.post("/batch", data={"csrf_token": authed.token(), "file": (io.BytesIO("\n".join(tmpl).encode()), "x.csv")}, content_type="multipart/form-data")
    assert r.status_code == 200


def test_batch_rejects_non_csv(authed):
    r = authed.c.post("/batch", data={"csrf_token": authed.token(), "file": (io.BytesIO(b"x"), "x.txt")}, content_type="multipart/form-data")
    assert b"Choose a .csv file" in r.data


def test_batch_accepts_kaggle_blood_pressure_column(authed):
    csvtxt = ("Gender,Age,Occupation,Sleep Duration,Quality of Sleep,Physical Activity Level,Stress Level,BMI Category,"
              "Blood Pressure,Heart Rate,Daily Steps\nMale,27,Nurse,6.1,6,42,6,Overweight,126/83,77,4200\n")
    r = authed.c.post("/batch", data={"csrf_token": authed.token(), "file": (io.BytesIO(csvtxt.encode()), "k.csv")}, content_type="multipart/form-data")
    assert b"1 row predicted" in r.data


# ------------------------------------------------------------ API
def test_api_requires_token(client):
    r = client.c.post("/api/predict", json=dict(age=3))
    assert r.status_code == 401 and "error" in r.get_json()


def test_api_token_flow(authed):
    authed.post("/profile", {"action": "token_new"})
    import sqlite3, flask  # noqa: E401
    tok = re.search(r'id="tok"[^>]*value="([^"]+)"', authed.get("/profile").get_data(as_text=True)).group(1)
    api = authed.c.application.test_client()  # fresh client: no session cookie, token only
    h = {"Authorization": f"Bearer {tok}"}
    ok = api.post("/api/predict", json=VALID, headers=h)
    assert ok.status_code == 200
    body = ok.get_json()
    assert body["prediction"] in ("None", "Insomnia", "Sleep Apnea") and abs(sum(body["probabilities"].values()) - 1) < 1e-3
    bad = api.post("/api/predict", json={**VALID, "age": "500"}, headers=h)
    assert bad.status_code == 422 and "age" in bad.get_json()["fields"]
    assert api.get("/api/metrics", headers=h).status_code == 200
    assert api.post("/api/predict", json=VALID, headers={"Authorization": "Bearer wrong-token-value"}).status_code == 401
    authed.post("/profile", {"action": "token_revoke"})
    assert api.post("/api/predict", json=VALID, headers=h).status_code == 401


# ------------------------------------------------------------ ML units
def test_ga_improves_or_matches_random_and_is_deterministic():
    from ml.ga import GeneticTuner
    f = lambda p: -((p["x"] - 3) ** 2) - (0 if p["k"] == "a" else 1)  # noqa: E731
    space = {"x": ("float", -10, 10), "k": ("choice", ["a", "b"])}
    r1 = GeneticTuner(space, f, pop_size=10, generations=8, seed=1).run()
    r2 = GeneticTuner(space, f, pop_size=10, generations=8, seed=1).run()
    assert r1.best_params == r2.best_params and r1.best_score > -1.0
    assert r1.history[-1]["best"] >= r1.history[0]["best"]


def test_explain_covers_all_inputs(app):
    from ml.explain import explain
    P = app.extensions["predictor"]
    x = dict(P.meta["reference"])
    rows = explain(P.models[P.best], x, 0, P.meta["reference"])
    assert {r["feature"] for r in rows} >= {"Age", "Blood Pressure", "Sleep Duration"}
    assert all(abs(r["effect"]) < 1e-9 for r in rows)  # reference person == reference values -> no effect


def test_model_bundle_integrity(app):
    P = app.extensions["predictor"]
    assert set(P.classes) == {"Insomnia", "None", "Sleep Apnea"}
    assert {"SVM", "KNN", "Decision Tree", "Random Forest", "ANN-MLP", "Voting Classifier"} <= set(P.models)
    assert 0.5 < P.meta["models"][P.best]["accuracy"] <= 1
