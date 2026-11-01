"""Pdoctor - Sleep Disorder Classification web application.

Run:  python app.py        (trains the models automatically on first start)
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from datetime import datetime
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

from flask import (Flask, Response, abort, flash, g, jsonify, redirect, render_template, request,
                   session, url_for)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

import db
from ml import schema
from ml.explain import explain
from ml.advice import DISCLAIMER, LABEL_INFO, build_insights
from report import build_pdf

BASE = Path(__file__).resolve().parent
LOGIN_ATTEMPTS: dict[str, list[float]] = {}
MAX_ATTEMPTS, LOCK_SECONDS = 5, 300


def _secret_key(instance: Path) -> str:
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    f = instance / "secret.key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_path=str(BASE / "instance"))
    Path(app.instance_path).mkdir(exist_ok=True)
    app.config.update(
        SECRET_KEY=_secret_key(Path(app.instance_path)),
        DATABASE=str(Path(app.instance_path) / "pdoctor.sqlite3"),
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=1024 * 1024,
        RESET_TOKEN_MINUTES=30, BATCH_MAX_ROWS=500,
        SHOW_RESET_LINK=os.environ.get("PDOCTOR_SHOW_RESET_LINK", "1") == "1",  # demo convenience; set 0 in production
    )
    if test_config:
        app.config.update(test_config)

    # ---- model bundle (trains on first run if missing)
    from ml.predictor import MODEL_DIR, Predictor
    if not (MODEL_DIR / "models.joblib").exists():
        from ml.pipeline import train
        print("No trained models found - training now (about 30 s) ...")
        train(verbose=False)
    predictor = Predictor()
    app.extensions["predictor"] = predictor

    app.teardown_appcontext(db.close_db)
    with app.app_context():
        db.init_db()

    # ------------------------------------------------------------------ helpers
    def csrf_token() -> str:
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_hex(16)
        return session["_csrf"]

    @app.before_request
    def load_user():
        g.user, g.via_token = None, False
        if request.path.startswith("/api/"):
            # the API authenticates with a Bearer token only; session cookies are ignored (so no CSRF exposure)
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and len(auth) > 14:
                g.user = db.get_db().execute("SELECT * FROM users WHERE api_token=?", (auth[7:].strip(),)).fetchone()
            g.via_token = True
            return
        uid = session.get("uid")
        if uid:
            g.user = db.get_db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()

    @app.before_request
    def check_csrf():
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and not g.get("via_token"):
            sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
            if not sent or not secrets.compare_digest(sent, session.get("_csrf", "")):
                abort(400, "Your session expired or the form was invalid. Please go back and try again.")

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if request.endpoint not in ("static",):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.context_processor
    def inject():
        return dict(csrf_token=csrf_token, user=g.get("user"), meta=predictor.meta,
                    label_info=LABEL_INFO, disclaimer=DISCLAIMER, year=datetime.now().year)

    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                flash("Please sign in to continue.", "info")
                return redirect(url_for("login", next=request.full_path.rstrip("?")))
            return view(*a, **kw)
        return wrapped

    def api_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                return jsonify(error="Authentication required. Send 'Authorization: Bearer <token>' "
                                     "(create a token on your Profile page)."), 401
            return view(*a, **kw)
        return wrapped

    def serializer():
        return URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="pdoctor-password-reset")

    def send_mail(to: str, subject: str, body: str) -> None:
        """Send through SMTP when configured (SMTP_HOST, SMTP_USER, SMTP_PASSWORD, SMTP_FROM);
        otherwise append to instance/outbox.log so the flow works fully offline."""
        host = os.environ.get("SMTP_HOST")
        if host:
            msg = EmailMessage()
            msg["From"], msg["To"], msg["Subject"] = os.environ.get("SMTP_FROM", "no-reply@pdoctor.local"), to, subject
            msg.set_content(body)
            with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", 587)), timeout=10) as sm:
                sm.starttls()
                if os.environ.get("SMTP_USER"):
                    sm.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
                sm.send_message(msg)
        else:
            with open(Path(app.instance_path) / "outbox.log", "a", encoding="utf-8") as f:
                f.write(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} to={to} subject={subject}\n{body}\n\n")

    def password_ok(pw: str) -> bool:
        return len(pw) >= 8 and bool(re.search(r"[A-Za-z]", pw)) and bool(re.search(r"\d", pw))

    def safe_next(target):
        if not target:
            return None
        p = urlparse(target)
        return target if not p.netloc and not p.scheme and target.startswith("/") and not target.startswith("//") else None

    def own_prediction(pid: int):
        row = db.get_db().execute("SELECT * FROM predictions WHERE id=? AND user_id=?", (pid, g.user["id"])).fetchone()
        if row is None:
            abort(404)
        return row

    def save_prediction(clean, result, note):
        payload = json.dumps({"inputs": clean, "probs": result["probs"], "votes": result["votes"]})
        cur = db.get_db().execute(
            "INSERT INTO predictions (user_id, label, confidence, model, note, payload) VALUES (?,?,?,?,?,?)",
            (g.user["id"], result["label"], result["confidence"], result["model"], note, payload))
        db.get_db().commit()
        return cur.lastrowid

    # ------------------------------------------------------------------ public pages
    @app.route("/")
    def home():
        best = predictor.meta["models"][predictor.best]
        return render_template("home.html", best=best, best_name=predictor.best)

    @app.route("/about")
    def about():
        return render_template("about.html", fields=schema.fields_with_occupations(predictor.occupations))

    @app.route("/health")
    def health():
        return jsonify(status="ok", model=predictor.best, trained_at=predictor.meta["trained_at"])

    # ------------------------------------------------------------------ auth
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user:
            return redirect(url_for("dashboard"))
        form = {}
        if request.method == "POST":
            form = {k: request.form.get(k, "").strip() for k in ("username", "full_name", "email", "phone")}
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            errs = []
            if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", form["username"]):
                errs.append("Username must be 3-30 characters: letters, numbers, dot, dash or underscore.")
            if len(form["full_name"]) < 2:
                errs.append("Please enter your full name.")
            if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", form["email"]):
                errs.append("Please enter a valid email address.")
            if form["phone"] and not re.fullmatch(r"\+?[0-9 ()-]{7,20}", form["phone"]):
                errs.append("Phone number looks invalid.")
            if len(pw) < 8 or not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
                errs.append("Password needs at least 8 characters including a letter and a number.")
            if pw != pw2:
                errs.append("Passwords do not match.")
            if not errs:
                d = db.get_db()
                if d.execute("SELECT 1 FROM users WHERE username=? OR email=?", (form["username"], form["email"])).fetchone():
                    errs.append("That username or email is already registered.")
            if errs:
                for e in errs:
                    flash(e, "error")
            else:
                d.execute("INSERT INTO users (username, full_name, email, phone, password_hash) VALUES (?,?,?,?,?)",
                          (form["username"], form["full_name"], form["email"], form["phone"], generate_password_hash(pw)))
                d.commit()
                flash("Account created - please sign in.", "success")
                return redirect(url_for("login"))
        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            key = f"{request.remote_addr}|{username.lower()}"
            now = time.time()
            recent = [t for t in LOGIN_ATTEMPTS.get(key, []) if now - t < LOCK_SECONDS]
            LOGIN_ATTEMPTS[key] = recent
            if len(recent) >= MAX_ATTEMPTS:
                flash("Too many failed attempts. Please wait a few minutes and try again.", "error")
            else:
                row = db.get_db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
                if row and check_password_hash(row["password_hash"], request.form.get("password", "")):
                    LOGIN_ATTEMPTS.pop(key, None)
                    session.clear()
                    session["uid"] = row["id"]
                    flash(f"Welcome back, {row['full_name'].split()[0]}!", "success")
                    return redirect(safe_next(request.args.get("next")) or url_for("dashboard"))
                LOGIN_ATTEMPTS[key].append(now)
                flash("Incorrect username or password.", "error")
        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("home"))

    @app.route("/forgot", methods=["GET", "POST"])
    def forgot():
        link = None
        if request.method == "POST":
            email = request.form.get("email", "").strip()
            row = db.get_db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            if row:
                # the token embeds a slice of the current hash, so it stops working once the password changes
                token = serializer().dumps({"uid": row["id"], "h": row["password_hash"][-12:]})
                link = url_for("reset_password", token=token, _external=True)
                send_mail(row["email"], "Reset your Pdoctor password",
                          f"Hello {row['full_name']},\n\nUse this link to choose a new password "
                          f"(valid for {app.config['RESET_TOKEN_MINUTES']} minutes):\n{link}\n\n"
                          "If you did not ask for this, you can ignore this message.")
            flash("If that email is registered, a reset link has been sent.", "info")
            if not (row and app.config["SHOW_RESET_LINK"]):
                link = None
        return render_template("forgot.html", link=link)

    @app.route("/reset/<token>", methods=["GET", "POST"])
    def reset_password(token):
        try:
            data = serializer().loads(token, max_age=app.config["RESET_TOKEN_MINUTES"] * 60)
        except SignatureExpired:
            flash("That reset link has expired. Request a new one.", "error")
            return redirect(url_for("forgot"))
        except BadSignature:
            flash("That reset link is not valid.", "error")
            return redirect(url_for("forgot"))
        row = db.get_db().execute("SELECT * FROM users WHERE id=?", (data["uid"],)).fetchone()
        if row is None or row["password_hash"][-12:] != data["h"]:
            flash("That reset link has already been used. Request a new one.", "error")
            return redirect(url_for("forgot"))
        if request.method == "POST":
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            if not password_ok(pw):
                flash("Password needs at least 8 characters including a letter and a number.", "error")
            elif pw != pw2:
                flash("Passwords do not match.", "error")
            else:
                db.get_db().execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(pw), row["id"]))
                db.get_db().commit()
                flash("Password updated - please sign in.", "success")
                return redirect(url_for("login"))
        return render_template("reset.html")

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        if request.method == "POST" and request.form.get("action") in ("token_new", "token_revoke"):
            tok = secrets.token_urlsafe(32) if request.form["action"] == "token_new" else None
            db.get_db().execute("UPDATE users SET api_token=? WHERE id=?", (tok, g.user["id"]))
            db.get_db().commit()
            flash("API token created. Copy it now - keep it private." if tok else "API token revoked.", "success")
            return redirect(url_for("profile"))
        if request.method == "POST":
            old, new, new2 = (request.form.get(k, "") for k in ("old", "new", "confirm"))
            if not check_password_hash(g.user["password_hash"], old):
                flash("Current password is incorrect.", "error")
            elif len(new) < 8 or not re.search(r"[A-Za-z]", new) or not re.search(r"\d", new):
                flash("New password needs 8+ characters including a letter and a number.", "error")
            elif new != new2:
                flash("New passwords do not match.", "error")
            else:
                db.get_db().execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(new), g.user["id"]))
                db.get_db().commit()
                flash("Password updated.", "success")
                return redirect(url_for("profile"))
        n = db.get_db().execute("SELECT COUNT(*) c FROM predictions WHERE user_id=?", (g.user["id"],)).fetchone()["c"]
        return render_template("profile.html", count=n)

    # ------------------------------------------------------------------ app pages
    @app.route("/dashboard")
    @login_required
    def dashboard():
        d = db.get_db()
        rows = d.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC", (g.user["id"],)).fetchall()
        counts = {c: 0 for c in predictor.classes}
        for r in rows:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        avg = sum(r["confidence"] for r in rows) / len(rows) if rows else None
        ranked = sorted(predictor.meta["models"].items(), key=lambda kv: -kv[1]["f1"])
        return render_template("dashboard.html", rows=rows[:5], total=len(rows), counts=counts, avg=avg,
                               ranked=ranked, best_name=predictor.best)

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict():
        fields = schema.fields_with_occupations(predictor.occupations)
        values, errors = {}, {}
        src = request.args.get("from", type=int)
        if request.method == "GET" and src:  # "edit and re-run" from an earlier assessment
            row = db.get_db().execute("SELECT payload FROM predictions WHERE id=? AND user_id=?", (src, g.user["id"])).fetchone()
            if row:
                inp = json.loads(row["payload"])["inputs"]
                values = {f["name"]: inp.get(f["col"], "") for f in fields}
        if request.method == "POST":
            values = request.form.to_dict()
            clean, errors = schema.validate(values, predictor.occupations)
            if not errors:
                result = predictor.predict(clean, values.get("model"))
                pid = save_prediction(clean, result, values.get("note", "").strip()[:80])
                return redirect(url_for("result", pid=pid))
            flash("Please fix the highlighted fields.", "error")
        return render_template("predict.html", fields=fields, values=values, errors=errors,
                               model_names=list(predictor.models), best_name=predictor.best)

    @app.route("/result/<int:pid>")
    @login_required
    def result(pid):
        rec = own_prediction(pid)
        p = json.loads(rec["payload"])
        insights = build_insights(p["inputs"], rec["label"])
        ordered = sorted(p["probs"].items(), key=lambda kv: -kv[1])
        model = predictor.models.get(rec["model"], predictor.models[predictor.best])
        why = explain(model, p["inputs"], predictor.classes.index(rec["label"]), predictor.meta["reference"])
        agree = sum(1 for v in p["votes"].values() if v["label"] == rec["label"])
        return render_template("result.html", rec=rec, inputs=p["inputs"], probs=ordered, votes=p["votes"],
                               insights=insights, why=why, agree=agree, total_models=len(p["votes"]))

    @app.route("/result/<int:pid>/report.pdf")
    @login_required
    def report(pid):
        rec = own_prediction(pid)
        p = json.loads(rec["payload"])
        pdf = build_pdf(rec, g.user, p["inputs"], build_insights(p["inputs"], rec["label"]), p["probs"], p["votes"])
        return Response(pdf, mimetype="application/pdf",
                        headers={"Content-Disposition": f"inline; filename=pdoctor-report-{pid}.pdf"})

    @app.route("/history")
    @login_required
    def history():
        flt = request.args.get("label", "")
        sql, args = "SELECT * FROM predictions WHERE user_id=?", [g.user["id"]]
        if flt in predictor.classes:
            sql += " AND label=?"; args.append(flt)
        rows = db.get_db().execute(sql + " ORDER BY id DESC LIMIT 200", args).fetchall()
        return render_template("history.html", rows=rows, flt=flt, classes=predictor.classes)

    @app.route("/history/<int:pid>/delete", methods=["POST"])
    @login_required
    def delete_prediction(pid):
        own_prediction(pid)
        db.get_db().execute("DELETE FROM predictions WHERE id=?", (pid,))
        db.get_db().commit()
        flash("Assessment deleted.", "info")
        return redirect(url_for("history"))

    @app.route("/history/export.csv")
    @login_required
    def export_csv():
        rows = db.get_db().execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id", (g.user["id"],)).fetchall()
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["id", "date_utc", "prediction", "confidence", "model", "note"] + schema.FEATURES)
        for r in rows:
            inp = json.loads(r["payload"])["inputs"]
            w.writerow([r["id"], r["created_at"], r["label"], round(r["confidence"], 4), r["model"], r["note"] or ""]
                       + [inp.get(c, "") for c in schema.FEATURES])
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=pdoctor-history.csv"})

    @app.route("/analytics")
    @login_required
    def analytics():
        m = predictor.meta
        imp = sorted(m["feature_importance"].items(), key=lambda kv: -kv[1])[:5]
        return render_template("analytics.html", models=m["models"], best=predictor.best, imp=imp)

    @app.route("/notebook")
    @login_required
    def notebook():
        html = BASE / "static" / "notebook" / "pdoctor_notebook.html"
        return render_template("notebook.html", available=html.exists())

    @app.route("/batch", methods=["GET", "POST"])
    @login_required
    def batch():
        rows, skipped = None, []
        if request.method == "POST":
            f = request.files.get("file")
            if not f or not f.filename.lower().endswith(".csv"):
                flash("Choose a .csv file to upload.", "error")
            else:
                import pandas as pd
                try:
                    df = pd.read_csv(f, keep_default_na=False)
                except Exception:
                    df = None
                    flash("That file could not be read as CSV.", "error")
                if df is not None:
                    df.columns = [c.strip() for c in df.columns]
                    if "Blood Pressure" in df.columns and "Systolic" not in df.columns:
                        bp = df["Blood Pressure"].astype(str).str.extract(r"(\d+)\s*/\s*(\d+)")
                        df["Systolic"], df["Diastolic"] = bp[0], bp[1]
                    missing = [c for c in schema.FEATURES if c not in df.columns]
                    if missing:
                        flash("Missing column(s): " + ", ".join(missing) + ". Download the template to see the format.", "error")
                    elif len(df) > app.config["BATCH_MAX_ROWS"]:
                        flash(f"Please upload at most {app.config['BATCH_MAX_ROWS']} rows at a time.", "error")
                    else:
                        by_col = {fl["col"]: fl["name"] for fl in schema.FIELDS}
                        rows = []
                        for i, rec in enumerate(df.to_dict("records"), start=2):
                            clean, errs = schema.validate({by_col[c]: rec[c] for c in schema.FEATURES}, predictor.occupations)
                            if errs:
                                skipped.append(f"Row {i}: " + "; ".join(f"{k} - {v}" for k, v in errs.items()))
                                continue
                            r = predictor.predict(clean)
                            rows.append({"row": i, **clean, "Prediction": r["label"], "Confidence": round(r["confidence"], 4)})
                        if rows:
                            (Path(app.instance_path) / f"batch_{g.user['id']}.csv").write_text(
                                pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
                        if not rows:
                            flash("No valid rows found in that file.", "error")
        return render_template("batch.html", rows=rows, skipped=skipped[:20], n_skipped=len(skipped),
                               cols=schema.FEATURES)

    @app.route("/batch/template.csv")
    @login_required
    def batch_template():
        ref = predictor.meta["reference"]
        out = io.StringIO(); w = csv.writer(out)
        w.writerow(schema.FEATURES)
        w.writerow([ref[c] for c in schema.FEATURES])
        w.writerow(["Female", 29, predictor.occupations[0], 6.2, 6, 40, 8, "Overweight", 135, 88, 80, 4200])
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=pdoctor-batch-template.csv"})

    @app.route("/batch/results.csv")
    @login_required
    def batch_results():
        f = Path(app.instance_path) / f"batch_{g.user['id']}.csv"
        if not f.exists():
            abort(404)
        return Response(f.read_text(encoding="utf-8"), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=pdoctor-batch-results.csv"})

    # ------------------------------------------------------------------ JSON API
    @app.route("/api/predict", methods=["POST"])
    @api_required
    def api_predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object."), 400
        clean, errors = schema.validate(data, predictor.occupations)
        if errors:
            return jsonify(error="Validation failed", fields=errors), 422
        r = predictor.predict(clean, data.get("model"))
        return jsonify(prediction=r["label"], confidence=round(r["confidence"], 4), model=r["model"],
                       probabilities={k: round(v, 4) for k, v in r["probs"].items()},
                       votes=r["votes"], disclaimer=DISCLAIMER)

    @app.route("/api/metrics")
    @api_required
    def api_metrics():
        return jsonify(best=predictor.best, models={k: {m: round(v, 4) for m, v in d.items() if isinstance(v, float)}
                                                    for k, d in predictor.meta["models"].items()})

    # ------------------------------------------------------------------ errors
    @app.errorhandler(400)
    def e400(e):
        return render_template("error.html", code=400, title="Bad request", msg=getattr(e, "description", "")), 400

    @app.errorhandler(404)
    def e404(e):
        return render_template("error.html", code=404, title="Page not found",
                               msg="The page you are looking for does not exist or you do not have access to it."), 404

    @app.errorhandler(413)
    def e413(e):
        return render_template("error.html", code=413, title="Request too large", msg="That request was too big."), 413

    @app.errorhandler(500)
    def e500(e):
        return render_template("error.html", code=500, title="Something went wrong",
                               msg="An unexpected error occurred. Please try again."), 500

    @app.cli.command("seed-demo")
    def seed_demo():
        """Create a demo account (demo / Demo1234) - for local demos only."""
        d = db.get_db()
        if not d.execute("SELECT 1 FROM users WHERE username='demo'").fetchone():
            d.execute("INSERT INTO users (username, full_name, email, phone, password_hash) VALUES (?,?,?,?,?)",
                      ("demo", "Demo User", "demo@example.com", "", generate_password_hash("Demo1234")))
            d.commit()
        print("Demo account ready:  username=demo  password=Demo1234")

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)),
                     debug=os.environ.get("FLASK_DEBUG") == "1")
