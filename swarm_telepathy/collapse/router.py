"""Serialized budget reservations and pin-checked cached OpenRouter calls."""

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request

from .common import LOCAL, P, digest

DB = LOCAL / "router.sqlite"
LIMIT = P["language"]["router"]["effective_key_cap_usd"]
ROUTES = P["language"]["models_slug_provider_quantization_usd_per_million_input_output"]


def connect():
    db = sqlite3.connect(DB, timeout=60)
    db.execute("PRAGMA busy_timeout=60000")
    return db


def setup():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, arm TEXT, body TEXT, status INT, reserved REAL, cost REAL, raw TEXT, started REAL, ended REAL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS tally (id INTEGER PRIMARY KEY, amount REAL)")
        db.execute("INSERT OR IGNORE INTO tally VALUES(1,0)")


def call(arm, system, user, salt, cap=None, fields=None):
    slug, tag, quant, inp, out = ROUTES[arm]
    gen = arm.startswith("gen_")
    role = "generation" if gen else "checker" if arm == "check" else "evaluation"
    budget = P["language"]["router"]["reply_token_caps"][role]
    tokens = min(cap or budget, budget)
    body = {
        "model": slug,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.7 if gen else 0,
        "max_tokens": tokens,
        "provider": {"only": [tag], "order": [tag], "allow_fallbacks": False, "quantizations": [quant]},
    }
    if arm in ("gen_a", "gen_hold", "large_b"):
        body["reasoning"] = {"enabled": False}
    elif arm == "large_a":
        # DeepInfra GPT-OSS requires reasoning (HTTP 400 if disabled).
        # Omit optional reasoning output without disabling required computation.
        body["reasoning"] = {"exclude": True}
    if fields:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "radio",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": fields,
                    "required": list(fields),
                    "additionalProperties": False,
                },
            },
        }
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    maximum = ((len(data) + 256) * inp + tokens * out) * 1.25 / 1e6
    for attempt in range(3):
        identity = digest(salt, body, attempt)
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,raw FROM calls WHERE id=?", (identity,)).fetchone()
            if row is None:
                if db.execute("SELECT amount FROM tally").fetchone()[0] + maximum > LIMIT:
                    raise RuntimeError("Registered OpenRouter ceiling reached")
                db.execute(
                    "INSERT INTO calls VALUES(?,?,?,0,?,?,NULL,?,NULL)",
                    (identity, arm, data.decode(), maximum, maximum, time.time()),
                )
                db.execute("UPDATE tally SET amount=amount+?", (maximum,))
        if row is None:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=data,
                headers={
                    "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                    "Content-Type": "application/json",
                },
            )
            status = 0
            cost = maximum
            try:
                payload = json.load(urllib.request.urlopen(req, timeout=110))
                status = int(payload.get("error", {}).get("code", 200))
                if status == 200:
                    cost = float(payload["usage"]["cost"])
            except urllib.error.HTTPError as ex:
                status = ex.code
                cost = 0
                try:
                    payload = json.loads(ex.read())
                except ValueError:
                    payload = {"error": {"code": status}}
            except (OSError, ValueError, TypeError, KeyError) as ex:
                status = 599
                payload = {"error": {"code": status, "type": type(ex).__name__}}
            with connect() as db:
                db.execute(
                    "UPDATE calls SET status=?,cost=?,raw=?,ended=? WHERE id=?",
                    (status, cost, json.dumps(payload), time.time(), identity),
                )
                db.execute("UPDATE tally SET amount=amount+?", (cost - maximum,))
            if cost > maximum:
                raise RuntimeError("Observed price exceeded per-call reserve")
        else:
            status, raw = row
            if status == 0:
                raise RuntimeError("Incomplete request in ledger")
            payload = json.loads(raw)
        if status == 200:
            provider = payload.get("provider", "").lower().replace(" ", "-")
            if provider != tag.split("/")[0]:
                raise RuntimeError("Provider pin mismatch " + provider)
            return identity, payload["choices"][0]["message"]["content"] or ""
        if status not in (408, 429, 500, 502, 503, 504, 599):
            raise RuntimeError(f"OpenRouter {arm} HTTP {status}")
        if row is None:
            time.sleep((15 if status == 429 else 2) * 2**attempt)
    raise RuntimeError("Transient retry cap exhausted")


def summary():
    with connect() as db:
        return {
            arm: {"calls": n, "billed_or_reserved": round(cost, 8), "accepted": ok}
            for arm, n, cost, ok in db.execute("SELECT arm,count(*),sum(cost),sum(status=200) FROM calls GROUP BY arm")
        }
