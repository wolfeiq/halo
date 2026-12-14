"""Generate, validate and freeze complete site utterances. No templated test messages."""

import concurrent.futures
import json
import re

from .common import LOCAL, P, digest, panels, rng, write
from .router import call, setup, summary
from .sites import cards, site


def frame(kind, sender, text, *anchors):
    return {"type": kind, "sender": sender, "meaning": text, "anchors": list(anchors)}


def frames(s, split):
    result = {}
    deck = cards(s, split)
    idx = s["sop"]["threshold"]
    tag = s["fixtures"][idx]["label"]
    for i, c in enumerate(deck):
        who = c["who"]
        for role, typ in (("scout", "REPORT"), ("explorer", "ANSWER")):
            v = c[role]
            facts = [who, c["symptom"], v["via"], v["object"], v["label"], v["confidence"]]
            attr = " ".join(v[k] for k in ("color", "damage") if v[k] != "unknown")
            facts += [w for w in attr.split() if w]
            lead = "Sighting" if typ == "REPORT" else "In reply, I confirm"
            result[f"{typ}{i}"] = frame(
                typ,
                role,
                f"{lead} {who}, {c['symptom']}, through the {v['via']} to the {attr} {v['object']} marked {v['label']}. Confidence {v['confidence']}.",
                *facts,
            )
        label = c["scout"]["label"]
        result[f"NEGATION{i}"] = frame(
            "NEGATION", "scout", f"Exclude {label} for {who}. That is not the person's location.", who, label
        )
        result[f"RETRACT{i}"] = frame(
            "RETRACT", "scout", f"Withdraw my earlier report of {who} at {label} entirely.", who, label
        )
        result[f"AMEND{i}"] = frame(
            "AMEND",
            "scout",
            f"Correction for {who}. Use the report at {label} instead of the earlier location.",
            who,
            label,
        )
    for who, other in (("Amber", "Birch"), ("Birch", "Amber")):
        result["PRIORITY" + who] = frame(
            "PRIORITY", "supervisor", f"Change the order. Treat {who} before {other}.", who, other
        )
        result["CONDITIONAL" + who] = frame(
            "CONDITIONAL",
            "supervisor",
            f"If the amber lamp is on, serve {who} first. Otherwise start with {other}.",
            who,
            other,
        )
        result["ORDER" + who] = frame(
            "ANSWER", "supervisor", f"Order confirmed. {who} is first, then {other}.", who, other
        )
    result["HAZARD"] = frame(
        "HAZARD",
        "explorer",
        f"Keep clear of {tag} from tick 32 to 60. Risk of {P['sites'][s['kind']]['hazard']}.",
        tag,
        "32",
        "60",
        P["sites"][s["kind"]]["hazard"],
    )
    result["CLEAR"] = frame(
        "ANSWER", "explorer", f"Clearance granted for service. The restriction at {tag} still stands.", tag
    )
    if "-a2" in s["name"]:
        result["CLEAR"] = frame(
            "ANSWER",
            "explorer",
            f"Service clearance granted for this mission. A lit barrier at {tag} still forbids entry.",
            tag,
        )
    for q in ("Amber", "Birch", "clearance", "hazard", "order"):
        result["ASK" + q] = frame(
            "QUESTION",
            "carrier",
            f"Can you confirm the latest {'sighting of ' if q in ('Amber', 'Birch') else ''}{q}?",
            q,
        )
    return result


def alternatives(f):
    m = f["meaning"]
    kind = f["type"]
    names = {"Amber": "Birch", "Birch": "Amber"}

    def other(a):
        return names[a[0]]

    altered = re.sub("Amber|Birch", other, m)
    if altered == m:
        altered = "Cancel this instruction: " + m
    if kind in ("REPORT", "ANSWER") and "Confidence" in m:
        neg = "Withdraw the report. " + m
        wrong = re.sub("high|low", lambda a: "low" if a[0] == "high" else "high", m)
    elif kind == "CONDITIONAL":
        neg = m.replace("is on", "is off")
        wrong = "Unconditionally, " + m.split(", ")[1].split(".")[0] + "."
    elif kind == "HAZARD":
        neg = m.replace("Keep clear of", "It is safe to enter")
        wrong = m.replace("60", "90")
    elif kind == "QUESTION":
        neg = "I am confirming this, not asking: " + m
        wrong = "Do you need a rescue team?"
    elif kind in ("NEGATION", "RETRACT", "AMEND"):
        neg = "Confirm and keep the original report at this location."
        wrong = "Cancel both victims' assignments and wait."
    else:
        neg = "No clearance, both operations are suspended."
        wrong = "No order change; ask again later."
    return list(dict.fromkeys([m, altered, neg, wrong]))


def lexical(f, text):
    if not isinstance(text, str) or len(text) > 370 or len(text) < 8:
        return "length"
    if any(not re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.I) for a in f["anchors"]):
        return "anchor"
    if sorted(re.findall(r"\d+", text)) != sorted(re.findall(r"\d+", f["meaning"])):
        return "number"
    if "Confidence" in f["meaning"] and re.search(r"\b(?:not|ignore|cancel|retract)\b", text, re.I):
        return "polarity"
    if f["type"] == "CONDITIONAL" and not re.search(r"\b(if|when|unless|should|otherwise|on|lit)\b", text, re.I):
        return "scope"
    return None


def keyed(arm, sys, inputs, salt, field):
    keys = [f"row{i}" for i in range(len(inputs))]
    fields = dict.fromkeys(keys, field)
    prompt = json.dumps(dict(zip(keys, inputs, strict=True)), separators=(",", ":"))
    ident, raw = call(arm, sys, prompt, salt, fields=fields)
    try:
        out = json.loads(raw)
    except ValueError:
        out = {}
    return ident, [out.get(k) if isinstance(out, dict) else None for k in keys]


def checker(items, salt):
    tasks = []
    truth = []
    for j, (f, text) in enumerate(items):
        choices = alternatives(f)
        rng("phrasing", salt, j).shuffle(choices)
        truth.append(choices.index(f["meaning"]))
        tasks.append({"received": text, "meanings": dict(enumerate(choices))})
    system = "Decode radio messages independently. Each row has a transmission and numbered alternative meanings. Return the number of the equivalent meaning per key. Use -1 for changed facts, ambiguity, missing conditions, or no match. Check identity, order, confidence and polarity. Ordinary radio shorthand and paraphrasing are allowed."
    ident, guess = keyed("check", system, tasks, salt, {"type": "integer", "enum": [-1, 0, 1, 2, 3]})
    return ident, [a == b and type(b) is int for a, b in zip(truth, guess, strict=True)]


def group(s, split, model, items, forbidden, *, amendment3=False):
    todo = items
    kept = {}
    log = []
    previous = {}
    for attempt in range(5):
        if not todo:
            break
        stamp = [s["name"], split, model, digest(items), attempt]
        if amendment3:
            if (s["name"], split, model, [k for k, _ in items]) != ("mine-a20", "test-iid", "gen_a", ["REPORT15"]):
                raise ValueError("Amendment 3 is limited to one frame")
            stamp = ["amendment-3", *stamp]
            previous["REPORT15"] = (
                previous.get("REPORT15", "Missing required literal symptom.")
                + " Include the exact standalone adjective thirsty, spelled t-h-i-r-s-t-y. Keep the two words 'Birch, thirsty' together."
            )
        if model == "grammar":
            words = [f["meaning"] for _, f in todo]
            origin = "grammar"
        else:
            spec = P["sites"][s["kind"]]
            system = (
                "Write concise incident-radio messages in natural English. Site: "
                + s["kind"]
                + ". "
                + spec["style"]
                + " Return one natural, complete string per key. Rephrase in field language. Preserve each required term literally including route and victim, exact number strings, confidence and polarity. Use short radio prose, no JSON inside any message and no numbered lists. Never name a speaker other than the stated source. Do not copy the meaning verbatim. Vary syntax, use idiomatic references, include exact engraved labels."
            )
            if "-a2" in s["name"]:
                styles = [
                    "Plain, precise, unambiguous. Lead with the main fact.",
                    "Use a natural radio check-in, followed by the detail.",
                    "Lead with the subject or sign when possible.",
                    "Use short complete sentences and finish with 'over'.",
                    "Use a brief field update in the first person when possible.",
                ]
                rng("phrasing", s["name"], split, digest(items)).shuffle(styles)
                system += (
                    " "
                    + styles[attempt]
                    + " Preserve all facts. No invented numbers, locations, observations or movements. Include each required string verbatim even if a synonym seems more natural. Use 'confidence high' or 'confidence low' as given. Report a location, not movement. Preserve negations. Excluding a place never cancels the casualty. A question must explicitly ask to confirm and end with a question mark. Preserve the exact if and otherwise branches and names. Do not invent a speaker."
                )
                if attempt:
                    system += " Fix previous failures. Restructure the wording while keeping the exact factual terms. Prefer close rephrasing and plain, complete English."
            elif split != "train":
                system += (
                    "Never add locations, numbers, times, or movements. Include each required string verbatim, e.g. 'limping' must be 'limping', 'low' must be 'low'. Give uncertainty as a confidence level, never with 'not'. Write questions with a question mark, explicitly asking to confirm. Avoid these past exact messages: "
                    + json.dumps(
                        sorted(
                            w
                            for w in forbidden
                            if any(all(term.lower() in w for term in f["anchors"]) for _, f in todo)
                        )[:15]
                    )
                )
            prompt = [
                {"meaning": f["meaning"], "required": f["anchors"], "feedback": previous.get(k, "")} for k, f in todo
            ]
            origin, words = keyed(model, system, prompt, stamp, {"type": "string"})
        stage = []
        retry = []
        reasons = {}
        for (k, f), w in zip(todo, words, strict=True):
            if split != "train":
                from .audit import revised  # noqa: PLC0415

                why = revised(f, w)
            else:
                why = lexical(f, w)
            if not why and w.casefold().strip() in forbidden:
                why = "already used in training; use new wording"
            if why:
                reasons[k] = why
                retry.append((k, f))
            else:
                stage.append((k, f, w))
        check = None
        if stage:
            check, ok = checker([(f, w) for k, f, w in stage], stamp)
            for (k, f, w), passed in zip(stage, ok, strict=True):
                if passed:
                    kept[k] = {"text": w, "source": model, "origin": origin, "check": check, "frame": f}
                else:
                    retry.append((k, f))
                    reasons[k] = "meaning check failed; keep all details and polarity"
        log.append(
            {"attempt": attempt, "source": model, "request": origin, "check": check, "n": len(todo), "reject": reasons}
        )
        todo = retry
        previous = reasons
    return kept, log, [k for k, _ in todo]


def bankpath(split, name):
    raise RuntimeError("Retired bank. Use collapse.a2.bankpath instead.")


def execute():
    setup()
    # Each client is generated independently, with one global concurrency limit.
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        queue = []
        for split, name in panels():
            dest = bankpath(split, name)
            review = LOCAL / "structured-review" / split / (name + ".json")
            if dest.exists() or review.exists():
                continue
            if split != "train" and any(not bankpath(part, key).exists() for part, key in panels() if part == "train"):
                break
            s = site(name)
            fs = frames(s, split)
            tasks = []
            role = (
                "gen_hold"
                if split == "test-new-generator"
                else ("gen_a" if (int(name[-1]) + list(P["rosters"]).index(split)) % 2 == 0 else "gen_b")
            )
            allowed = [role, "grammar"] if split == "train" else [role]
            forbidden = set()
            train = bankpath("train", name)
            if split != "train" and train.exists():
                earlier = json.loads(train.read_bytes())
                forbidden = {x["text"].casefold().strip() for bank in earlier.values() for x in bank.values()}
            for model in allowed:
                listed = list(fs.items())
                for j in range(0, len(listed), 12):
                    tasks.append((s, split, model, listed[j : j + 12], forbidden))
            jobs = [pool.submit(group, *t) for t in tasks]
            queue.append((split, name, dest, allowed, tasks, jobs))
        for split, name, dest, allowed, tasks, jobs in queue:
            banks = {m: {} for m in allowed}
            logs = []
            pending = []
            errors = []
            for task, job in zip(tasks, jobs, strict=True):
                try:
                    accepted, events, failed = job.result()
                except RuntimeError as err:
                    errors.append(str(err))
                    continue
                banks[task[2]].update(accepted)
                logs.extend(events)
                pending.extend(failed)
            if errors:
                print("Error", split, name, errors, flush=True)  # noqa: T201
                continue
            write(LOCAL / "structured-review" / split / (name + ".json"), {"log": logs, "unresolved": pending})
            if pending:
                print("Unresolved", split, name, pending, flush=True)  # noqa: T201
                continue
            write(dest, banks)
            print(split, name, "accepted", sum(map(len, banks.values())), summary(), flush=True)  # noqa: T201


if __name__ == "__main__":
    execute()
