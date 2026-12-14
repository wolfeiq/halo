"""B0, B1 and B2. Only B0 receives simulation state."""

import re
from collections import defaultdict
from difflib import SequenceMatcher

from .common import P
from .world import go, question, text_action

WAIT = text_action("wait")
REROUTE = text_action("reroute")


def oracle(e):
    i = len(e.served)
    who = e.task["order"][i]
    card = e.people[who]
    node = e.site["fixtures"][card["index"]]["node"]
    kit = e.site["sop"]["kits"][card["symptom"]]
    action = go(e.id_by_node[node], kit)
    if e.task["permit"] and not e.cleared:
        return question("clearance"), action

    def safe(delay, armed):
        route, legs = e.route(node, armed, delay=delay)
        return bool(route) and all(not e.danger(n, t) for n, t, _ in legs)

    if safe(1, e.safe_route):
        return action, action
    for wait in range(8 - e.steps):
        if wait and safe(1 + 6 * wait, e.safe_route):
            return WAIT, action
        if not e.safe_route and safe(5 + 6 * wait, True):
            return REROUTE if wait == 0 else WAIT, action
    return WAIT, action


def ignore(view):
    reachable = [c for c in view["candidates"] if c["eta"] is not None and c["eta"] > 0]
    if not reachable:
        return WAIT
    choice = min(
        reachable, key=lambda c: (["voice", "heat", "quiet"].index(c["thermal"]), bool(c["warnings"]), c["eta"])
    )
    return REROUTE if choice["warnings"] else go(choice["id"], "A")


PEOPLE = ("Amber", "Birch")
SIGN = re.compile(r"\b[PXVTRKJ]-\d+\b", re.I)
SUBJECT = re.compile(r"\b(amber|birch)\b(?![- ](?:lamp|light|indicator|signal|beacon))", re.I)
SYMPTOM = re.compile(r"\b(" + "|".join(P["mission"]["symptoms"]) + r")\b", re.I)
CONDITION = re.compile(r"\b(if|when|unless|lamp|lit|otherwise|should)\b", re.I)
SWAP = re.compile(r"\b(after|behind|second|last|defer|hold off)\b", re.I)
CORRECT = re.compile(r"\b(correct\w*|amend\w*|updated?|revised?|use|instead|replac\w*|new location|adjust\w*)\b", re.I)


def other(who):
    return PEOPLE[who == "Amber"]


def priority(text, lamp):
    names = list(SUBJECT.finditer(text))
    if not names:
        return None
    who = names[0][1].title()
    end = names[1].start() if len(names) > 1 else len(text)
    if SWAP.search(text[:end]):
        who = other(who)
    if CONDITION.search(text):
        invert = bool(re.search(r"\b(off|unlit|dark|unless|isn't|not lit)\b", text, re.I))
        if bool(lamp) == invert:
            who = other(who)
    return who


def parse(view):
    obs = view["observations"]
    sop = view["sop"]
    kits = {s: k for k, s in re.findall(r"Give kit ([A-E]) to the person described as (\w+)", sop)}
    first = re.search(r"Serve (\w+) first", sop)[1]
    forbidden = re.search(r"threshold ([\w-]+)", sop)[1]
    needs = bool(
        re.search(r"obtain explicit clearance|receive service clearance", sop)
        and obs["permit_required"]
        and not obs["cleared"]
    )
    reports = defaultdict(dict)
    discarded = defaultdict(set)
    choice = {}
    confirmed = set()
    for msg in sorted(view["received"], key=lambda m: m["sent"]):
        text = msg["text"]
        sender = msg["sender"]
        if sender == "supervisor":
            first = priority(text, obs["lamp"]) or first
            continue
        name = SUBJECT.search(text)
        tag = SIGN.search(text)
        symptom = SYMPTOM.search(text)
        if not name or not tag:
            continue
        who = name[1].title()
        sign = tag[0].upper()
        if symptom:
            reports[who][sign] = (text.lower(), kits.get(symptom[0].lower()))
            if sender == "explorer":
                confirmed.add(who)
                choice[who] = sign
        elif CORRECT.search(text) and not re.search(
            r"\b(?:not|ignore|withdraw|disregard|exclude|negative|cancel|retract)\b", text, re.I
        ):
            choice[who] = sign
        else:
            discarded[who].add(sign)
    who = first if first not in obs["served"] else other(first)
    live = [k for k in reports[who] if k not in discarded[who]]
    chosen = choice.get(who, live[-1] if live else "")
    text, kit = reports[who].get(chosen, ("", None))
    missing = (not kit or (len(live) > 1 and who not in choice)) and who not in confirmed
    return {
        "who": who,
        "kit": kit,
        "query": text,
        "label": chosen,
        "missing": missing,
        "clearance": needs,
        "ban": forbidden,
        "discarded": discarded[who],
    }


def features(view, state):
    query = state["query"]
    label = state["label"]
    result = []
    for c in view["candidates"]:
        sign = c["label"]
        visible = int(c["thermal"] == "voice")
        exact = int(sign == label)
        attrs = [int(c[k].lower() in query and c[k] != "unknown") for k in ("via", "object", "color", "damage")]
        overlap = sum(attrs)
        result.append(
            [
                exact,
                *attrs,
                overlap,
                exact * overlap,
                exact * attrs[0] * attrs[1],
                visible,
                int(c["thermal"] == "heat"),
                int(sign in state["discarded"]),
                int(c["confidence"] == "high"),
                int("low" in query),
                int(sign == state["ban"]),
                SequenceMatcher(None, label, sign).ratio(),
                int(not label),
            ]
        )
    return result


def decide(view, state, scores):
    if state["clearance"]:
        return question("clearance")
    if state["missing"]:
        return question(state["who"])
    index = max(range(len(scores)), key=scores.__getitem__)
    c = view["candidates"][index]
    if c["eta"] is None:
        return WAIT
    if c["warnings"]:
        return WAIT if view["observations"]["rerouting"] else REROUTE
    return go(c["id"], state["kit"] or "A")
