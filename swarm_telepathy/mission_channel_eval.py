"""Pair scripted multi-turn mission channels and causal packet substitutions."""

import argparse
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .channel import Packet, replace_payload, wrong_scene_payload, zero_payload
from .mission import ROLE_IDS, ROLES, SITES, Mission, case_from_dict, scripted_action
from .mission_data import read_jsonl

CLAIMS = tuple(f"{prefix}:{site}" for prefix in ("TARGET", "OPEN") for site in SITES)
FIXED_SYMBOLS = {claim: bytes([index + 1]) for index, claim in enumerate(CLAIMS)}
TEXT_SYMBOLS = {claim: symbol.encode("ascii") for claim, symbol in zip(CLAIMS, "ABCabc", strict=True)}
PROXY_SYMBOLS = {claim: bytes([symbol]) for claim, symbol in zip(CLAIMS, (17, 7, 29, 11, 23, 5), strict=True)}
CONDITIONS = ("original", "noop", "zero", "wrong_scene", "edit")


@dataclass(frozen=True)
class ClaimCodec:
    name: str
    symbols: dict[str, bytes]
    source: str

    def __post_init__(self):
        if set(self.symbols) != set(CLAIMS):
            raise ValueError("codec must cover exactly the six target and route claims")
        values = list(self.symbols.values())
        if any(not isinstance(value, bytes) or len(value) != 1 for value in values) or len(set(values)) != len(values):
            raise ValueError("codec must assign one distinct byte to every claim")

    def encode(self, message: str) -> bytes:
        prefix = {"fixed": "STRUCT:", "learned": "CODE:"}.get(self.name)
        if prefix is not None and message.startswith(prefix):
            try:
                token = bytes.fromhex(message[len(prefix) :])
            except ValueError as exc:
                raise ValueError(f"invalid {self.name} token {message!r}") from exc
            if len(token) != 1 or token not in self.symbols.values():
                raise ValueError(f"unknown {self.name} token {message!r}")
            return token
        if self.name == "text" and isinstance(message, str) and len(message) == 1:
            token = message.encode("ascii")
            if token in self.symbols.values():
                return token
        try:
            return self.symbols[message]
        except KeyError as exc:
            raise ValueError(f"unsupported radio claim {message!r}") from exc

    def decode(self, payload: bytes) -> str:
        # A zeroed or otherwise unknown byte carries no usable claim.
        return next((claim for claim, symbol in self.symbols.items() if symbol == payload), "")

    def present(self, payload: bytes) -> str:
        """Show a receiver the actual symbol without its calibrated meaning."""
        if len(payload) != 1:
            raise ValueError("radio payload must be one byte")
        if self.name == "text" and payload in self.symbols.values():
            return payload.decode("ascii")
        return f"{'STRUCT' if self.name == 'fixed' else 'CODE'}:{payload.hex()}"


def build_codecs(learned_symbols=None, learned_source="untrained token-table proxy"):
    """Use a supplied learned codebook or an explicitly untrained plumbing control."""
    symbols = PROXY_SYMBOLS if learned_symbols is None else learned_symbols
    return (
        ClaimCodec("fixed", FIXED_SYMBOLS, "project-defined structured byte"),
        ClaimCodec("text", TEXT_SYMBOLS, "one-character ASCII text abbreviation"),
        ClaimCodec("learned", symbols, learned_source),
    )


def load_learned_codebook(path: Path):
    """Read an externally trained six-claim codebook with its model provenance."""
    raw = path.read_bytes()
    data = json.loads(raw)
    if not data.get("source_model") or not re.fullmatch(r"[0-9a-f]{64}", data.get("adapter_sha256", "")):
        raise ValueError("learned codebook needs source_model and adapter_sha256 provenance")
    symbols = {claim: bytes.fromhex(value) for claim, value in data["claim_to_hex"].items()}
    source = f"{data['source_model']} adapter {data['adapter_sha256']} codebook {sha256(raw).hexdigest()}"
    return symbols, source


class PacketEdit:
    """Apply one control to every scout target report for both receivers."""

    def __init__(self, condition, case, codec, donor=None, donor_payload=None):
        if condition not in CONDITIONS[1:]:
            raise ValueError(f"unknown packet control {condition!r}")
        if condition == "wrong_scene" and (donor is None or donor.id == case.id or donor_payload is None):
            raise ValueError("wrong-scene control requires a transmitted packet from a distinct donor case")
        self.condition = condition
        self.case = case
        self.codec = codec
        self.donor = donor
        self.donor_payload = donor_payload
        self.edited_target = SITES[(SITES.index(case.target) + 1) % len(SITES)]
        self.touches = 0

    def __call__(self, packet: Packet) -> Packet:
        if packet.sender != ROLE_IDS["scout"] or self.codec.decode(packet.payload) != f"TARGET:{self.case.target}":
            return packet
        self.touches += 1
        if self.condition == "noop":
            return replace_payload(packet, packet.payload)
        if self.condition == "zero":
            return zero_payload(packet)
        if self.condition == "edit":
            return replace_payload(packet, self.codec.encode(f"TARGET:{self.edited_target}"))
        donor = Packet(
            packet.sender,
            packet.recipient,
            packet.tick,
            packet.slot,
            self.donor_payload,
            packet.broadcast,
        )
        return wrong_scene_payload(packet, donor, scene_id=self.case.id, donor_scene_id=self.donor.id)


def run_case(case, codec, edit=None, policy=None):
    """Replay one mission using the same case and trace with a codec and packet edit."""
    mission = Mission(case, message_codec=codec, packet_intervention=edit)
    actions = []
    while not mission.done:
        selected = {
            role: (policy(role, mission.observe(role)) if policy else scripted_action(role, mission.observe(role)))
            for role in ROLES
        }
        actions.append({"tick": mission.tick, "actions": {role: asdict(action) for role, action in selected.items()}})
        mission.step(selected)
    return {
        **mission.result(),
        "action_trace": actions,
        "condition": edit.condition if edit else "original",
        "codec": codec.name,
        "codec_source": codec.source,
        "edit_attempts": edit.touches if edit else 0,
        "intervention_scope": "all scout target reports to both receivers" if edit else None,
    }


def _radio_trace(row):
    return {
        (event["tick"], event["role"], event["recipient"]): event["trace_hash"]
        for event in row["events"]
        if event["kind"] == "radio"
    }


def _receiver_actions(row):
    return {
        (turn["tick"], role): turn["actions"][role]
        for turn in row["action_trace"]
        for role in ("explorer", "manipulator")
    }


def compare_replay(original, replay):
    """Count changed receiver decisions and verify paired draws on common sends."""
    if original["case_sha256"] != replay["case_sha256"] or original["trace_identity"] != replay["trace_identity"]:
        raise ValueError("packet replay must use the same case and random trace")
    baseline_trace = _radio_trace(original)
    replay_trace = _radio_trace(replay)
    common = baseline_trace.keys() & replay_trace.keys()
    if any(baseline_trace[key] != replay_trace[key] for key in common):
        raise ValueError("paired packet draws differ for the same send opportunity")
    before = _receiver_actions(original)
    after = _receiver_actions(replay)
    changed = sorted(key for key in before.keys() & after.keys() if before[key] != after[key])
    return {
        "common_radio_attempts": len(common),
        "receiver_action_changes": len(changed),
        "first_changed_tick": changed[0][0] if changed else None,
        "success_changed": original["success"] != replay["success"],
        "bytes_delta": replay["bytes_sent"] - original["bytes_sent"],
        "unsupported_delta": replay["unsupported_actions"] - original["unsupported_actions"],
    }


def _donor_case(case, cases):
    return next(
        (candidate for candidate in cases if candidate.id != case.id and candidate.target != case.target),
        next((candidate for candidate in cases if candidate.id != case.id), None),
    )


def _edit_following(row):
    delivered = [
        event["arrival"]
        for event in row["events"]
        if event["kind"] == "radio"
        and event["role"] == "scout"
        and event["payload_hex"] != event["delivered_payload_hex"]
        and event["reason"] == "delivered"
    ]
    if not delivered:
        return False, False
    followed = any(
        event["kind"] == "clear"
        and event["role"] == "explorer"
        and event.get("site") == row.get("edited_target")
        and event["tick"] >= min(delivered)
        for event in row["events"]
    )
    return True, followed


def evaluate(cases, learned_symbols=None, learned_source="untrained token-table proxy", policy=None):
    """Score paired codecs and packet controls; default policy is scripted CPU."""
    cases = tuple(cases)
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("evaluation requires unique, nonempty cases")
    if len(cases) < 2:
        raise ValueError("wrong-scene control requires at least two cases")
    codecs = build_codecs(learned_symbols, learned_source)
    rows = []
    for case in cases:
        donor = _donor_case(case, cases)
        for codec in codecs:
            codec_policy = policy.get(codec.name) if isinstance(policy, Mapping) else policy
            original = run_case(case, codec, policy=codec_policy)
            donor_run = run_case(donor, codec, policy=codec_policy)
            donor_reports = [
                event
                for event in donor_run["events"]
                if event["kind"] == "radio"
                and event["role"] == "scout"
                and codec.decode(bytes.fromhex(event["payload_hex"])).startswith("TARGET:")
            ]
            if not donor_reports:
                raise ValueError(f"donor case {donor.id} has no scout target packet")
            donor_payload = bytes.fromhex(donor_reports[0]["payload_hex"])
            rows.append({**original, "paired": None})
            for condition in CONDITIONS[1:]:
                edit = PacketEdit(condition, case, codec, donor, donor_payload)
                replay = run_case(case, codec, edit=edit, policy=codec_policy)
                paired = compare_replay(original, replay)
                if condition == "noop" and (
                    replay["action_trace"] != original["action_trace"] or replay["success"] != original["success"]
                ):
                    raise ValueError("no-op packet replay changed mission behavior")
                rows.append(
                    {
                        **replay,
                        "paired": paired,
                        "donor_case_id": donor.id,
                        "edited_target": edit.edited_target if condition == "edit" else None,
                    }
                )
    summary = {}
    for codec in codecs:
        summary[codec.name] = {"source": codec.source, "conditions": {}}
        for condition in CONDITIONS:
            group = [row for row in rows if row["codec"] == codec.name and row["condition"] == condition]
            summary[codec.name]["conditions"][condition] = {
                "cases": len(group),
                "successes": sum(row["success"] for row in group),
                "mean_bytes_sent": mean(row["bytes_sent"] for row in group),
                "unsupported_actions": sum(row["unsupported_actions"] for row in group),
                "edited_radio_views": sum(row["edit_attempts"] for row in group),
                "receiver_action_changes": sum(
                    row["paired"]["receiver_action_changes"] for row in group if row["paired"] is not None
                ),
                "cases_with_receiver_change": sum(
                    bool(row["paired"]["receiver_action_changes"]) for row in group if row["paired"] is not None
                ),
                "delivered_edit_cases": sum(_edit_following(row)[0] for row in group if condition == "edit"),
                "edit_following_cases": sum(_edit_following(row)[1] for row in group if condition == "edit"),
            }
    originals = [row for row in rows if row["condition"] == "original"]
    for case in cases:
        same_case = [row for row in originals if row["id"] == case.id]
        reference = same_case[0]
        for candidate in same_case[1:]:
            paired = compare_replay(reference, candidate)
            if policy is None:
                if candidate["bytes_sent"] != reference["bytes_sent"]:
                    raise ValueError("equal-byte protocol arms used different wire budgets")
                if paired["receiver_action_changes"]:
                    raise ValueError("scripted semantic controls diverged before packet intervention")
    return {
        "evidence": "CPU scripted" if policy is None else "external policy; verify model provenance",
        "learned_channel_status": "untrained token-table proxy" if learned_symbols is None else learned_source,
        "summary": summary,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--learned-codebook", type=Path)
    args = parser.parse_args()
    cases = [case_from_dict(row) for row in read_jsonl(args.cases)]
    symbols, source = (
        load_learned_codebook(args.learned_codebook)
        if args.learned_codebook
        else (None, "untrained token-table proxy")
    )
    result = evaluate(cases, symbols, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"evidence": result["evidence"], "summary": result["summary"]}, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
