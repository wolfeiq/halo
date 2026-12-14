"""Byte-level packets and reproducible impaired radio traces for team missions."""

import json
from collections.abc import Collection
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real
from typing import Literal

Protocol = Literal["fixed", "text", "learned"]
HEADER_BYTES = 2
BROADCAST_ID = 255


def encode_payload(protocol: Protocol, value: int | str) -> bytes:
    """Encode a fixed priority, UTF-8 text, or an opaque learned token."""
    if protocol == "text":
        if not isinstance(value, str) or not value:
            raise ValueError("text payload must be a nonempty string")
        return value.encode("utf-8")
    limit = 3 if protocol == "fixed" else 255 if protocol == "learned" else None
    if limit is None or isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= limit:
        raise ValueError(f"invalid {protocol} symbol {value!r}")
    return bytes([value])


def decode_payload(protocol: Protocol, payload: bytes) -> int | str:
    """Decode the wire value; learned token meanings require separate calibration."""
    if protocol == "text":
        return payload.decode("utf-8", errors="strict")
    if protocol not in ("fixed", "learned") or len(payload) != 1:
        raise ValueError(f"invalid {protocol} payload")
    if protocol == "fixed" and payload[0] > 3:
        raise ValueError("fixed priority must be 0 through 3")
    return payload[0]


@dataclass(frozen=True)
class Packet:
    sender: int
    recipient: int
    tick: int
    slot: int
    payload: bytes
    broadcast: bool = False

    def __post_init__(self):
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 254
            for value in (self.sender, self.recipient)
        ):
            raise ValueError("sender and recipient IDs must be bytes from 0 to 254")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (self.tick, self.slot)):
            raise ValueError("tick and slot must be nonnegative integers")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("packet payload must contain at least one byte")

    def wire_bytes(self) -> bytes:
        """Serialize the two-byte source/destination header and exact payload."""
        return bytes((self.sender, BROADCAST_ID if self.broadcast else self.recipient)) + self.payload

    @property
    def wire_size(self) -> int:
        return len(self.wire_bytes())


@dataclass(frozen=True)
class Delivery:
    arrival: int | None
    bytes_sent: int
    reason: str
    trace_hash: str
    loss_draw: float
    delay_ticks: int
    outage_draw: float


def replace_payload(packet: Packet, payload: bytes) -> Packet:
    """Replace content at identical on-wire size while preserving packet metadata."""
    if not isinstance(payload, bytes) or len(payload) != len(packet.payload):
        raise ValueError("intervention payload must match original byte length")
    return Packet(packet.sender, packet.recipient, packet.tick, packet.slot, payload, packet.broadcast)


def zero_payload(packet: Packet) -> Packet:
    """Replace the payload with zero bytes without changing airtime."""
    return replace_payload(packet, bytes(len(packet.payload)))


def wrong_scene_payload(packet: Packet, donor: Packet, *, scene_id: str, donor_scene_id: str) -> Packet:
    """Substitute a different scene's packet at the same wire size."""
    if scene_id == donor_scene_id:
        raise ValueError("wrong-scene control requires a different donor scene")
    return replace_payload(packet, donor.payload)


class ChannelTrace:
    def __init__(self, scene_id: str, seed: int):
        if not scene_id or isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("trace requires a scene ID and integer seed")
        self.scene_id = scene_id
        self.seed = seed

    def _digest(self, packet: Packet, kind: str, *, link_wide: bool = False) -> bytes:
        key = (
            self.scene_id,
            self.seed,
            packet.tick,
            packet.sender,
            packet.recipient,
            None if link_wide else packet.slot,
            kind,
        )
        return sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).digest()

    def transmit(
        self,
        packet: Packet,
        budget: int,
        loss: float,
        max_delay: int,
        outage: bool | float | Collection[int],
        deadline: int,
    ) -> Delivery:
        """Apply paired trace draws; `budget` is bytes remaining before this attempt."""
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError("budget must be a nonnegative byte count")
        if not isinstance(loss, Real) or not 0 <= loss <= 1:
            raise ValueError("loss must be a probability from 0 to 1")
        if isinstance(max_delay, bool) or not isinstance(max_delay, int) or max_delay < 0:
            raise ValueError("max_delay must be a nonnegative integer")
        if isinstance(deadline, bool) or not isinstance(deadline, int):
            raise ValueError("deadline must be an integer tick")

        loss_draw = int.from_bytes(self._digest(packet, "loss")[:8], "big") / 2**64
        delay_ticks = int.from_bytes(self._digest(packet, "delay")[:8], "big") % (max_delay + 1)
        outage_draw = int.from_bytes(self._digest(packet, "outage", link_wide=True)[:8], "big") / 2**64
        trace_values = (
            self.scene_id,
            self.seed,
            packet.tick,
            packet.sender,
            packet.recipient,
            packet.slot,
            max_delay,
            loss_draw,
            delay_ticks,
            outage_draw,
        )
        trace_hash = sha256(json.dumps(trace_values, separators=(",", ":")).encode("utf-8")).hexdigest()

        if isinstance(outage, bool):
            is_out = outage
        elif isinstance(outage, Real):
            if not 0 <= outage <= 1:
                raise ValueError("outage probability must be from 0 to 1")
            is_out = outage_draw < outage
        elif isinstance(outage, Collection):
            is_out = packet.tick in outage
        else:
            raise ValueError("outage must be a boolean, probability, or collection of ticks")

        if packet.wire_size > budget:
            return Delivery(None, 0, "budget", trace_hash, loss_draw, delay_ticks, outage_draw)
        if is_out:
            reason, arrival = "outage", None
        elif loss_draw < loss:
            reason, arrival = "loss", None
        else:
            arrival = packet.tick + 1 + delay_ticks
            reason = "delivered" if arrival <= deadline else "deadline"
            if reason == "deadline":
                arrival = None
        return Delivery(arrival, packet.wire_size, reason, trace_hash, loss_draw, delay_ticks, outage_draw)
