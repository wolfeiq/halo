"""Verify cargo release from complete Gazebo Sim entity-component snapshots."""

import gzip
import hashlib
from pathlib import Path


def component_id(name):
    """Gazebo names component types using 64-bit FNV-1a."""
    value = 14695981039346656037
    for byte in ("gz_sim_components." + name).encode("ascii"):
        value = (value ^ byte) * 1099511628211 & 0xFFFFFFFFFFFFFFFF
    return value


NAME, MODEL, LINK, PARENT, JOINT = map(
    component_id, ("Name", "Model", "Link", "ParentEntity", "DetachableJoint")
)


def inspect_pair(message, carrier, payload):
    entities = message.state.entities

    def unique(name, marker, parent=None):
        found = []
        for entity_id, entity in entities.items():
            comps = entity.components
            if (entity.remove or marker not in comps or comps[marker].remove
                    or NAME not in comps or comps[NAME].component != name.encode()):
                continue
            if parent is not None and (PARENT not in comps or int(comps[PARENT].component) != parent):
                continue
            found.append(entity_id)
        if len(found) != 1:
            raise ValueError(f"Expected one live {name} with parent {parent}, found {found}")
        return found[0]

    carrier_id = unique(carrier, MODEL)
    payload_id = unique(payload, MODEL)
    body = unique("body", LINK, carrier_id)
    crate = unique("crate", LINK, payload_id)
    joints = []
    for entity_id, entity in entities.items():
        if entity.remove or JOINT not in entity.components:
            continue
        joint = entity.components[JOINT]
        if joint.remove:
            continue
        first, second, kind = joint.component.split()
        ends = int(first), int(second)
        if crate in ends:
            if ends != (body, crate) or kind != b"fixed":
                raise ValueError(f"Unexpected attachment of crate {crate}: {joint.component!r}")
            joints.append(entity_id)
    return dict(models=[carrier_id, payload_id], links=[body, crate], joint_entities=sorted(joints))


class WorldStateReader:
    def __init__(self, node, world, folder):
        self.node = node
        self.world = world
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)
        self.last = None

    def read(self, carrier, payload, expected_ns):
        from gz.msgs.empty_pb2 import Empty
        from gz.msgs.serialized_map_pb2 import SerializedStepMap

        if self.last is None or self.last[0] != expected_ns:
            ok, msg = self.node.request("/world/" + self.world + "/state", Empty(), Empty, SerializedStepMap, 4000)
            if not ok or not msg.HasField("stats") or not msg.state.entities:
                raise RuntimeError("Gazebo full world state unavailable")
            time = msg.stats.sim_time
            sim_ns = time.sec * 1_000_000_000 + time.nsec
            if not expected_ns <= sim_ns <= expected_ns + 2_000_000:
                raise ValueError(f"World snapshot {sim_ns} does not match paused step {expected_ns}")
            data = msg.SerializeToString()
            digest = hashlib.sha256(data).hexdigest()
            filename = f"{sim_ns}-{digest[:12]}.pb.gz"
            path = self.folder / filename
            if not path.exists():
                path.write_bytes(gzip.compress(data, mtime=0))
            receipt = dict(world=self.world, source="gazebo_full_world_state", sim_ns=sim_ns,
                           iterations=msg.stats.iterations, snapshot="world-states/" + filename,
                           sha256=digest, entity_count=len(msg.state.entities))
            self.last = (expected_ns, msg, receipt)
        _, msg, receipt = self.last
        return {**receipt, "carrier": carrier, "payload": payload, **inspect_pair(msg, carrier, payload)}


def confirmed_release(before, after, command_ns, deadline_ns):
    """Require the same live links and a real fixed joint before the detach command."""
    if not before or not after or command_ns is None:
        return False
    identity = ("world", "carrier", "payload", "models", "links")
    return (all(before[k] == after[k] for k in identity)
            and before["source"] == after["source"] == "gazebo_full_world_state"
            and len(before["joint_entities"]) == 1 and not after["joint_entities"]
            and before["sim_ns"] <= command_ns < after["sim_ns"] <= deadline_ns
            and before["iterations"] < after["iterations"])

