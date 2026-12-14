"""Audit public-map search and a two-tick perfect reply on registered open delivery cases."""

import csv
import gzip
import hashlib
import io
import itertools
import json
import tarfile
from collections import Counter
from pathlib import Path

from swarm_telepathy.delivery_env import COMPASS, distances_to
from swarm_telepathy.delivery_procedural import ProceduralCases

from .prepare import REPO

RESULT = REPO / "swarm_telepathy/results/recovery-controls-v2"
CACHE = REPO / ".cache/recovery-controls-v2"
NATIVE = REPO / ".cache/native-dev"
STUDIES = REPO / "swarm_telepathy/results"
DEADLINES = {"registered": None, "fixed405": 405, "plus60": 60, "plus120": 120, "plus240": 240}
DEPART, INSPECT, MOVE, SETTLE = 48, 9, 30, 105


def objects(data, name):
    if name.endswith(".gz"):
        data = gzip.decompress(data)
        name = name[:-3]
    if name.endswith("jsonl"):
        return (json.loads(l) for l in data.splitlines() if l)
    rows = json.loads(data)
    return rows if isinstance(rows, list) else [rows]


def archived(path, accept):
    with tarfile.open(path) as a:
        for m in a:
            if m.isfile() and accept(m.name):
                yield str(path.relative_to(REPO)) + "!" + m.name, list(objects(a.extractfile(m).read(), m.name))


def sources():
    for path in sorted(STUDIES.glob("carrier-navigation*/*layouts.tar.xz")):
        yield from archived(path, lambda n: n.endswith(".jsonl"))
    yield from archived(
        STUDIES / "carrier-navigation/evidence.tar.gz",
        lambda n: (
            n.endswith(("/cases.jsonl", "/train_cases.jsonl", "/development_cases.jsonl"))
            or n.startswith("./C/run/procedural-")
            and n.endswith(".json")
        ),
    )
    for p in (REPO / "swarm_telepathy/archive/trial-extra").glob("delivery-*.tar.gz"):
        yield from archived(
            p, lambda n: Path(n.removesuffix(".gz")).name in {"development_cases.jsonl", "train_cases.jsonl"}
        )
    yield from archived(
        STUDIES / "native-development-f01273d7/native-trials/evidence.tar.xz.part-000",
        lambda n: n.endswith("/cases.json"),
    )
    files = list((REPO / ".cache/unaided-navigation-v1/open").glob("*.jsonl"))
    for name in ("first-update-preview.jsonl", "train_cases.jsonl", "development_cases.jsonl"):
        files.append(NATIVE / "joint-preparation-f01273d7" / name)
    for folder in ("paired12", "ivory-release", "navigation-retest", "confirmation", "unadapted-native"):
        for sub in (
            "cases.json",
            "fresh-cases.json",
            "smoke/cases.json",
            "verified/preflight/cases.json",
            "route/smoke/cases.json",
            "verified/smoke/cases.json",
        ):
            p = NATIVE / (folder + "-f01273d7") / sub
            if p.exists():
                files.append(p)
    files.append(REPO / ".cache/recovery-pair-v1/fixture.json")
    for p in sorted(files):
        yield str(p.relative_to(REPO)), list(objects(p.read_bytes(), p.name))
    yield from earlier_sources()


def earlier_sources():
    packages = REPO / "swarm_telepathy/archive/packages"
    with tarfile.open(STUDIES / "carrier-navigation/evidence.tar.gz") as arc:
        fixed = json.load(arc.extractfile("./inputs/procedural-exclusions.json"))
    kit = packages / "swarm-telepathy-online-kit.tar.gz"
    with tarfile.open(kit) as arc:
        for split in ("train", "development"):
            member = "./review-data/" + split + "_cases.jsonl"
            yield kit.name + "!" + member, list(objects(arc.extractfile(member).read(), member))
        pilot = ProceduralCases(fixed, seed=1561)
        for stage in json.load(arc.extractfile("./evidence/pilot/carrier-updates.json")):
            data = pilot.generate(update=stage["step"], count=4, difficulty=stage["curriculum"]["difficulty"])
            assert data["audit"] == stage["curriculum"]["evidence"]
            yield "pilot/update-" + str(stage["step"]), data["cases"]
        for epoch in (1, 2):
            name = f"./evidence/radio/carrier-epoch{epoch}-evidence.tar.xz"
            with tarfile.open(fileobj=io.BytesIO(arc.extractfile(name).read())) as sub:
                for m in sub:
                    if (
                        len(Path(m.name).parts) == 2
                        and Path(m.name).name.startswith("procedural-")
                        and m.name.endswith(".json")
                    ):
                        yield name + "!" + m.name, json.load(sub.extractfile(m))
    # These are generated scale checks; retain them in a dedicated cohort.
    path = packages.parent / "trial-extra/delivery-procedural-review-001.tar.gz"
    with tarfile.open(path) as a:
        state = json.load(a.extractfile("delivery-procedural-review/scale-allocator-state.json"))
        allocator = ProceduralCases(fixed, seed=state["master_seed"])
        cases = []
        for line in a.extractfile("delivery-procedural-review/scale-updates.jsonl"):
            rec = json.loads(line)
            data = allocator.generate(update=rec["update"], count=rec["cases"], difficulty=rec["difficulty"])
            assert data["audit"] == rec
            cases.extend(dict(row, split="scale_audit") for row in data["cases"])
        yield path.name + "!regenerated", cases
    for version in (3, 4):
        path = packages / f"hard-delivery-v{version}.tar.gz"
        with tarfile.open(path) as a:
            scenes = ["isaac", "gazebo"] if version == 3 else ["isaac"]
            for scene in scenes:
                prefix = f"handoff-v{version}/{scene}/"
                settings = json.load(a.extractfile(prefix + "settings.json"))
                rows = []
                for m in json.load(a.extractfile(prefix + "maps.json")):
                    s = settings[m["map_id"]]
                    if s["split"] in {"train", "development", "dev", "validation"}:
                        rows.append(
                            dict(map_row=m, settings=s, split="train" if s["split"] == "train" else "development")
                        )
                yield path.name + "!" + prefix, rows
            if version == 4:
                rows = []
                for item in json.load(a.extractfile("handoff-v4/gazebo/layouts.json")):
                    if item["split"] not in {"train", "development", "dev", "validation"}:
                        continue
                    for gate in item["conditions"]:
                        s = dict(item["settings"], changed=gate == "closed")
                        rows.append(
                            dict(
                                map_row=dict(item, map_id=item["geometry_id"]),
                                settings=s,
                                split="train" if item["split"] == "train" else "development",
                            )
                        )
                yield path.name + "!gazebo", rows


class Map:
    def __init__(self, case):
        cfg = case["settings"]
        m = case["map_row"]
        grid = list(m["prior"])
        if cfg["changed"]:
            r, c = m["update"]
            grid[r] = grid[r][:c] + "#" + grid[r][c + 1 :]
        docks = {b["bay"]: tuple(b["cell"]) for b in cfg["bays"].values()}
        self.names = sorted(docks)
        self.target = cfg["bays"][COMPASS[cfg["target_direction"]]]["bay"]
        cells = dict(docks, start=tuple(m["start"]))
        self.d = {}
        for name, cell in docks.items():
            field = distances_to(grid, cell)
            for other, pos in cells.items():
                self.d[other, name] = field.get(pos, 10**6)
        self.deadline = cfg["deadline_step"]
        self.budget = cfg.get("move_budget", 36)
        self.key = hashlib.sha256(
            json.dumps(
                [grid, m["start"], sorted(docks.items()), self.target, self.deadline, self.budget],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    def choose(self, cell, remaining, tick, deadline):
        def cost(order):
            now = tick
            here = cell
            total = 0
            fits = 0
            for dock in order:
                now += MOVE * self.d[here, dock] + INSPECT
                fits += now <= deadline
                total += now
                here = dock
            return -fits, total, order

        return min(itertools.permutations(sorted(remaining)), key=cost)[0]

    def trial(self, first, deadline, mode, answer=None, radio_cost=2):
        here = "start"
        tick = DEPART
        moves = 0
        rejected = []
        route = []
        scans = []
        goal = first
        while True:
            moves += self.d[here, goal]
            tick += MOVE * self.d[here, goal] + INSPECT
            route.append(goal)
            if moves > self.budget or tick > deadline:
                return False, route, scans, tick
            scans.append(tick)
            if goal == self.target:
                return tick + SETTLE <= deadline, route, scans, tick + SETTLE
            rejected.append(goal)
            remaining = set(self.names) - set(rejected)
            if len(rejected) == 1 and mode != "search":
                tick += radio_cost
                dest = self.target if mode == "oracle" else answer
            else:
                dest = None
            here = goal
            goal = dest if dest in remaining else self.choose(here, remaining, tick, deadline)


def score(writer):
    writer.writerow(
        [
            "case",
            "registration_hash",
            "cohort",
            "authorized",
            "wrong",
            "deadline",
            "first_rejection_tick",
            "searched_route",
            "inspection_ticks",
            "solo_delivery",
            "oracle_delivery",
            "solo_completion_or_first_infeasible_tick",
            "oracle_completion_or_first_infeasible_tick",
        ]
    )
    stats = {}
    sources_info = {}
    seen = set()
    ids = set()
    splits = Counter()
    miss = Counter()
    for source, cases in sources():
        cnt = Counter()
        for row in cases:
            split = row.get("split", row.get("settings", {}).get("split"))
            if split in {"test", "blind"}:
                raise ValueError(f"Unexpected protected data source {source}")
            if "map_row" not in row:
                raise ValueError(source)
            if split in {"confirmation", "probe"}:
                cnt["historical_" + split] += 1
            g = Map(row)
            if g.key in seen:
                cnt["duplicate"] += 1
                continue
            seen.add(g.key)
            ids.add(row["map_row"]["map_id"])
            cohort = (
                "training"
                if split == "train"
                else "development"
                if split in {"development", "selection", None}
                else "historical_" + str(split)
            )
            cnt["unique"] += 1
            splits[cohort] += 1
            for label, offset in DEADLINES.items():
                dl = g.deadline if offset is None else 405 if label == "fixed405" else g.deadline + offset
                for wrong in g.names:
                    if wrong == g.target:
                        continue
                    s, route, inspections, time = g.trial(wrong, dl, "search")
                    o, _, _, ot = g.trial(wrong, dl, "oracle")
                    groups = [cohort, "all_open"]
                    if cohort in {"training", "development"}:
                        groups.append("training_and_development")
                    for group in groups:
                        c = stats.setdefault(group, {}).setdefault(label, Counter())
                        c.update(
                            dict(
                                n=1,
                                search=int(s),
                                oracle=int(o),
                                only_oracle=int(o and not s),
                                only_search=int(s and not o),
                                both=int(o and s),
                                neither=int(not s and not o),
                                first_rejection=int(bool(inspections)),
                            )
                        )
                    if label == "registered":
                        miss[len(inspections), s] += 1
                        writer.writerow(
                            [
                                row["map_row"]["map_id"],
                                g.key,
                                cohort,
                                g.target,
                                wrong,
                                dl,
                                inspections[0] if inspections else "",
                                ">".join(route),
                                "/".join(map(str, inspections)),
                                int(s),
                                int(o),
                                time,
                                ot,
                            ]
                        )
        sources_info[source] = dict(cnt)
    output = dict(
        assumptions=dict(
            departure=DEPART,
            move=MOVE,
            inspect=INSPECT,
            settle=SETTLE,
            reply_ticks=2,
            gate="observed post-pickup",
            routing="shortest route to each selected dock; original move budget",
        ),
        unique_registered_tasks=len(seen),
        unique_layout_ids=len(ids),
        cohorts=splits,
        counts=stats,
        source_counts=sources_info,
        registered_inspections={str(k): v for k, v in miss.items()},
    )
    (RESULT / "geometry.json").write_text(json.dumps(output, indent=2))
    print(len(seen), dict(splits), stats["all_open"], flush=True)


def run():
    RESULT.mkdir(exist_ok=True, parents=True)
    with (RESULT / "geometry-cases.csv.gz").open("wb") as file:
        with (
            gzip.GzipFile(fileobj=file, mode="wb", mtime=0, compresslevel=5) as z,
            io.TextIOWrapper(z, encoding="utf-8", newline="") as stream,
        ):
            score(csv.writer(stream))


if __name__ == "__main__":
    run()
