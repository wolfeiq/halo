"""Render the study report from verified results, physical replay manifests and training receipts."""

import argparse
import json
from pathlib import Path

from .unaided_native_panel import BLIND_ORDER

LABEL = {
    "new-raw": "New carrier, raw",
    "new-guard": "New carrier, local guard",
    "cf0-raw": "C-F0-s3, raw",
    "qwen-raw": "Original Qwen carrier, raw",
    "ceiling": "Planner-assisted ceiling",
    "cf0-guard": "C-F0-s3, local guard",
}


def table(head, rows):
    return [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join("---" for _ in head) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ]


def rate(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def format_result(row):
    lo, hi = row["wilson_95"]
    return f"{row['delivered']}/{row['n']} ({rate(lo)}–{rate(hi)})"


def write_report(destination, result, replays):
    pick = result["selected"]
    panels = result["panels"]
    blind = panels["blind"]
    names = ("BG", "BN-gazebo", "BN-isaac")
    passed = result["raw_claim_passed"]
    lines = [
        "# Swarm Telepathy carrier navigation without a route planner",
        "",
        f"**The registered unaided-navigation claim {'passed' if passed else 'did not pass'}.** "
        + "The selected raw carrier delivered "
        + ", ".join(
            f"{blind[n]['new-raw']['delivered']}/{blind[n]['new-raw']['n']} in {label}"
            for n, label in zip(names, ("grid", "Gazebo", "Isaac Sim"), strict=True)
        )
        + ".",
        "",
        f"The adopted carrier was **{pick['arm']} seed {pick['seed']}, round {pick['round']}**. "
        f"Its adapter SHA-256 is \x60{pick['adapter_sha256']}\x60. Scout and explorer used the frozen C-F0-s3 adapter "
        "in every scored condition. Only the carrier adapter or its registered move menu varied. "
        "All training used DAgger. Joint RL received zero updates.",
        "",
        "## Blind deliveries",
        "",
        "Each cell gives deliveries over scheduled missions, with a 95% Wilson interval. "
        "The raw condition used greedy selection over all four compass moves. Guard used only the observed wall and gate mask and visit history. "
        "Physical success required pickup, release and settling at the authorized dock within the simulator deadline.",
        "",
    ]
    lines += table(
        ["Condition", "Grid", "Gazebo", "Isaac Sim"],
        [[LABEL[c], *[format_result(blind[n][c]) for n in names]] for c in BLIND_ORDER],
    )
    lines += [
        "",
        "The registered minimum was 164/192 on grid and 41/48 in each native simulator, plus a two-sided exact McNemar win over the original carrier at p < 0.05 in each environment. Cases were paired within each environment. The two native blind rosters were disjoint.",
        "",
    ]
    tests = []
    for n in names:
        for comparison, t in result["blind_tests"][n]["paired_exact_mcnemar"].items():
            tests.append([n, comparison, t["a_only"], t["b_only"], f"{t['p_two_sided']:.5g}"])
    lines += table(["Panel", "Paired comparison", "First only", "Second only", "Exact p"], tests)
    lines += [
        "",
        "## Junctions, loops and physical outcomes",
        "",
        "Progress is the fraction of all attempted moves that shortened the walkable route to the dispatched dock. "
        "A junction error moves closer in straight-line distance while lengthening that route at a cell with at least two legal exits. "
        "A loop comprises at least three immediate edge reversals in one mission. First deviation is the one-based index of the first attempted non-shortest move. Distances were evaluated offline.",
        "",
    ]
    for n in names:
        lines += [f"### {n}", ""]
        data = []
        for c in BLIND_ORDER:
            m = blind[n][c]
            data.append(
                [
                    LABEL[c],
                    rate(m["progress_rate"]),
                    f"{m['junction_errors']}/{m['junction_decisions']}",
                    m["loop"],
                    m["revisits"],
                    m["known_blocked"],
                    m["median_first_deviation"] or "—",
                    m["first_deviation_seen"],
                ]
            )
        lines += table(
            [
                "Condition",
                "Progress",
                "Junction errors/decisions",
                "Missions with loops",
                "Revisits",
                "Known-blocked attempts",
                "Median first deviation",
                "Missions with a deviation",
            ],
            data,
        )
        lines.append("")
        if n != "BG":
            parts = []
            for c in BLIND_ORDER:
                m = blind[n][c]
                failures = (
                    ", ".join(f"{k} {v}" for k, v in sorted(m["outcomes"].items()) if k != "delivered") or "none"
                )
                parts.append(
                    [
                        LABEL[c],
                        failures,
                        m["clear_move_holds"],
                        m["release_confirmation_failure"],
                        m["obstacle_contact_samples"],
                    ]
                )
            lines += table(
                [
                    "Condition",
                    "Terminal failure attribution",
                    "Clear-move holds",
                    "Unconfirmed releases",
                    "Obstacle contact samples",
                ],
                parts,
            )
            lines += [
                "",
                "Contact samples count measured contacts with walls and the gate. Multiple samples can come from one contact. Time or movement limits and a missed physical release remain failures in the scheduled denominator.",
                "",
            ]
    lines += [
        "## Comparison with planner assistance",
        "",
        "The earlier planner-assisted blind experiment delivered 23/24 on grid, 24/24 in Gazebo and 23/24 in Isaac. Its original-Qwen comparison replaced all three roles and delivered 6/24, 7/24 and 6/24. That earlier comparison used separate, now-spent layouts. "
        "The paired ceiling and original-carrier rows above share the fresh roster with the new raw carrier. "
        "The planner can restrict the menu to route-shortening moves. On the earlier archived panel it offered just one move on 981/1,100 decisions. "
        "The fresh ceiling comparison measures the effect of using the new raw system in place of the earlier assisted system, including the carrier change.",
        "",
        "## Training and selection",
        "",
        "Both arms collected 256 new training layouts per round with the same v5 expert dispatch, a 0.05 expert takeover probability and the same inherited aggregate for each seed. Each refit began at shared SFT step 612, ran one epoch and gave disagreements double weight. Arm N could inject a legal non-shortest action on 15% of carrier turns. Every target came from the expert's accepted shortest moves. A separately recorded learned-dispatch pilot was excluded from selection. "
        "Fresh development and blind rosters had zero footprint overlap with the historical inventory. [Registered protocol](protocol-unaided-v1.json) · [Roster audit](roster-registration.json) · [Dispatch audit](dispatch-provenance.json)",
        "",
        f"Pooling three seeds on K6-dev raw gave N minus X+ = {pick['n_minus_x_pooled_deliveries']:+d} deliveries. The 100,000-draw case-paired sign-flip p-value was {pick['permutation_p']:.5g}. "
        "Rounds stopped after two failures to exceed the running S6 delivery high or after six rounds. Earlier rounds won delivery ties.",
        "",
    ]
    curve = []
    for run, checkpoints in result["s6_curves"].items():
        curve.append([run, *[str(p["delivered"]) for p in checkpoints], *(["—"] * (7 - len(checkpoints)))])
    lines += table(["Arm and seed", "Parent", "Round 1", "Round 2", "Round 3", "Round 4", "Round 5", "Round 6"], curve)
    lines += ["", "Each entry is raw deliveries out of 256 on S6.", "", "## Grid confirmation", ""]
    for panel in ("K6-dev", "K6-tight"):
        lines += [f"### {panel}", ""]
        data = []
        for condition, m in panels["confirmation"][panel].items():
            data.append(
                [
                    condition,
                    f"{m['delivered']}/{m['n']}",
                    rate(m["progress_rate"]),
                    f"{m['junction_errors']}/{m['junction_decisions']}",
                    m["loop"],
                ]
            )
        lines += table(
            ["Condition", "Deliveries", "Progress", "Junction errors/decisions", "Missions with loops"], data
        ) + [""]
    lines += [
        "## Fit by distance and path",
        "",
        "The adopted adapter's greedy carrier move was compared with all accepted shortest moves. The training panel covers visits in its aggregate. The S6 diagnostic covers 2,000 separately collected visits, sampled in proportion to each source's training visits. Every checkpoint's diagnostics are in the results file.",
        "",
    ]
    diag = result["fit"][f"{pick['arm']}-s{pick['seed']}"][str(pick["round"])]
    data = []
    for dist in ("1-2", "3-4", "5-8", "9+"):
        for path in ("on", "off"):
            cells = []
            for part in ("own", "S6"):
                g = diag[part]["groups"][f"band_expert/{dist}/{path}"]
                cells.append(f"{g['correct']}/{g['count']} ({rate(g['accuracy'])})")
            data.append([dist, path, *cells])
    lines += table(["Remaining walkable moves", "Expert path", "Training visits", "S6 diagnostic"], data)
    lines += [
        "",
        "## Native development",
        "",
        "The matched development panel had 12 layouts per engine and six closed gates. It preceded the final system lock. The carrier received no training on these layouts.",
        "",
    ]
    lines += table(
        ["Condition", "Gazebo", "Isaac Sim"],
        [
            [LABEL[c], *[format_result(panels["native_development"][n][c]) for n in ("ND-gazebo", "ND-isaac")]]
            for c in ("new-raw", "new-guard", "cf0-raw", "cf0-guard")
        ],
    )
    lines += [
        "",
        "## Replays and evidence",
        "",
        "The replay index identifies every native run by engine, roster, condition and layout. Gazebo replays include recorded LiDAR and object poses. Isaac replays include measured RGB, depth and point data. "
        "The failure sample takes the first navigation failures in roster order, alternating engines and giving priority to the primary condition. Each sample has an individual replay in the review bundle.",
        "",
    ]
    lines += table(
        ["Engine", "Condition", "Layout", "Outcome", "Replay file"],
        [
            [r["engine"], r["condition"], r["case_id"], r["failure_class"], r["file"]]
            for r in replays["failure_sample"]
        ],
    )
    lines += [
        "",
        f"The review bundle contains {len(replays['failure_sample'])} blind native navigation failures. The full native evidence manifest includes the underlying per-mission sensor captures, actions, radio messages, collisions and physical scoring receipts. "
        f"The study consumed **{result['h200_hours_including_pilot']:.3f} H200 worker-hours** including {result['excluded_pilot_h200_seconds'] / 3600:.3f} hours for the excluded pilot. Native scored panels took **{result['native_panel_hours']:.3f} summed wall-clock hours**. Worker timings use function entry through completion. Native panel timing includes acquisition and certification. Startup and unscored smoke timing are separate.",
        "",
        "[Machine-readable results](results.json) · [Carrier selection](carrier-pick.json) · [Final lock](final-unaided-lock.json) · [Checksummed evidence](evidence-index.json) · [Native smoke checks](smoke-parity.json)",
    ]
    Path(destination).write_bytes(("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory holding results.json and evidence-index.json")
    output = parser.parse_args().output
    write_report(
        output / "report.md",
        json.loads((output / "results.json").read_bytes()),
        json.loads((output / "evidence-index.json").read_bytes()),
    )
