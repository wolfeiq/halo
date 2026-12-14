"""Role-visible radio transcription and deterministic instrument error."""

import random

COMPASS = ("NORTH", "EAST", "SOUTH", "WEST")


def noise(seed, sign):
    return random.Random("retake-v2/" + str(seed)).uniform(-10, 10) if sign is None else sign * 60


def radio_text(cfg, packets, rejected=None):
    labels = ("AHEAD", "RIGHT", "BEHIND", "LEFT")
    head = cfg["explorer_heading"]
    chart = "; ".join(labels[(COMPASS.index(d) - head) % 4] + "=" + b["bay"] for d, b in cfg["bays"].items())
    radio = " | ".join(f"acquired tick {t}, mast compass {v}" for t, v in packets)
    text = (
        f"Bridge received these scout reports: {radio}. The station beacon can move on pickup. "
        f"Use the newest acquisition tick. My chart at the same mast faces {COMPASS[head]}; its entries use my chart's forward/right/back/left frame: {chart}. "
        "Translate the active mast bearing to the receiving station and transmit its name."
    )
    if rejected:
        text += f" The carrier found no active marker at {rejected} and requested a recheck."
    return text
