"""Prepare unaided carrier turns from the visible native messages and observed move history."""

from .delivery_map import MOVES, adjacent_terrain, displayed_cells, resolve_move_menu

RADIO_MENUS = {"scout": ("NORTH", "EAST", "SOUTH", "WEST"), "explorer": ("AMBER", "COBALT", "JADE", "IVORY")}


def move_menu(mode, observation, visited):
    if mode not in {"raw", "mask", "guard"}:
        raise ValueError(f"Unknown unaided controller {mode}")
    actions, empty, revisit = resolve_move_menu(
        {**observation, "visited_cells": frozenset(visited)}, legal_mask=mode != "raw", revisit_guard=mode == "guard"
    )
    if empty:
        raise ValueError("No locally legal move in the observed map")
    return actions, revisit


def prepare_turn(role, messages, visited, refusals, *, mode):
    if role in RADIO_MENUS:
        return {"messages":messages, "allowed_actions":list(RADIO_MENUS[role]), "empty_fallback":False, "revisit_fallback":False}
    if role != "carrier" or len(messages) != 2:
        raise ValueError("Expected the two-message carrier observation")
    obs={"messages":messages}
    cell,_=displayed_cells(obs)
    visits=[tuple(v) for v in visited]
    if not visits or cell != visits[-1]:
        raise ValueError("Native pose and visit history disagree")
    text=messages[-1]["content"]
    if "\nMoves already refused from your current cell:" in text:
        raise ValueError("Expected the native observation before adding v3 history")
    def directions(values):
        return ", ".join(move for move in MOVES if move in values)
    here=directions(refusals.get(cell,()))
    history="; ".join(f"{key}: {directions(values)}" for key,values in sorted(refusals.items()) if values)
    text+=f"\nMoves already refused from your current cell: {here or 'none'}. Prior refusals by departure cell: {history or 'none'}."
    text+="\nAdjacent: "+", ".join(f"{k}: {v}" for k,v in adjacent_terrain(obs).items())
    text+="\nVisited this mission: "+", ".join(map(str,visits[-20:]))
    actions,revisit=move_menu(mode,obs,visits)
    return {"messages":[messages[0],{**messages[1],"content":text}],"allowed_actions":list(actions),"empty_fallback":False,"revisit_fallback":revisit}
