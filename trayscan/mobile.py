"""Balance-mobile assembly ledger, repeat acceptance and retained tray tone readings.

A work card describes every stone sample (actual weighed mass, hang-tag code and
original cell position) and every rod (own mass, the fixed suspension eye in its
original position, and the clasp holes visible on the original photograph with
the measured eye-to-hole arm length for each side). Rods are already level at
their own eye when empty, so rod mass only adds hanging load and never applies
torque around the eye.

The ledger searches every mobile that uses each stone and each rod exactly once
and leaves a single top rod, choosing only clasp holes that genuinely exist on
the card. The repeat reopens a saved ledger and independently checks a receiving
photograph observation of each rod against the delivered assembly.
"""
from functools import lru_cache

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .values import InputError, rounded, text_value, value_range

BALANCE_TOOL = "mobile-ledger"
REPEAT_TOOL = "mobile-repeat"

MAX_PIECES = 20
KEEP_PER_SUBSET = 14
ENUMERATION_CALL_LIMIT = 250_000
MAX_HOLES_PER_SIDE = 24
MAX_ID_LENGTH = 40
MAX_CODE_LENGTH = 48

MASS_UNITS = {"g": 1.0, "kg": 1000.0, "mg": 0.001, "lb": 453.59237, "oz": 28.349523125}
CHECK_STATES = ("ok", "wrong_clasp", "wrong_hang", "illegible_position")


def _identity(value, label, known):
    key = text_value(value, label, MAX_ID_LENGTH)
    if key in known:
        raise InputError(f"{label} {key} is used more than once on the work card.")
    known.add(key)
    return key


def _mass(value, label):
    if isinstance(value, dict):
        amount = value.get("value", value.get("mass"))
        unit = str(value.get("unit", "g")).strip()
    else:
        amount, unit = value, "g"
    if unit not in MASS_UNITS:
        raise InputError(f"{label} uses an unsupported mass unit {unit!r}.")
    grams = value_range(amount, label + " mass", 1e-9, 1e9) * MASS_UNITS[unit]
    return rounded(grams, 6)


def _code(value, label):
    if value is None:
        return None
    return text_value(value, label, MAX_CODE_LENGTH, required=False) or None


def _parse_stones(card):
    raw = card.get("stones")
    if not isinstance(raw, list) or not raw:
        raise InputError("The work card must list at least one stone sample.")
    stones = []
    known = set()
    for row in raw:
        if not isinstance(row, dict):
            raise InputError("Each stone sample entry must be an object.")
        stone_id = _identity(row.get("id") or row.get("code"), "Stone sample", known)
        stones.append({
            "id": stone_id,
            "mass_g": _mass(row.get("weight_g", row.get("weight", row.get("mass"))), f"Stone {stone_id}"),
            "tag_code": _code(row.get("tag_code") or row.get("code"), f"Stone {stone_id} hang-tag code"),
            "cell_position": _code(row.get("cell_position") or row.get("origin_cell"), f"Stone {stone_id} cell position"),
        })
    return stones


def _parse_holes(side, rod_id):
    entries = side if isinstance(side, list) else []
    if not entries:
        raise InputError(f"Rod {rod_id} must carry at least one clasp hole per side.")
    if len(entries) > MAX_HOLES_PER_SIDE:
        raise InputError(f"Rod {rod_id} lists more than {MAX_HOLES_PER_SIDE} holes on one side.")
    holes = []
    seen = set()
    for entry in entries:
        if isinstance(entry, dict):
            position = entry.get("distance_mm", entry.get("arm_mm", entry.get("position_mm")))
            colour = _code(entry.get("clasp_ring") or entry.get("ring_colour"), f"Rod {rod_id} clasp ring colour")
            code = _code(entry.get("hole_code") or entry.get("code"), f"Rod {rod_id} clasp hole code")
        else:
            position, colour, code = entry, None, None
        distance = value_range(position, f"Rod {rod_id} eye-to-hole distance", 1e-6, 100_000)
        if distance in seen:
            raise InputError(f"Rod {rod_id} repeats the arm length {distance:g} mm.")
        seen.add(distance)
        holes.append({"distance_mm": rounded(distance, 6), "clasp_ring": colour, "hole_code": code})
    holes.sort(key=lambda item: item["distance_mm"])
    return holes


def _parse_rods(card):
    raw = card.get("rods")
    if not isinstance(raw, list) or not raw:
        raise InputError("The work card must list at least one suspension rod.")
    rods = []
    known = set()
    for row in raw:
        if not isinstance(row, dict):
            raise InputError("Each rod entry must be an object.")
        rod_id = _identity(row.get("id"), "Rod", known)
        orientation = text_value(row.get("orientation", "upright"), f"Rod {rod_id} recorded orientation", 30,
                                 required=False) or "upright"
        rods.append({
            "id": rod_id,
            "mass_g": _mass(row.get("weight_g", row.get("weight", row.get("mass"))), f"Rod {rod_id}"),
            "eye_position": _code(row.get("eye_position") or row.get("eye"), f"Rod {rod_id} eye position"),
            "orientation": orientation,
            "left_holes": _parse_holes(row.get("left_holes") or row.get("left"), rod_id),
            "right_holes": _parse_holes(row.get("right_holes") or row.get("right"), rod_id),
        })
    return rods


def _parse_labels(card, stone_ids):
    raw = card.get("labels") or []
    if not isinstance(raw, list):
        raise InputError("The old exhibition labels must be supplied as a list.")
    labels = []
    paired = set()
    for row in raw:
        if not isinstance(row, dict):
            raise InputError("Each exhibition label entry must be an object.")
        label_id = text_value(row.get("id") or row.get("label") or f"label-{len(labels)+1}", "Exhibition label", 40)
        pair = row.get("stones") or row.get("pair")
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(item, str) for item in pair):
            raise InputError(f"Label {label_id} must name exactly two stone samples.")
        a, b = pair
        if a not in stone_ids or b not in stone_ids or a == b:
            raise InputError(f"Label {label_id} names stones that are not both on the work card.")
        if a in paired or b in paired:
            raise InputError(f"Stone {a if a in paired else b} appears on more than one old label.")
        paired.update((a, b))
        labels.append({"id": label_id, "stones": [a, b]})
    return labels


def parse_card(card):
    if not isinstance(card, dict):
        raise InputError("The assembly work card must be a JSON object.")
    stones = _parse_stones(card)
    rods = _parse_rods(card)
    stone_ids = [item["id"] for item in stones]
    rod_ids = [item["id"] for item in rods]
    if set(stone_ids) & set(rod_ids):
        raise InputError("Stone samples and rods must have distinct identifiers.")
    labels = _parse_labels(card, stone_ids)
    if len(stones) + len(rods) > MAX_PIECES:
        raise InputError(f"The work card can contain at most {MAX_PIECES} stones and rods together.")
    if len(stones) != len(rods) + 1:
        raise InputError(
            "A single-top mobile needs exactly one more stone sample than rods: "
            f"{len(stones)} stones and {len(rods)} rods cannot form one."
        )
    return {"stones": stones, "rods": rods, "labels": labels,
            "stone_ids": stone_ids, "rod_ids": rod_ids}


def _balance_tolerance(params):
    return value_range(params.get("balance_tolerance", 0.005), "Allowed relative torque mismatch", 0.0, 0.25)


def _arms_balance(left_load, right_load, left_arm, right_arm, tolerance):
    if left_load <= 0 or right_load <= 0:
        return False
    torque_left = left_load * left_arm
    torque_right = right_load * right_arm
    relative = abs(torque_left - torque_right) / max(torque_left, torque_right)
    return relative <= tolerance


def _retained_labels(node, labels):
    return sum(1 for label in labels if _share_a_rod(node, frozenset(label["stones"])))


def _canonical_tree(node):
    if node["kind"] == "stone":
        return ("stone", node["id"])
    return ("rod", node["rod"],
            tuple(sorted((_canonical_tree(node["left"]), _canonical_tree(node["right"])), key=str)))


def _enumerate_assemblies(parsed, tolerance):
    stones = parsed["stones"]
    rods = parsed["rods"]
    pieces = [("stone", item) for item in stones] + [("rod", item) for item in rods]
    index_of = {piece[1]["id"]: i for i, piece in enumerate(pieces)}
    stone_count = len(stones)
    calls = 0
    truncated = False

    def build_key(build):
        return (rounded(build["residual"], 9), -build["labels_kept"], str(build["tree"]), build["total_mass_g"])

    @lru_cache(maxsize=None)
    def solve(mask):
        nonlocal calls, truncated
        calls += 1
        if calls > ENUMERATION_CALL_LIMIT:
            raise InputError("The work card has too many arm combinations to exhaust in one ledger; narrow the card.")
        members = [pieces[bit] for bit in range(len(pieces)) if mask & (1 << bit)]
        stone_members = [item for kind, item in members if kind == "stone"]
        rod_members = [item for kind, item in members if kind == "rod"]
        # A hanging piece is either a lone stone or one rod carrying all the rest.
        if not rod_members:
            if len(members) != 1:
                return ()
            stone = stone_members[0]
            return ({"kind": "stone", "id": stone["id"], "mask": mask, "total_mass_g": stone["mass_g"],
                     "stones": (stone["id"],), "labels_kept": 0, "residual": 0.0,
                     "tree": ("stone", stone["id"])},)
        if len(stone_members) != len(rod_members) + 1:
            return ()
        candidates = []
        seen_trees = set()
        for root in rod_members:
            remaining = mask ^ (1 << index_of[root["id"]])
            sub = remaining
            while True:
                left_mask = sub
                right_mask = remaining ^ sub
                if left_mask and right_mask:
                    # Both orientations are tried: left/right clasp-hole rows differ
                    # and a rod must never be turned end-for-end to make the balance.
                    left_builds = solve(left_mask)
                    right_builds = solve(right_mask)
                    if left_builds and right_builds:
                        for left in left_builds:
                            for right in right_builds:
                                for left_hole in root["left_holes"]:
                                    for right_hole in root["right_holes"]:
                                        if not _arms_balance(left["total_mass_g"], right["total_mass_g"],
                                                             left_hole["distance_mm"], right_hole["distance_mm"],
                                                             tolerance):
                                            continue
                                        torque = left["total_mass_g"] * left_hole["distance_mm"]
                                        counter = right["total_mass_g"] * right_hole["distance_mm"]
                                        node = {
                                            "kind": "rod", "rod": root["id"], "mask": mask,
                                            "left": left, "right": right,
                                            "left_hole": left_hole, "right_hole": right_hole,
                                        }
                                        tree = _canonical_tree(node)
                                        if tree in seen_trees:
                                            continue
                                        seen_trees.add(tree)
                                        labels_kept = _retained_labels(node, parsed["labels"])
                                        candidates.append({
                                            "kind": "rod", "rod": root["id"], "mask": mask,
                                            "left": left, "right": right,
                                            "left_hole": left_hole, "right_hole": right_hole,
                                            "total_mass_g": rounded(root["mass_g"] + left["total_mass_g"]
                                                                    + right["total_mass_g"], 6),
                                            "stones": tuple(sorted(set(left["stones"]) | set(right["stones"]))),
                                            "labels_kept": labels_kept,
                                            "residual": rounded(abs(torque - counter) / max(torque, counter), 9),
                                            "tree": tree,
                                        })
                if sub == 0:
                    break
                sub = (sub - 1) & remaining
        candidates.sort(key=build_key)
        if len(candidates) > KEEP_PER_SUBSET:
            truncated = True
        return tuple(candidates[:KEEP_PER_SUBSET])

    full_mask = (1 << len(pieces)) - 1
    builds = tuple(sorted(solve(full_mask), key=build_key))
    return builds, truncated


def _direct_leaf_id(node):
    return node["id"] if node["kind"] == "stone" else None


def _share_a_rod(node, pair):
    """True when both labelled stones are the two direct side leaves of one rod."""
    if node["kind"] == "stone":
        return False
    direct = {_direct_leaf_id(node["left"]), _direct_leaf_id(node["right"])}
    direct.discard(None)
    if pair <= direct:
        return True
    return _share_a_rod(node["left"], pair) or _share_a_rod(node["right"], pair)


def _cohung(node, pair):
    if node["kind"] == "stone":
        return False
    left_stones = set(node["left"]["stones"])
    right_stones = set(node["right"]["stones"])
    if pair <= left_stones | right_stones and pair & left_stones and pair & right_stones:
        return True
    return _cohung(node["left"], pair) or _cohung(node["right"], pair)

def _walk(node, depth, order):
    if node["kind"] == "stone":
        return
    order.append((depth, node))
    _walk(node["left"], depth + 1, order)
    _walk(node["right"], depth + 1, order)


def _hanger_summary(node):
    if node["kind"] == "stone":
        return {"kind": "stone", "id": node["id"], "total_mass_g": node["total_mass_g"]}
    return {"kind": "rod", "id": node["rod"], "total_mass_g": node["total_mass_g"]}


def _step_rows(root, parsed):
    rod_lookup = {item["id"]: item for item in parsed["rods"]}
    order = []
    _walk(root, 0, order)
    rows = []
    for depth, node in order:
        rod = rod_lookup[node["rod"]]
        left_torque = node["left"]["total_mass_g"] * node["left_hole"]["distance_mm"]
        right_torque = node["right"]["total_mass_g"] * node["right_hole"]["distance_mm"]
        rows.append({
            "rod": rod["id"], "depth": depth, "top_rod": depth == 0,
            "rod_mass_g": rod["mass_g"], "eye_position": rod["eye_position"],
            "orientation": rod["orientation"],
            "left_hole_code": node["left_hole"]["hole_code"],
            "left_clasp_ring": node["left_hole"]["clasp_ring"],
            "left_arm_mm": node["left_hole"]["distance_mm"],
            "left_hangs": _hanger_summary(node["left"]),
            "left_load_g": node["left"]["total_mass_g"],
            "right_hole_code": node["right_hole"]["hole_code"],
            "right_clasp_ring": node["right_hole"]["clasp_ring"],
            "right_arm_mm": node["right_hole"]["distance_mm"],
            "right_hangs": _hanger_summary(node["right"]),
            "right_load_g": node["right"]["total_mass_g"],
            "left_torque_g_mm": rounded(left_torque, 6),
            "right_torque_g_mm": rounded(right_torque, 6),
            "relative_mismatch": rounded(abs(left_torque - right_torque) / max(left_torque, right_torque), 9),
            "subassembly_mass_g": node["total_mass_g"],
            "cord_length_mm": rounded(95 + 35 * depth + (12 if depth % 2 else 0), 3),
        })
    rows.sort(key=lambda item: (item["depth"], item["rod"]))
    return rows


def _tree_payload(node):
    if node["kind"] == "stone":
        return {"kind": "stone", "id": node["id"], "total_mass_g": node["total_mass_g"]}
    return {
        "kind": "rod", "id": node["rod"], "total_mass_g": node["total_mass_g"],
        "left": {"hole": node["left_hole"], "piece": _tree_payload(node["left"])},
        "right": {"hole": node["right_hole"], "piece": _tree_payload(node["right"])},
    }


def _option_rows(builds, parsed, selected_id):
    rows = []
    for ordinal, build in enumerate(builds):
        option_id = f"plan-{ordinal+1:02d}"
        retained, cohung = [], []
        for label in parsed["labels"]:
            pair = frozenset(label["stones"])
            if _share_a_rod(build, pair):
                retained.append(label["id"])
            elif _cohung(build, pair):
                cohung.append(label["id"])
        rows.append({
            "plan_id": option_id,
            "top_rod": build["rod"],
            "labels_retained": retained,
            "labels_retained_count": len(retained),
            "other_label_pair_cohung": cohung,
            "worst_relative_mismatch": build["residual"],
            "total_mobile_mass_g": build["total_mass_g"],
            "tree": _tree_payload(build),
            "selected": option_id == selected_id,
        })
    return rows


def _tone_planes(frame):
    light, native = luminance_from_frame(frame)
    return light, native, {
        "native_measured_pixels": int(native.sum()),
        "median_native_light": rounded(float(np.median(light[native])), 6) if native.any() else None,
        "native_coverage": share(int(native.sum()), native.size),
    }


def _infeasibility_reason(parsed, truncated):
    counts = (f"The card holds {len(parsed['stones'])} stone samples and {len(parsed['rods'])} rods; "
              "a single-top mobile needs one more stone than rods.")
    if truncated:
        return counts + " The number of arm combinations exceeded the ledger's retained-plan limit before a " \
            "balanced whole was reached; add more balancing holes or narrow the card."
    return counts + " No combination of the clasp holes recorded on the card balances every rod at its own eye " \
        "while using every stone and rod exactly once."


def mobile_ledger(frame, params):
    parsed = parse_card(params.get("card"))
    tolerance = _balance_tolerance(params)
    builds, truncated = _enumerate_assemblies(parsed, tolerance)
    light, native, tone = _tone_planes(frame)
    if not builds:
        reason = _infeasibility_reason(parsed, truncated)
        report = {
            "title": "Balance mobile assembly ledger",
            "statistics": {"feasible": False, "stone_count": len(parsed["stones"]), "rod_count": len(parsed["rods"]),
                           "label_count": len(parsed["labels"]), "assemblies_found": 0,
                           "options_truncated": truncated, **tone},
            "options": [], "rod_steps": [], "assembly_parts": [],
            "decision": {"usable": False, "reason": reason},
            "legend": "No balance mobile can be hung from this work card; the original tray tone readings remain recorded.",
        }
        report["guidance"] = {"card": params.get("card"), "balance_tolerance": tolerance,
                              "grid": list(frame.shape), "orientation": frame.metadata.orientation,
                              "scale_mm": frame.metadata.mm_per_pixel, "selected_plan": None}
        return report, {"main": np.where(native, light, np.nan), "support": native,
                        "selection": np.zeros(frame.shape, dtype=bool), "uncertain": ~native}

    requested = text_value(params.get("selected_plan", ""), "Selected assembly plan", 24, required=False) or None
    option_rows = _option_rows(builds, parsed, requested)
    if requested and any(row["plan_id"] == requested for row in option_rows):
        selected_id = requested
        option_rows.sort(key=lambda row: (not row["selected"], row["plan_id"]))
    else:
        selected_id = option_rows[0]["plan_id"]
        option_rows[0]["selected"] = True
    selected_index = next(i for i, row in enumerate(option_rows) if row["plan_id"] == selected_id)
    # Plan IDs are assigned in build order; resolve the matching build by the option's own id index.
    selected_build = builds[int(selected_id.split("-")[1]) - 1]
    steps = _step_rows(selected_build, parsed)
    parts = _part_rows(parsed, selected_build)
    top_rod = selected_build["rod"]
    retained = option_rows[selected_index]["labels_retained"]
    report = {
        "title": "Balance mobile assembly ledger",
        "statistics": {
            "feasible": True, "stone_count": len(parsed["stones"]), "rod_count": len(parsed["rods"]),
            "label_count": len(parsed["labels"]), "assemblies_found": len(option_rows),
            "options_truncated": truncated,
            "labels_retained": len(retained), "top_rod": top_rod,
            "total_mobile_mass_g": selected_build["total_mass_g"],
            "worst_relative_mismatch": selected_build["residual"],
            "balance_tolerance": tolerance, **tone,
        },
        "options": option_rows,
        "rod_steps": steps,
        "assembly_parts": parts,
        "legend": "Each rod balances at its own fixed eye using only clasp holes present on the work card; "
                  "masses include every rod and stone hanging below each rope. Original tray tone readings are retained.",
    }
    report["guidance"] = {"card": params.get("card"), "balance_tolerance": tolerance,
                          "selected_plan": selected_id, "grid": list(frame.shape),
                          "orientation": frame.metadata.orientation, "scale_mm": frame.metadata.mm_per_pixel}
    selection = np.zeros(frame.shape, dtype=bool)
    return report, {"main": np.where(native, light, np.nan), "support": native,
                    "selection": selection, "uncertain": ~native}


def _part_rows(parsed, root):
    used_stones = set()
    used_rods = set()

    def collect(node):
        if node["kind"] == "stone":
            used_stones.add(node["id"])
            return
        used_rods.add(node["rod"])
        collect(node["left"])
        collect(node["right"])

    collect(root)
    rows = []
    for stone in parsed["stones"]:
        rows.append({"kind": "stone", "id": stone["id"], "mass_g": stone["mass_g"],
                     "tag_code": stone["tag_code"], "cell_position": stone["cell_position"],
                     "used_once": stone["id"] in used_stones})
    for rod in parsed["rods"]:
        rows.append({"kind": "rod", "id": rod["id"], "mass_g": rod["mass_g"],
                     "eye_position": rod["eye_position"], "orientation": rod["orientation"],
                     "used_once": rod["id"] in used_rods, "top_rod": rod["id"] == root["rod"]})
    return rows


def _observation_rows(observations):
    if not isinstance(observations, list):
        raise InputError("Receiving observations must be a list with one entry per rod.")
    rows = []
    seen = set()
    for entry in observations:
        if not isinstance(entry, dict):
            raise InputError("Each receiving observation must be an object.")
        rod_id = text_value(entry.get("rod") or entry.get("rod_id"), "Observed rod", MAX_ID_LENGTH)
        if rod_id in seen:
            raise InputError(f"Rod {rod_id} has more than one receiving observation.")
        seen.add(rod_id)
        rows.append(entry)
    return rows


def _observed_hole(entry, side):
    block = entry.get(side) if isinstance(entry.get(side), dict) else {}
    illegible = bool(block.get("position_illegible") or entry.get(f"{side}_position_illegible"))
    hole_code = block.get("hole_code")
    distance = block.get("distance_mm", block.get("arm_mm"))
    return illegible, hole_code, distance


def mobile_repeat(frame, params):
    saved = params.get("assembly_finding")
    if not isinstance(saved, dict) or "card" not in saved:
        raise InputError("Choose the saved balance mobile ledger to repeat.")
    if saved.get("grid") != list(frame.shape) or saved.get("orientation") != frame.metadata.orientation:
        raise InputError("Choose a repeat on the same detector grid and orientation as the saved ledger.")
    parsed = parse_card(saved["card"])
    tolerance = value_range(saved.get("balance_tolerance", 0.005), "Saved balance tolerance", 0.0, 0.25)
    builds, _truncated = _enumerate_assemblies(parsed, tolerance)
    selected_id = saved.get("selected_plan")
    option_rows = _option_rows(builds, parsed, selected_id)
    if not any(row["plan_id"] == selected_id for row in option_rows):
        if not builds:
            raise InputError("The saved work card no longer yields any balanced assembly.")
        selected_id = option_rows[0]["plan_id"]
    selected_build = builds[int(selected_id.split("-")[1]) - 1]
    steps = _step_rows(selected_build, parsed)
    observations = _observation_rows(params.get("observations", []))
    # Every delivered rod is represented; a missing receiving photo is an illegible-position failure.
    observed_rods = {text_value(entry.get("rod") or entry.get("rod_id"), "Observed rod", MAX_ID_LENGTH)
                     for entry in observations}
    extra_rods = sorted(observed_rods - set(parsed["rod_ids"]))
    if extra_rods:
        raise InputError("Receiving observations name rods that are not on the work card: " + ", ".join(extra_rods))
    checks = []
    for step in steps:
        rod_id = step["rod"]
        entry = next((item for item in observations
                      if text_value(item.get("rod") or item.get("rod_id"), "Observed rod", MAX_ID_LENGTH) == rod_id), None)
        if entry is None:
            checks.append({"rod": rod_id, "status": "illegible_position",
                           "detail": "No receiving observation was supplied for this rod; its original positions cannot be checked."})
            continue
        problems = []
        orientation = text_value(entry.get("orientation", step["orientation"]), f"Rod {rod_id} orientation", 30,
                                 required=False) or step["orientation"]
        if orientation != step["orientation"]:
            problems.append(("wrong_clasp", "the rod is reversed end-for-end against the card orientation"))
        for side, expected_code, expected_arm in (
            ("left", step["left_hole_code"], step["left_arm_mm"]),
            ("right", step["right_hole_code"], step["right_arm_mm"]),
        ):
            illegible, hole_code, distance = _observed_hole(entry, side)
            if illegible:
                problems.append(("illegible_position", f"the {side} clasp original position is not legible"))
                continue
            if hole_code is not None and expected_code is not None and str(hole_code) != str(expected_code):
                problems.append(("wrong_clasp", f"the {side} rope is clipped into {hole_code!r}, not original hole {expected_code!r}"))
            elif distance is not None:
                try:
                    observed_arm = value_range(distance, f"Rod {rod_id} {side} arm", 1e-6, 100_000)
                except InputError:
                    problems.append(("illegible_position", f"the {side} arm length cannot be read"))
                    continue
                if abs(observed_arm - expected_arm) / expected_arm > tolerance:
                    problems.append(("wrong_clasp",
                                     f"the {side} arm measures {observed_arm:g} mm but the delivered hole is {expected_arm:g} mm"))
        for side, expected in (("left", step["left_hangs"]), ("right", step["right_hangs"])):
            block = entry.get(side) if isinstance(entry.get(side), dict) else {}
            hung = block.get("hangs_id", entry.get(f"{side}_hangs_id"))
            if hung is not None and str(hung) != str(expected["id"]):
                problems.append(("wrong_hang",
                                 f"the {side} rope carries {hung!r} but the ledger delivers {expected['kind']} {expected['id']!r}"))
        if problems:
            priority = {state: i for i, state in enumerate(CHECK_STATES)}
            status = min((item[0] for item in problems), key=lambda state: priority[state])
            detail = "; ".join(text for _, text in problems)
        else:
            status, detail = "ok", "Original hole, hanging piece and orientation all match the delivered ledger."
        checks.append({"rod": rod_id, "status": status, "detail": detail,
                       "expected_left_hole": step["left_hole_code"] or step["left_arm_mm"],
                       "expected_right_hole": step["right_hole_code"] or step["right_arm_mm"],
                       "expected_left_hangs": step["left_hangs"]["id"],
                       "expected_right_hangs": step["right_hangs"]["id"]})
    counts = {state: sum(1 for row in checks if row["status"] == state) for state in CHECK_STATES}
    light, native, tone = _tone_planes(frame)
    failures = [row for row in checks if row["status"] != "ok"]
    usable = not failures and len(checks) == len(parsed["rods"])
    reason = ("Every rod clips into the delivered original hole and carries the recorded hanging piece; "
              "all original positions are legible.") if usable else \
             "Receiving acceptance is incomplete: " + "; ".join(f"{row['rod']} {row['status']} ({row['detail']})" for row in failures)
    report = {
        "title": "Balance mobile assembly repeat",
        "statistics": {"feasible": True, "stone_count": len(parsed["stones"]), "rod_count": len(parsed["rods"]),
                       "selected_plan": selected_id, "top_rod": selected_build["rod"],
                       "checks_passed": counts["ok"], "wrong_clasp": counts["wrong_clasp"],
                       "wrong_hang": counts["wrong_hang"], "illegible_positions": counts["illegible_position"],
                       "all_evidence_confirmed": usable, **tone},
        "options": option_rows,
        "rod_steps": steps,
        "assembly_parts": _part_rows(parsed, selected_build),
        "receiving_checks": checks,
        "decision": {"usable": usable, "reason": reason},
        "legend": "Repeats the saved balance ledger from the work card and checks each receiving photograph against it. "
                  "Wrong clasp, wrong hanging piece and illegible original positions are reported separately.",
    }
    report["guidance"] = dict(saved)
    selection = np.zeros(frame.shape, dtype=bool)
    return report, {"main": np.where(native, light, np.nan), "support": native,
                    "selection": selection, "uncertain": ~native}
