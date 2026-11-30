"""Grading-sieve orders built from Original tray material islands.

Each bright island is treated as one whole sheet whose footprint is a union of
unit grid squares (cells).  The inspector marks which islands are acceptable
positive samples; every other detected island is a control that must be
rejected.  An order chooses a rectangular inner opening whose perimeter is a
fixed number of cell-edge lengths and whose sides are positive integers,
maximising the positives that pass while minimising the controls that slip
through.  Only Pareto-efficient dimensions are offered: a size is dropped when
another size improves one objective without worsening the other.

A later receipt can replace the ideal rectangle with the actual sheared
parallelogram measured from the supplier's four inner-corner marks; the same
cell-scale shapes are then re-tested against the real opening.
"""

from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .polyomino import (
    parallelogram_placement,
    rectangle_placement,
)
from .spatial import read_polygon
from .values import InputError, integer, rounded, sequence, value_range

PERIMETER_CELL_EDGES = 84
MAX_ISLANDS = 100
# Measured corner centres carry sub-pixel rounding; require a shared diagonal
# midpoint well inside one cell edge rather than demanding exact coincidence.
PARALLELOGRAM_TOLERANCE = 1e-4


def extract_islands(frame, params):
    """Return the detected bright islands as cell-index footprints."""
    _outline, scope = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    usable = scope & native
    floor = value_range(params.get("sample_light_limit", 0.45),
                        "Original light threshold for tray material", 0.005, 0.95)
    bright = usable & (light >= floor)
    minimum = integer(params.get("minimum_pixels", 5), "Minimum listed tray region", 1, 15000)
    groups, count = label(bright)
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    islands = []
    for patch in range(1, count + 1):
        if sizes[patch] < minimum:
            continue
        rows, cols = np.nonzero(groups == patch)
        cells = sorted((int(x), int(y)) for y, x in zip(rows, cols, strict=True))
        islands.append({
            "patch": int(patch),
            "cells": cells,
            "cell_count": len(cells),
            "bounds": [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
            "centre": [rounded(float(cols.mean()), 3), rounded(float(rows.mean()), 3)],
        })
    if not islands:
        raise InputError("No material islands meet the light and size thresholds.")
    if len(islands) > MAX_ISLANDS:
        raise InputError(f"The tray contains more than {MAX_ISLANDS} islands; narrow the polygon or raise the minimum size.")
    return islands


def _classify(islands, positive_patches):
    positives, controls = [], []
    valid = {island["patch"] for island in islands}
    unknown = sorted(set(positive_patches) - valid)
    if unknown:
        raise InputError(f"Positive sample patch {unknown[0]} is not among the detected islands.")
    for island in islands:
        target = positives if island["patch"] in positive_patches else controls
        target.append(island)
    return positives, controls


def evaluate_opening(islands, width, height):
    """Fit every island into an a x b opening, recording a real placement."""
    rows = []
    for island in islands:
        placement = rectangle_placement(island["cells"], width, height)
        rows.append({
            "patch": island["patch"],
            "cell_count": island["cell_count"],
            "passes": bool(placement.fits),
            "placement": placement.public(),
        })
    return rows


def candidate_dimensions(perimeter=PERIMETER_CELL_EDGES):
    """All positive-integer (width, height) pairs with the given perimeter."""
    half = perimeter // 2
    return [(a, half - a) for a in range(1, half)]


def _outcomes(islands, positives, width, height):
    results = evaluate_opening(islands, width, height)
    passed = {row["patch"] for row in results if row["passes"]}
    positive_set = {island["patch"] for island in positives}
    accepted_positives = len(passed & positive_set)
    leaked_controls = len(passed - positive_set)
    return accepted_positives, leaked_controls, results


def plan_order(frame, params):
    """Choose the Pareto-efficient perimeter-bound opening and placements."""
    islands = extract_islands(frame, params)
    positive_patches = [int(value) for value in sequence(
        params.get("positive_patches", []), "Positive sample islands", 1, MAX_ISLANDS)]
    positives, controls = _classify(islands, set(positive_patches))
    if not positives:
        raise InputError("Mark at least one positive sample island to release.")

    options = []
    for width, height in candidate_dimensions():
        accepted, leaked, results = _outcomes(islands, positives, width, height)
        options.append({
            "width": width, "height": height,
            "accepted_positives": accepted, "leaked_controls": leaked,
            "results": results,
        })

    # Pareto frontier: maximise accepted positives, minimise leaked controls.
    frontier = []
    for option in options:
        dominated = any(
            other is not option
            and other["accepted_positives"] >= option["accepted_positives"]
            and other["leaked_controls"] <= option["leaked_controls"]
            and (other["accepted_positives"] > option["accepted_positives"]
                 or other["leaked_controls"] < option["leaked_controls"])
            for other in options
        )
        if not dominated:
            frontier.append(option)

    def ranking(option):
        # Prefer releasing more positives, then fewer control leaks, then the
        # more square opening (closer side lengths are easier to fabricate).
        balance = abs(option["width"] - option["height"])
        return (-option["accepted_positives"], option["leaked_controls"], balance,
                option["width"])

    chosen = sorted(frontier, key=ranking)[0]
    chosen_results = {row["patch"]: row for row in chosen["results"]}
    placements = []
    for island in positives:
        row = chosen_results[island["patch"]]
        if row["passes"]:
            placements.append({
                "patch": island["patch"],
                "cell_count": island["cell_count"],
                "bounds": island["bounds"],
                "placement": row["placement"],
            })

    report = {
        "title": "Sieve grading order",
        "perimeter_cell_edges": PERIMETER_CELL_EDGES,
        "opening": {"width": chosen["width"], "height": chosen["height"]},
        "statistics": {
            "island_count": len(islands),
            "positive_count": len(positives),
            "control_count": len(controls),
            "candidate_sizes": len(options),
            "pareto_sizes": len(frontier),
            "accepted_positives": chosen["accepted_positives"],
            "rejected_positives": len(positives) - chosen["accepted_positives"],
            "leaked_controls": chosen["leaked_controls"],
            "blocked_controls": len(controls) - chosen["leaked_controls"],
        },
        "pareto_frontier": [
            {"width": item["width"], "height": item["height"],
             "accepted_positives": item["accepted_positives"],
             "leaked_controls": item["leaked_controls"]}
            for item in sorted(frontier, key=ranking)
        ],
        "accepted_positive_patches": sorted(
            row["patch"] for row in chosen["results"]
            if row["passes"] and row["patch"] in {p["patch"] for p in positives}),
        "blocked_control_patches": sorted(
            row["patch"] for row in chosen["results"]
            if not row["passes"] and row["patch"] not in {p["patch"] for p in positives}),
        "placements": placements,
        "legend": "Cells are unit grid squares. A sheet passes only if a rotation and translation place its whole footprint inside the inner opening; touching a wall is allowed.",
    }
    record = {
        "islands": [{"patch": i["patch"], "cells": i["cells"], "cell_count": i["cell_count"],
                     "bounds": i["bounds"], "centre": i["centre"]} for i in islands],
        "positive_patches": sorted(positive_patches),
        "opening": report["opening"],
        "frame_shape": list(frame.shape),
        "mm_per_pixel": frame.metadata.mm_per_pixel,
    }
    return report, record


@dataclass(frozen=True)
class ReceiptDecision:
    status: str
    detail: str
    breaches: list
    rechecked: list


def _corner_mark(value):
    coords = sequence(value, "Inner corner mark", 2, 2)
    return (value_range(coords[0], "Corner x", -100000, 100000),
            value_range(coords[1], "Corner y", -100000, 100000))


def parallelogram_from_corners(corners):
    """Order four measured corners and derive wall normals and inner widths.

    Returns (ordered_corners, normals, widths) or raises when the four points
    do not form a parallelogram within tolerance.
    """
    points = [np.asarray(corner, dtype=float) for corner in corners]
    # Order by angle around the centroid so opposite vertices are (0,2),(1,3).
    centroid = np.mean(points, axis=0)
    ordered = sorted(points, key=lambda p: float(np.arctan2(p[1] - centroid[1], p[0] - centroid[0])))
    diagonal_match = np.linalg.norm((ordered[0] + ordered[2]) - (ordered[1] + ordered[3]))
    if diagonal_match > PARALLELOGRAM_TOLERANCE:
        raise InputError("The four measured corners do not form a parallelogram: diagonals do not share a midpoint.")
    edge_a = ordered[1] - ordered[0]
    edge_b = ordered[3] - ordered[0]
    length_a, length_b = float(np.hypot(*edge_a)), float(np.hypot(*edge_b))
    if length_a < PARALLELOGRAM_TOLERANCE or length_b < PARALLELOGRAM_TOLERANCE:
        raise InputError("Two measured corners coincide, so the opening has no area.")

    def unit_normal(edge):
        nx, ny = -edge[1] / hypot(edge[0], edge[1]), edge[0] / hypot(edge[0], edge[1])
        return np.asarray((nx, ny), dtype=float)

    normal_a, normal_b = unit_normal(edge_a), unit_normal(edge_b)
    width_a = float(abs(np.dot(edge_b, normal_a)))
    width_b = float(abs(np.dot(edge_a, normal_b)))
    corners_out = [[rounded(float(p[0]), 5), rounded(float(p[1]), 5)] for p in ordered]
    return corners_out, [normal_a, normal_b], [width_a, width_b]


def verify_receipt(record, corner_marks, missing_corner=False, frame_missing=False):
    """Re-test the promised sheets against the actual parallelogram opening."""
    if frame_missing or missing_corner or corner_marks is None or len(corner_marks) != 4:
        return ReceiptDecision(
            "pending", "Waiting for the four inner-corner marks and a complete original frame; verification is suspended until the evidence is supplied.", [], [])
    corners = [_corner_mark(mark) for mark in corner_marks]
    try:
        ordered, normals, widths = parallelogram_from_corners(corners)
    except InputError as exc:
        return ReceiptDecision("rejected", str(exc), [], [])

    islands = {item["patch"]: item for item in record["islands"]}
    positive_set = set(record["positive_patches"])
    rechecked, breaches = [], []
    for patch in sorted(islands):
        island = islands[patch]
        placement = parallelogram_placement(island["cells"], normals, widths)
        kind = "positive" if patch in positive_set else "control"
        entry = {
            "patch": patch, "kind": kind, "passes": bool(placement.fits),
            "placement": placement.public(),
        }
        rechecked.append(entry)
        if kind == "positive" and not placement.fits:
            breaches.append({"patch": patch, "issue": "Promised positive sample no longer passes the actual opening."})
        if kind == "control" and placement.fits:
            breaches.append({"patch": patch, "issue": "Control promised for rejection slips through the actual opening."})

    detail = (
        "All promised positives pass and every control is blocked by the measured parallelogram opening."
        if not breaches else
        f"{len(breaches)} sheet(s) breach the original sieve order against the measured opening; reject the delivery."
    )
    status = "verified" if not breaches else "rejected"
    return ReceiptDecision(status, detail, breaches, rechecked)
