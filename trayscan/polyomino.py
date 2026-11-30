"""Exact fit geometry for cell-square polyominoes into rectangular and parallelogram openings.

A material island is a union of unit grid squares ("cells"). A sheet may be
translated and rotated freely in the plane but never folded or lifted, so a
shape fits an opening exactly when there is a rigid motion (rotation +
translation) that places the whole shape inside the opening; touching the inner
wall is allowed.

The width of a convex body in a direction is unchanged by taking its convex
hull, and an opening defined by parallel wall pairs only constrains widths in
the two wall-normal directions.  For a rectangle both normals stay orthogonal
as the shape rotates, so the feasible rotation angles are found exactly by
intersecting sinusoidal half-plane constraints.  Between two consecutive
hull-edge normal angles the extremal hull vertices are fixed, so each width is
an exact sinusoid ``C cos(theta) + D sin(theta)`` with constant coefficients.
"""

from dataclasses import dataclass
from math import atan2, cos, pi, sin

import numpy as np

from .values import InputError, rounded

FIT_EPS = 1e-7
ANGLE_EPS = 1e-10
TWO_PI = 2 * pi


def convex_hull(points):
    """Return the counter-clockwise convex hull of an array of (x, y) points."""
    vertices = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(vertices) <= 2:
        return vertices
    order = np.lexsort((vertices[:, 1], vertices[:, 0]))
    points = vertices[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    upper = []
    for point in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def cell_corners(cells):
    """Expand a list of unit cell indices into their four square corners."""
    corners = []
    for x, y in cells:
        corners.extend(((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)))
    return np.asarray(corners, dtype=float)


def normalized_cells(cells):
    """Translate cell indices so the minimum row and column are both zero."""
    array = np.asarray(sorted((int(x), int(y)) for x, y in cells), dtype=int)
    if array.size == 0:
        raise InputError("An island must contain at least one cell.")
    array -= array.min(axis=0)
    return array


def shape_hull(cells):
    return convex_hull(cell_corners(normalized_cells(cells)))


def edge_normals(hull):
    """Edge unit-normal angles in [0, pi); width extrema occur at these."""
    angles = []
    count = len(hull)
    for i in range(count):
        a, b = hull[i], hull[(i + 1) % count]
        dx, dy = b - a
        length = float(np.hypot(dx, dy))
        if length < 1e-12:
            continue
        angle = atan2(dx, -dy) % pi  # normal to the edge (dx, dy)
        if any(abs(_wrap_pi(angle - other)) < ANGLE_EPS for other in angles):
            continue
        angles.append(angle)
    return sorted(angles)


def _wrap_pi(angle):
    return (angle + pi) % TWO_PI - pi


def directional_width(hull, nx, ny):
    """Width of the hull measured along the given unit direction vector."""
    projections = hull[:, 0] * nx + hull[:, 1] * ny
    return float(projections.max() - projections.min())


def width_coefficients(hull, nx, ny, theta):
    """Exact (C, D) for width(t) = C cos t + D sin t at a sample inside a cell."""
    ct, st = cos(theta), sin(theta)
    rnx, rny = ct * nx - st * ny, st * nx + ct * ny
    projections = hull[:, 0] * rnx + hull[:, 1] * rny
    pmin = hull[int(np.argmin(projections))]
    pmax = hull[int(np.argmax(projections))]
    dx, dy = pmax - pmin
    # Rotated projection: p . R(t) n = (x nx + y ny) cos t + (y nx - x ny) sin t.
    c_coeff = dx * nx + dy * ny
    d_coeff = dy * nx - dx * ny
    return float(c_coeff), float(d_coeff)


def _arc_pieces(start, length):
    """Split a circular arc starting at ``start`` (in [0, 2pi)) into pieces."""
    if length >= TWO_PI - ANGLE_EPS:
        return [(0.0, TWO_PI)]
    end = start + length
    if end <= TWO_PI + ANGLE_EPS:
        return [(start, min(end, TWO_PI))]
    return [(start, TWO_PI), (0.0, end - TWO_PI)]


def _cell_feasible_arcs(low, high, c_coeff, d_coeff, limit):
    """Intersect one breakpoint cell with C cos t + D sin t <= limit.

    Coefficients are constant across the cell.  Returns the feasible
    sub-interval(s) clipped to the cell, including wall-contact endpoints.
    """
    radius = float(np.hypot(c_coeff, d_coeff))
    if radius <= 1e-12:
        return [(low, high)] if limit >= 0.0 else []
    if limit >= radius:
        return [(low, high)]
    if limit <= -radius:
        return []
    phase = atan2(d_coeff, c_coeff)
    delta = float(np.arccos(np.clip(limit / radius, -1.0, 1.0)))
    start = (phase + delta) % TWO_PI
    length = TWO_PI - 2.0 * delta
    allowed = _arc_pieces(start, length)
    pieces = []
    for arc_lo, arc_hi in allowed:
        # The cell lies in [0, pi); bring 2pi-periodic arc copies next to it.
        for shift in (-TWO_PI, 0.0, TWO_PI):
            seg_lo = max(low, arc_lo + shift)
            seg_hi = min(high, arc_hi + shift)
            if seg_hi - seg_lo > ANGLE_EPS:
                pieces.append((seg_lo, seg_hi))
    return pieces


def feasible_rotations(hull, constraints):
    """Rotation angles in [0, pi) satisfying every directional width limit.

    Cells are split only at hull-edge normal angles, where the extremal
    support vertices change.  Inside a cell each constrained width is an exact
    sinusoid ``C cos t + D sin t`` with fixed coefficients, so the feasible
    sub-arcs are solved per cell, including wall-contact boundary angles.
    """
    normal_angles = edge_normals(hull)
    breakpoints = {0.0, pi}
    for nx, ny, _limit in constraints:
        base = atan2(ny, nx) % pi
        for normal in normal_angles:
            breakpoints.add((normal - base) % pi)
    grid = sorted(breakpoints)
    answers = []
    boundary_points = []
    for low, high in zip(grid, grid[1:]):
        if high - low <= ANGLE_EPS:
            continue
        theta = (low + high) / 2.0
        cell_arcs = [(low, high)]
        for nx, ny, lim in constraints:
            c_coeff, d_coeff = width_coefficients(hull, nx, ny, theta)
            next_arcs = []
            for arc_lo, arc_hi in cell_arcs:
                next_arcs.extend(_cell_feasible_arcs(arc_lo, arc_hi, c_coeff, d_coeff, lim))
            cell_arcs = next_arcs
            if not cell_arcs:
                break
        for arc_lo, arc_hi in cell_arcs:
            if arc_hi - arc_lo <= ANGLE_EPS:
                boundary_points.append((arc_lo, arc_lo))
            else:
                answers.append((arc_lo, arc_hi))
        # Wall contact may make a cell endpoint alone feasible (theta = pi == 0).
        for edge in (low, high):
            probe = edge % pi
            if all(
                directional_width(hull, cos(probe) * nx - sin(probe) * ny,
                                  sin(probe) * nx + cos(probe) * ny) <= lim + FIT_EPS
                for nx, ny, lim in constraints
            ):
                boundary_points.append((probe, probe))
    return _normalize_intervals(answers + boundary_points)


def _normalize_intervals(intervals):
    points = [(lo, hi) for lo, hi in intervals if hi - lo <= ANGLE_EPS]
    spans = [(lo, hi) for lo, hi in intervals if hi - lo > ANGLE_EPS]
    merged = []
    for lo, hi in sorted(spans):
        if not merged or lo > merged[-1][1] + ANGLE_EPS:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    result = [(max(0.0, lo), min(pi, hi)) for lo, hi in merged]
    for lo, _hi in sorted(points):
        angle = min(pi, max(0.0, lo))
        if not any(lo_a - ANGLE_EPS <= angle <= hi_a + ANGLE_EPS for lo_a, hi_a in result):
            result.append((angle, angle))
    return sorted(result)


@dataclass(frozen=True)
class Placement:
    fits: bool
    rotation_deg: float | None
    translate_x: float | None
    translate_y: float | None
    used_width: float | None
    used_height: float | None

    def public(self):
        if not self.fits:
            return {"fits": False}
        return {
            "fits": True,
            "rotation_deg": rounded(self.rotation_deg, 5),
            "translate": [rounded(self.translate_x, 5), rounded(self.translate_y, 5)],
            "used_width": rounded(self.used_width, 6),
            "used_height": rounded(self.used_height, 6),
        }


def rectangle_placement(cells, width, height):
    """Find a concrete rotation/translation that fits the shape in an a x b box."""
    if width <= 0 or height <= 0:
        raise InputError("Opening sides must be positive.")
    hull = shape_hull(cells)
    constraints = ((1.0, 0.0, float(width)), (0.0, 1.0, float(height)))
    intervals = feasible_rotations(hull, constraints)
    for interval in intervals:
        placement = _placement_from_interval(hull, interval, width, height)
        if placement.used_width <= width + FIT_EPS and placement.used_height <= height + FIT_EPS:
            return placement
    return Placement(False, None, None, None, None, None)


def _verified_placement(hull, intervals, directions, limits):
    for interval in intervals:
        placement = _placement_from_interval(hull, interval)
        theta = np.radians(placement.rotation_deg)
        ct, st = cos(theta), sin(theta)
        used = [
            directional_width(hull, ct * nx - st * ny, st * nx + ct * ny)
            for nx, ny in directions
        ]
        if all(span <= limit + FIT_EPS for span, limit in zip(used, limits, strict=True)):
            return Placement(True, placement.rotation_deg, placement.translate_x,
                             placement.translate_y, used[0], used[1])
    return Placement(False, None, None, None, None, None)


def _placement_from_interval(hull, interval, width=None, height=None):
    theta = interval[0] if interval[1] - interval[0] <= ANGLE_EPS else (interval[0] + interval[1]) / 2.0
    ct, st = cos(theta), sin(theta)
    # Constraints rotate the wall normals by R(theta); equivalently the sheet
    # rotates by the inverse R(-theta), giving the bbox spans below.
    rotated = hull @ np.array([[ct, -st], [st, ct]])
    xmin, ymin = rotated.min(axis=0)
    xmax, ymax = rotated.max(axis=0)
    used_w, used_h = float(xmax - xmin), float(ymax - ymin)
    if width is None:
        tx, ty = -xmin, -ymin
    else:
        tx = (width - used_w) / 2.0 - xmin
        ty = (height - used_h) / 2.0 - ymin
    return Placement(True, float(np.degrees(theta)), float(tx), float(ty), used_w, used_h)


def parallelogram_placement(cells, directions, limits):
    """Fit a shape into an opening bounded by two parallel wall pairs.

    ``directions`` are the two wall-normal unit vectors (not necessarily
    orthogonal for a sheared parallelogram) and ``limits`` their inner widths.
    """
    hull = shape_hull(cells)
    constraints = tuple(
        (float(nx), float(ny), float(limit))
        for (nx, ny), limit in zip(directions, limits, strict=True)
    )
    intervals = feasible_rotations(hull, constraints)
    return _verified_placement(hull, intervals, directions, limits)
