"""Brute-force cross-checks for the exact polyomino fit engine.

The reference oracle rotates every hull corner by a fine angle sweep and tests
the actual axis-aligned bounding box of the rotated corner set.  It is a
deliberately simple, independent implementation; the exact engine must agree
with it everywhere except isolated wall-contact angles that dense sampling
cannot resolve.
"""
import math
import random

import numpy as np

from trayscan.polyomino import (
    cell_corners,
    convex_hull,
    normalized_cells,
    parallelogram_placement,
    rectangle_placement,
    shape_hull,
    feasible_rotations,
    directional_width,
)


def reference_fits(cells, width, height, steps=3001):
    """Independent sweep over the rotated corner set's bounding box."""
    corners = cell_corners(normalized_cells(cells))
    theta = np.linspace(0.0, math.pi, steps)
    ct, st = np.cos(theta), np.sin(theta)
    # Point rotation R(-t); apply to every corner at every angle explicitly.
    span = np.empty((steps, 2))
    for i in range(steps):
        rotated = corners @ np.array([[ct[i], -st[i]], [st[i], ct[i]]])
        span[i] = rotated.max(axis=0) - rotated.min(axis=0)
    return bool(np.any((span[:, 0] <= width + 1e-9) & (span[:, 1] <= height + 1e-9)))


def verify_placement(cells, width, height, placement):
    corners = cell_corners(normalized_cells(cells))
    theta = math.radians(placement.rotation_deg)
    ct, st = math.cos(theta), math.sin(theta)
    rotated = corners @ np.array([[ct, -st], [st, ct]])
    moved = rotated + [placement.translate_x, placement.translate_y]
    assert moved[:, 0].min() >= -1e-7 and moved[:, 0].max() <= width + 1e-7
    assert moved[:, 1].min() >= -1e-7 and moved[:, 1].max() <= height + 1e-7
    assert placement.used_width <= width + 1e-7
    assert placement.used_height <= height + 1e-7


SHAPES = [
    [(0, 0)],
    [(0, 0), (1, 0)],
    [(0, 0), (1, 0), (0, 1)],
    [(0, 0), (1, 0), (2, 0), (3, 0)],
    [(x, y) for x in range(3) for y in range(3)],
    [(0, 0), (1, 0), (2, 0), (1, 1), (1, 2)],
    [(x, y) for x in range(4) for y in range(2)] + [(0, 2), (3, 2)],
    [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)],
]


def random_polyomino(rng, n=14):
    cells = {(0, 0)}
    while len(cells) < n:
        x, y = rng.choice(tuple(cells))
        nx, ny = x + rng.choice([-1, 0, 0, 1]), y + rng.choice([-1, 1, 1, 0])
        cells.add((nx, ny))
    return list(cells)


def main():
    rng = random.Random(7319)
    shapes = list(SHAPES) + [random_polyomino(rng) for _ in range(24)]
    mismatches = 0
    for cells in shapes:
        for width in range(1, 9):
            for height in range(1, 9):
                exact = rectangle_placement(cells, width, height).fits
                reference = reference_fits(cells, width, height)
                # The dense reference can only under-report isolated boundary
                # fits, never claim a fit the exact engine rejects.
                if reference and not exact:
                    mismatches += 1
                    print("UNDER-ACCEPT", cells, width, height)
                if exact:
                    placement = rectangle_placement(cells, width, height)
                    verify_placement(cells, width, height, placement)
    assert mismatches == 0, f"{mismatches} under-accepts"

    # Hand-derived boundary cases.
    bar = [(i, 0) for i in range(4)]
    assert rectangle_placement(bar, 4, 1).fits
    assert not rectangle_placement(bar, 3, 1).fits
    assert rectangle_placement(bar, 3.6, 3.6).fits
    assert not rectangle_placement(bar, 3.5, 3.5).fits

    ell = [(0, 0), (1, 0), (0, 1)]
    assert not rectangle_placement(ell, 3, 1).fits
    # The L tromino's axis-aligned box is 2 x 2 and never narrows to height 1.
    assert not rectangle_placement(ell, 2, 1).fits
    assert rectangle_placement(ell, 2, 2).fits

    one = rectangle_placement([(5, 5)], 1, 1)
    assert one.fits and abs(one.used_width - 1) < 1e-9 and abs(one.used_height - 1) < 1e-9

    # The staircase shape has an axis-aligned 3 x 4 bounding box, so it fits a
    # 3 x 5 opening but cannot enter a 2-wide slot.
    stair = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    assert rectangle_placement(stair, 3, 5).fits
    assert not rectangle_placement(stair, 2, 5).fits

    # Parallelogram with orthogonal normals reduces to the rectangle result.
    angle = math.radians(28)
    normals = [(math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle))]
    rect = rectangle_placement(ell, 2, 2)
    para = parallelogram_placement(ell, normals, [2.0, 2.0])
    assert para.fits == rect.fits
    bar_para = parallelogram_placement(bar, [(1.0, 0.0), (0.0, 1.0)], [4.0, 1.0])
    assert bar_para.fits

    hull = convex_hull(shape_hull(bar))
    intervals = feasible_rotations(hull, ((1, 0, 4.0), (0, 1, 1.0)))
    assert intervals and all(0 <= lo <= hi <= math.pi for lo, hi in intervals)
    print("all polyomino geometry checks passed")


if __name__ == "__main__":
    main()
