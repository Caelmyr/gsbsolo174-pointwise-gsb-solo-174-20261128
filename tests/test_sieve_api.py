"""Backend API contract tests for the sieve grading order workflow.

These exercise the same endpoints and decisions the browser UI drives, using
the Flask test client, so the workflow is verified even where headless Chromium
cannot launch.
"""
import math
import tempfile

import numpy as np

from trayscan.frame import Frame, Scene
from trayscan.polyomino import rectangle_placement
from trayscan.sieve import parallelogram_from_corners
from trayscan.store import WorkspaceStore
from trayscan.web import create_app


def make_app():
    root = tempfile.mkdtemp()
    store = WorkspaceStore(root)
    app = create_app(root)
    client = app.test_client()
    workspace = client.post("/api/workspaces", json={"title": "Sieve API trial"}).get_json()
    height = width = 140
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    valid = np.ones((height, width), dtype=bool)

    def stamp(cells):
        for x, y in cells:
            rgb[y, x] = [230, 230, 230]

    shapes = {
        1: [(x, y) for x in range(2, 8) for y in range(2, 8)],
        3: [(60 + x, 60 + y) for x in range(4) for y in range(4)],
        2: [(100, 2 + y) for y in range(40)],
    }
    for cells in shapes.values():
        stamp(cells)
    scene = Scene.read({
        "name": "Tray pass", "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "tray-source", "specimen_part": "flat-tray", "mm_per_pixel": 1.0,
    })
    capture = store.add_capture(workspace["id"], Frame(rgb, valid, scene))
    return client, store, workspace["id"], capture.id


def main():
    client, store, workspace_id, capture_id = make_app()

    # Detect islands through the same measure endpoint the UI uses.
    measure = client.post(f"/api/workspaces/{workspace_id}/measure", json={
        "operation": "tray-islands", "captures": [capture_id],
        "params": {"sample_light_limit": 0.45, "minimum_pixels": 1}, "save": False,
    }).get_json()
    patches = {row["patch"]: row["samples"] for row in measure["report"]["components"]}
    assert set(patches) == {1, 2, 3}

    # Missing positive selection is rejected.
    bad = client.post(f"/api/workspaces/{workspace_id}/sieve-orders", json={
        "capture_id": capture_id, "positive_patches": [], "params": {"minimum_pixels": 1}})
    assert bad.status_code == 400

    order_response = client.post(f"/api/workspaces/{workspace_id}/sieve-orders", json={
        "capture_id": capture_id, "title": "Order one",
        "positive_patches": [1, 3], "params": {"sample_light_limit": 0.45, "minimum_pixels": 1},
    })
    assert order_response.status_code == 201
    body = order_response.get_json()
    report, order = body["report"], body["order"]
    stats = report["statistics"]
    assert stats["accepted_positives"] == 2 and stats["leaked_controls"] == 0
    assert report["perimeter_cell_edges"] == 84
    opening = report["opening"]
    assert opening["width"] + opening["height"] == 42
    assert opening["width"] > 0 and opening["height"] > 0
    # Every Pareto option must keep the 84 perimeter; chosen size is on frontier.
    for option in report["pareto_frontier"]:
        assert option["width"] + option["height"] == 42
    assert any(f["width"] == opening["width"] and f["height"] == opening["height"]
               for f in report["pareto_frontier"])
    # Each released positive has a concrete, valid placement.
    for item in report["placements"]:
        p = item["placement"]
        assert p["fits"] and p["used_width"] <= opening["width"] + 1e-7
        assert p["used_height"] <= opening["height"] + 1e-7

    # Persistence: the order is listed and re-openable.
    listed = client.get(f"/api/workspaces/{workspace_id}/sieve-orders").get_json()["orders"]
    assert len(listed) == 1 and listed[0]["id"] == order["id"]
    reopened = client.get(f"/api/sieve-orders/" + order["id"]).get_json()
    assert reopened["specification"]["positive_patches"] == [1, 3]
    assert reopened["receipt"] is None

    w, h = opening["width"], opening["height"]

    # Honest rectangle -> verified, with every promise checked.
    receipt = client.post(f"/api/sieve-orders/{order['id']}/receipt", json={
        "corner_marks": [[0, 0], [w, 0], [w, h], [0, h]]}).get_json()["receipt"]
    assert receipt["status"] == "verified"
    kinds = {row["patch"]: (row["kind"], row["passes"]) for row in receipt["rechecked"]}
    assert kinds[1] == ("positive", True) and kinds[3] == ("positive", True)
    assert kinds[2] == ("control", False)

    # Pending while a corner is missing.
    pending = client.post(f"/api/sieve-orders/{order['id']}/receipt", json={
        "missing_corner": True}).get_json()["receipt"]
    assert pending["status"] == "pending" and pending["breaches"] == []

    # Non-parallelogram is explicitly rejected.
    bad_para = client.post(f"/api/sieve-orders/{order['id']}/receipt", json={
        "corner_marks": [[0, 0], [w, 0], [w + 1, h], [0, h]]}).get_json()["receipt"]
    assert bad_para["status"] == "rejected" and "parallelogram" in bad_para["detail"]

    # Undersized opening -> promised positives fail -> breach rejection.
    breach = client.post(f"/api/sieve-orders/{order['id']}/receipt", json={
        "corner_marks": [[0, 0], [3, 0], [3, 3], [0, 3]]}).get_json()["receipt"]
    assert breach["status"] == "rejected"
    assert {item["patch"] for item in breach["breaches"]} == {1, 3}

    # A sheared parallelogram with the same inner widths still verifies.
    angle = math.radians(18)
    sheared = [
        [0, 0],
        [w * math.cos(angle), w * math.sin(angle)],
        [w * math.cos(angle) - h * math.sin(angle), w * math.sin(angle) + h * math.cos(angle)],
        [-h * math.sin(angle), h * math.cos(angle)],
    ]
    sheared_receipt = client.post(f"/api/sieve-orders/{order['id']}/receipt", json={
        "corner_marks": [[round(x, 4), round(y, 4)] for x, y in sheared]}).get_json()["receipt"]
    assert sheared_receipt["status"] == "verified"

    # Corner ordering helper returns unit normals and the two inner widths.
    _corners, normals, widths = parallelogram_from_corners([[0, 0], [w, 0], [w, h], [0, h]])
    assert sorted(round(value, 6) for value in widths) == sorted([float(w), float(h)])

    # A control that genuinely cannot enter any perimeter-84 opening is blocked.
    big = [(x, y) for x in range(60) for y in range(60)]
    assert not rectangle_placement(big, 41, 1).fits
    print("sieve API contract checks passed")


if __name__ == "__main__":
    main()
