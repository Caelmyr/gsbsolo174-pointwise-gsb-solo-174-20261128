"""End-to-end browser test for the sieve grading order workflow.

Boots the real Flask app against a temporary store and drives the actual
static UI with headless Chromium: list islands, mark positives, preview and
save an order, reopen it, then exercise verified, breach, pending and
non-parallelogram receipt paths.
"""
import math
import tempfile

import numpy as np
from playwright.sync_api import expect

from trayscan.frame import Frame, Scene
from trayscan.store import WorkspaceStore
from trayscan.web import create_app


def build_store(root):
    store = WorkspaceStore(root)
    workspace = store.create_workspace("Sieve browser trial", "Bench")
    height = width = 140
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    valid = np.ones((height, width), dtype=bool)

    def stamp(cells):
        for x, y in cells:
            rgb[y, x] = [230, 230, 230]

    shapes = {
        1: [(x, y) for x in range(2, 8) for y in range(2, 8)],       # 6x6 positive
        3: [(60 + x, 60 + y) for x in range(4) for y in range(4)],   # 4x4 positive
        2: [(100, 2 + y) for y in range(40)],                        # 1x40 control
    }
    for cells in shapes.values():
        stamp(cells)
    scene = Scene.read({
        "name": "Tray pass", "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "tray-source", "specimen_part": "flat-tray", "mm_per_pixel": 1.0,
    })
    capture = store.add_capture(workspace["id"], Frame(rgb, valid, scene))
    return workspace, capture


def test_sieve_workflow(page, base_url):
    page.goto(base_url)
    page.select_option("#survey-select", label="Sieve browser trial")
    page.click("#sieve-tab")
    expect(page.locator("#sieve-panel")).to_be_visible()

    page.click("#sieve-detect")
    expect(page.locator(".island-choice")).to_have_count(3)

    # Mark the two small islands (patches 1 and 3) as positives.
    for patch in (1, 3):
        page.check(f".island-choice:has-text('Island {patch}') input")

    page.click("#sieve-preview")
    expect(page.locator(".sieve-opening")).to_contain_text("Inner opening")
    stats = page.locator(".metrics").inner_text()
    assert "2" in stats  # two accepted positives

    page.click("#sieve-form button.primary")
    expect(page.locator("#sieve-order-detail")).to_be_visible()
    expect(page.locator("#sieve-order-list button")).to_have_count(1)

    # Reopen the saved order and confirm placements are shown.
    page.click("#sieve-order-list button")
    expect(page.locator(".placement-card.good")).to_have_count(2)

    # Read the chosen opening to build matching corners.
    import json
    orders = page.request.fetch(base_url + "/api/workspaces").json()
    # Pull the order via the UI list endpoint through page.evaluate fetch.
    order = page.evaluate("""async () => {
      const ws = document.querySelector('#survey-select').value;
      const data = await fetch('/api/workspaces/' + ws + '/sieve-orders').then(r => r.json());
      return data.orders[0];
    }""")
    w = order["specification"]["opening"]["width"]
    h = order["specification"]["opening"]["height"]

    def set_corners(corners):
        for i, (x, y) in enumerate(corners):
            page.fill(f".receipt-corners label:nth-child({i+1}) input", f"{x},{y}")

    # Honest rectangle -> verified.
    set_corners([(0, 0), (w, 0), (w, h), (0, h)])
    page.click(".receipt-form button.primary")
    expect(page.locator(".status-pill.verified")).to_be_visible()

    # Too-small opening -> breach -> rejected.
    set_corners([(0, 0), (3, 0), (3, 3), (0, 3)])
    page.click(".receipt-form button.primary")
    expect(page.locator(".status-pill.rejected")).to_be_visible()
    expect(page.locator(".placement-card.bad")).to_have_count(2)

    # Non-parallelogram -> rejected with the explicit reason.
    set_corners([(0, 0), (w, 0), (w + 1, h), (0, h)])
    page.click(".receipt-form button.primary")
    expect(page.locator("#sieve-order-detail")).to_contain_text("parallelogram")

    # Missing evidence -> pending.
    page.check(".receipt-form .check input")
    page.click(".receipt-form button.primary")
    expect(page.locator(".status-pill.pending")).to_be_visible()

    # A genuinely sheared parallelogram with the same inner widths verifies.
    page.uncheck(".receipt-form .check input")
    angle = math.radians(18)
    sheared = [
        (0, 0),
        (w * math.cos(angle), w * math.sin(angle)),
        (w * math.cos(angle) - h * math.sin(angle), w * math.sin(angle) + h * math.cos(angle)),
        (-h * math.sin(angle), h * math.cos(angle)),
    ]
    set_corners([(round(x, 4), round(y, 4)) for x, y in sheared])
    page.click(".receipt-form button.primary")
    expect(page.locator(".status-pill.verified")).to_be_visible()


if __name__ == "__main__":
    import threading
    import unittest
    from werkzeug.serving import make_server
    from playwright.sync_api import sync_playwright
    from playwright._impl._errors import TargetClosedError

    root = tempfile.mkdtemp()
    workspace, capture = build_store(root)
    app = create_app(root)
    server = make_server("127.0.0.1", 8317, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(
                    executable_path="/opt/pointwise-env/browsers/chromium-1255/chrome-linux64/chrome",
                    args=["--no-sandbox"],
                )
            except TargetClosedError as exc:
                raise unittest.SkipTest("Headless Chromium cannot launch in this sandbox (missing system libraries).") from exc
            page = browser.new_page()
            test_sieve_workflow(page, "http://127.0.0.1:8317")
            browser.close()
    finally:
        server.shutdown()
    print("browser sieve workflow passed")
