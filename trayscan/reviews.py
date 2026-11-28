"""Review saved surface findings against the operation's actual evidence."""

from uuid import uuid4

import numpy as np

from .store import StaleRecord
from .values import InputError, integer, member, now_iso, text_value


STATES = ("verified", "retake", "note")


def _locations(rows, maximum=6):
    listed = ", ".join(f"({row.get('original_x')}, {row.get('original_y')})" for row in rows[:maximum])
    return listed + (f" and {len(rows) - maximum} more" if len(rows) > maximum else "")


def _window_box(window, shape):
    bounds = window.get("bounds_xyxy")
    height, width = shape
    if not isinstance(bounds, list) or len(bounds) != 4 or not all(isinstance(item, int) for item in bounds):
        raise InputError("The saved tray window has no readable original bounds.")
    left, top, right, bottom = bounds
    if not 0 <= left <= right < width or not 0 <= top <= bottom < height:
        raise InputError("The saved tray window lies outside the original capture grid.")
    inside = np.zeros(shape, dtype=bool)
    inside[top : bottom + 1, left : right + 1] = True
    return inside


def tray_pair_check(result, arrays):
    """Re-derive the saved tray-pair purpose's evidence from the stored planes."""
    window = result.report.get("tray_window")
    if result.operation != "tray-repeat" or not isinstance(window, dict):
        return None
    purpose = window.get("purpose")
    if purpose is None:
        return None
    if purpose not in ("coverage", "paired"):
        return {"eligible": False, "reason": "The saved tray window purpose is not supported."}
    support = arrays["support"].astype(bool)
    paired = arrays["paired"].astype(bool) if "paired" in arrays else support
    conflict = arrays["conflict"].astype(bool) if "conflict" in arrays else np.zeros_like(support)
    # Coverage gaps and pair-table gaps are stored under the same evidence plane.
    missing = arrays["missing"].astype(bool) if "missing" in arrays else np.zeros_like(support)
    inside = _window_box(window, support.shape)
    expected = int(np.count_nonzero(inside))
    recorded = result.report.get("statistics", {}).get("expected_window_pixels")
    if recorded != expected:
        return {"eligible": False, "reason": "The saved window size and original bounds disagree."}
    raw = arrays["main"]
    if np.any(support & ~np.isfinite(raw)):
        return {"eligible": False, "reason": "A recorded original pixel has no saved light value."}
    if np.any(conflict & ~paired):
        return {"eligible": False, "reason": "A recorded conflict lies outside the measured pairs."}
    if np.any(missing & ~inside):
        return {"eligible": False, "reason": "A recorded gap lies outside the fixed tray window."}
    if "source_measured" in arrays and "repeat_measured" in arrays:
        first = arrays["source_measured"].astype(bool)
        second = arrays["repeat_measured"].astype(bool)
        if not (np.array_equal(first | second, support) and np.array_equal(first & second, paired)):
            return {"eligible": False, "reason": "The saved capture presence does not match the stored support and pairs."}
    rows_of = lambda mask: [
        {"original_x": int(x), "original_y": int(y)}
        for y, x in zip(*np.nonzero(mask), strict=True)
    ]
    if purpose == "coverage":
        unmeasured = int(np.count_nonzero(inside & ~support))
        if unmeasured:
            return {
                "eligible": False,
                "reason": f"{unmeasured} pixel(s) of the fixed tray window are unmeasured in both photographs at original {_locations(rows_of(inside & ~support))}.",
            }
        if np.any(support & ~inside):
            return {"eligible": False, "reason": "The saved support includes pixels outside the fixed tray window."}
        if np.any(missing):
            return {"eligible": False, "reason": "The saved coverage still records unmeasured original pixels."}
        if np.any(conflict):
            return {
                "eligible": False,
                "reason": f"A measured pair disagrees beyond the saved tolerance at original {_locations(rows_of(conflict))}; a coverage map cannot hide measured conflict.",
            }
        return {
            "eligible": True,
            "reason": "Every original pixel in the fixed window is measured at least once and no measured pair exceeds the saved tolerance.",
        }
    if purpose == "paired":
        if not np.array_equal(inside, paired):
            return {
                "eligible": False,
                "reason": f"The two photographs do not both measure the whole fixed window; gaps remain at original {_locations(rows_of(inside & ~paired))}.",
            }
        if not np.array_equal(paired, support):
            return {"eligible": False, "reason": "The paired table no longer covers exactly the measured pairs of the saved window."}
        if np.any(missing):
            return {"eligible": False, "reason": "The paired table still records unmeasured original pixels."}
        table = result.report.get("pairs")
        if not isinstance(table, list) or len(table) != int(np.count_nonzero(paired)):
            return {"eligible": False, "reason": "The saved point-by-point rows no longer match the measured pairs."}
        if any(not isinstance(row.get("difference"), (int, float)) for row in table):
            return {"eligible": False, "reason": "A saved point-by-point row is missing its signed difference."}
        tolerance = window.get("agreement_limit")
        if not isinstance(tolerance, (int, float)):
            return {"eligible": False, "reason": "The saved tray window has no recorded light tolerance."}
        outside = {
            (int(row.get("original_x")), int(row.get("original_y")))
            for row in table
            if abs(row.get("difference", 0)) > tolerance + 1e-7
        }
        marked = {
            (int(row.get("original_x")), int(row.get("original_y")))
            for row in table
            if isinstance(row.get("difference"), (int, float)) and abs(row.get("difference")) > tolerance - 1e-7
        }
        measured = {(int(x), int(y)) for y, x in zip(*np.nonzero(conflict), strict=True)}
        if not measured <= marked or outside - measured:
            return {"eligible": False, "reason": "The saved table's values disagree with the stored pairs and tolerance."}
        flagged = {
            (int(row.get("original_x")), int(row.get("original_y")))
            for row in table
            if row.get("outside_agreement") is True
        }
        if flagged != measured:
            return {"eligible": False, "reason": "The saved table's outside-tolerance marks disagree with the stored pairs."}
        if np.any(conflict):
            return {
                "eligible": True,
                "reason": f"Both photographs measured the full fixed window; {int(np.count_nonzero(conflict))} recorded difference(s) exceed the saved tolerance at original {_locations(rows_of(conflict))} and remain confirmed.",
            }
        return {
            "eligible": True,
            "reason": "Both photographs measured every original pixel of the fixed window; the signed differences are kept as recorded.",
        }
    return {"eligible": False, "reason": "The saved tray window purpose is not supported."}


def eligibility(result, arrays):
    tray = tray_pair_check(result, arrays)
    if tray is not None:
        return {"eligible": tray["eligible"], "evidence_revision": result.fingerprint, "reason": tray["reason"]}
    decision = result.report.get("decision")
    if isinstance(decision, dict) and decision.get("usable") is False:
        return {
            "eligible": False,
            "evidence_revision": result.fingerprint,
            "reason": decision.get("reason") or "The operation did not meet its measurement requirements.",
        }
    plane = arrays["main"]
    support = arrays["support"].astype(bool)
    usable = int(np.count_nonzero(support & np.isfinite(plane)))
    if usable < 4:
        return {
            "eligible": False, "evidence_revision": result.fingerprint,
            "reason": "Fewer than four valid measured pixels are saved with this finding.",
        }
    return {
        "eligible": True, "evidence_revision": result.fingerprint,
        "reason": "This saved finding has enough original evidence to be accepted.",
    }


def change_status(store, result_id, payload):
    result = store.find_result(result_id)
    store.verify_result_sources(result)
    planes = store.load_result_arrays(result)
    state = member(payload.get("status"), STATES, "Review decision")
    permission = eligibility(result, planes)
    if state == "verified" and not permission["eligible"]:
        raise InputError(permission["reason"])
    expected = integer(payload.get("revision", 0), "Previous review revision", 0, 100000)
    observer = text_value(payload.get("reviewer", ""), "Inspector initials", 50)
    note = text_value(payload.get("note", ""), "Review note", 700, required=state != "verified")
    identity = uuid4().hex
    latest = None
    with store.transaction() as conn:
        previous = conn.execute(
            "SELECT id,revision,status FROM review WHERE result_id=? ORDER BY revision DESC LIMIT 1",
            (result.id,),
        ).fetchone()
        revision = previous["revision"] if previous is not None else 0
        if revision != expected:
            raise StaleRecord("The review changed after this page opened. Reload before recording a decision.")
        if previous is not None:
            latest = previous["id"]
        if state == "note" and previous is not None:
            state = previous["status"]
        conn.execute(
            "INSERT INTO review VALUES (?,?,?,?,?,?,?,?)",
            (identity, result.id, latest, state, observer, note, now_iso(), revision + 1),
        )
    records = store.review_history(result.id)
    return {"record": next(item for item in records if item["id"] == identity), "eligibility": permission}


def review_directory(store, result):
    arrays = store.load_result_arrays(result)
    records = store.review_history(result.id)
    return {"history": records, "eligibility": eligibility(result, arrays), "decision": records[-1] if records else None}
