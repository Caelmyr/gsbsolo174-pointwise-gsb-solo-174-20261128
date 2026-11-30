"""Sieve-order service operations linking geometry planning to the store."""

from .sieve import PERIMETER_CELL_EDGES, plan_order, verify_receipt
from .values import boolean, mapping, sequence, text_value


def create_order(store, workspace_id, capture_id, payload):
    data = mapping(payload, "Sieve order request")
    title = text_value(data.get("title", "Sieve grading order"), "Sieve order name", 100)
    params = mapping(data.get("params", {}), "Sieve parameters")
    positive = sequence(data.get("positive_patches", params.get("positive_patches", [])),
                        "Positive sample islands", 1, 100)
    params = dict(params)
    params["positive_patches"] = [int(value) for value in positive]
    capture = store.find_capture(capture_id, workspace_id)
    frame = store.load_frame(capture)
    report, specification = plan_order(frame, params)
    specification["report"] = report
    specification["perimeter_cell_edges"] = PERIMETER_CELL_EDGES
    order = store.create_sieve_order(workspace_id, capture_id, title, specification)
    return order, report


def record_receipt(store, order_id, payload):
    data = mapping(payload, "Sieve receipt request")
    order = store.find_sieve_order(order_id)
    frame_missing = boolean(data.get("frame_measurement_missing", False), "Original frame missing flag")
    missing_corner = boolean(data.get("missing_corner", False), "Missing corner flag")
    marks = data.get("corner_marks")
    corner_marks = None
    if marks is not None:
        listed = sequence(marks, "Inner corner marks", 0, 4)
        corner_marks = [list(mark) for mark in listed]
    incomplete = corner_marks is None or len(corner_marks) != 4
    decision = verify_receipt(
        order["specification"], corner_marks,
        missing_corner=missing_corner or incomplete, frame_missing=frame_missing,
    )
    receipt = {
        "status": decision.status,
        "detail": decision.detail,
        "breaches": decision.breaches,
        "rechecked": decision.rechecked,
        "corner_marks": corner_marks,
        "frame_measurement_missing": frame_missing,
        "missing_corner": missing_corner,
    }
    return store.save_sieve_receipt(order_id, receipt)
