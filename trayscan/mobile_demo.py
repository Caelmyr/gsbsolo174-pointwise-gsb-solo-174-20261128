"""Deterministic exercise work card for the balance-mobile assembly workbench."""

DEMO_CARD = {
    "card_id": "P3-MOBILE-01",
    "stones": [
        {"id": "S-01", "weight_g": 18.0, "tag_code": "TAG-A101", "cell_position": "tray cell A1"},
        {"id": "S-02", "weight_g": 16.0, "tag_code": "TAG-A102", "cell_position": "tray cell A2"},
        {"id": "S-03", "weight_g": 22.0, "tag_code": "TAG-B203", "cell_position": "tray cell B3"},
        {"id": "S-04", "weight_g": 14.0, "tag_code": "TAG-B204", "cell_position": "tray cell B4"},
        {"id": "S-05", "weight_g": 32.0, "tag_code": "TAG-C305", "cell_position": "tray cell C5"},
    ],
    "rods": [
        {"id": "R-01", "weight_g": 6.0, "eye_position": "eye E1", "orientation": "card-side-up",
         "left_holes": [
             {"distance_mm": 60.0, "clasp_ring": "red", "hole_code": "R01-L1"},
             {"distance_mm": 70.0, "clasp_ring": "red", "hole_code": "R01-L2"},
             {"distance_mm": 80.0, "clasp_ring": "blue", "hole_code": "R01-L3"}],
         "right_holes": [
             {"distance_mm": 60.0, "clasp_ring": "red", "hole_code": "R01-R1"},
             {"distance_mm": 75.0, "clasp_ring": "blue", "hole_code": "R01-R2"},
             {"distance_mm": 90.0, "clasp_ring": "blue", "hole_code": "R01-R3"}]},
        {"id": "R-02", "weight_g": 8.0, "eye_position": "eye E2", "orientation": "card-side-up",
         "left_holes": [
             {"distance_mm": 55.0, "clasp_ring": "green", "hole_code": "R02-L1"},
             {"distance_mm": 70.0, "clasp_ring": "green", "hole_code": "R02-L2"}],
         "right_holes": [
             {"distance_mm": 85.0, "clasp_ring": "yellow", "hole_code": "R02-R1"},
             {"distance_mm": 110.0, "clasp_ring": "yellow", "hole_code": "R02-R2"}]},
        {"id": "R-03", "weight_g": 10.0, "eye_position": "eye E3", "orientation": "card-side-up",
         "left_holes": [
             {"distance_mm": 70.0, "clasp_ring": "blue", "hole_code": "R03-L1"},
             {"distance_mm": 80.0, "clasp_ring": "red", "hole_code": "R03-L2"}],
         "right_holes": [
             {"distance_mm": 85.0, "clasp_ring": "red", "hole_code": "R03-R1"},
             {"distance_mm": 100.0, "clasp_ring": "red", "hole_code": "R03-R2"}]},
        {"id": "R-04", "weight_g": 12.0, "eye_position": "eye E4", "orientation": "card-side-up",
         "left_holes": [
             {"distance_mm": 82.0, "clasp_ring": "black", "hole_code": "R04-L1"},
             {"distance_mm": 96.0, "clasp_ring": "black", "hole_code": "R04-L2"}],
         "right_holes": [
             {"distance_mm": 44.0, "clasp_ring": "white", "hole_code": "R04-R1"},
             {"distance_mm": 104.0, "clasp_ring": "white", "hole_code": "R04-R2"}]},
    ],
    "labels": [
        {"id": "OLD-LABEL-1", "stones": ["S-01", "S-02"]},
        {"id": "OLD-LABEL-2", "stones": ["S-03", "S-04"]},
    ],
}
