"""Tests for the digital-twin notebook: its function cells are executed directly, so the notebook is the source of truth."""
import glob
import json
import os
import random

import numpy as np
import pytest

import ast

import cv2

from synthetic import QUADS, make_photo, random_board, start_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "03_yolo_detection", "03_digital_twin.ipynb")
pytest.importorskip("cv2")
pytest.importorskip("tqdm")
pytest.importorskip("matplotlib")
pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def twin():
    """Namespace with the notebook's pure-function cells executed (no Colab, no YOLO)."""
    needles = ("BOARD_PX = 800", "def match_luminosity", "def assign_to_squares", "def square_brightness", "LIMITS = ",
               "def rectify_playing_area", "def analyse_image", "VARIANTS = ")
    ns = {"os": os, "json": json, "YOLO": object, "CORNER_WEIGHTS": "/nonexistent/corners.pt"}   # no model files in tests
    for cell in json.load(open(NOTEBOOK))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(n in src for n in needles):
            exec(src, ns)
    return ns


@pytest.mark.parametrize("quad_index", range(len(QUADS)))
@pytest.mark.parametrize("quarter_turns", range(4))
def test_board_found_and_orientation_recovered(twin, quad_index, quarter_turns):
    board = random_board(random.Random(10 * quad_index + quarter_turns))
    photo, dets, _ = make_photo(board, QUADS[quad_index], quarter_turns)
    corners = twin["find_board_corners"](twin["match_luminosity"](photo))
    assert corners is not None
    warped, M = twin["rectify"](photo, corners)
    predicted, _ = twin["assign_to_squares"](dets, M, 0.25, 5 / 6)
    k, _ = twin["choose_rotation"](predicted, twin["square_brightness"](warped))
    assert np.all(np.rot90(predicted, k) == board)


def test_pieces_alone_decide_when_checkerboard_is_unreadable(twin):
    board = start_board()
    flat = np.full((8, 8), 128.0, dtype=np.float32)
    for turns in range(4):
        observed = np.rot90(board, turns)
        k, _ = twin["choose_rotation"](observed, flat)
        assert np.all(np.rot90(observed, k) == board)


def test_assign_ignores_points_outside_board_and_keeps_most_confident(twin):
    M = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])           # identity homography
    inside = twin["MARGIN"] + 10
    dets = [{"label": "white-pawn", "conf": 0.5, "box": np.array([inside - 5, inside - 50, inside + 5, inside + 10])},
            {"label": "black-pawn", "conf": 0.9, "box": np.array([inside - 5, inside - 50, inside + 5, inside + 10])},
            {"label": "white-king", "conf": 0.9, "box": np.array([0, 0, 10, 10])}]          # outside the playing area
    board, score = twin["assign_to_squares"](dets, M, 0.25, 1.0)
    assert board[0, 0] == "black-pawn"
    assert (board != "empty").sum() == 1


def test_fen_of_start_position(twin):
    assert twin["to_fen"](start_board()) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def test_limits_remove_lowest_confidence_extras(twin):
    board = start_board()
    board[4, 4] = "white-king"
    score = np.ones((8, 8))
    score[4, 4] = 0.1
    fixed = twin["enforce_limits"](board, score)
    assert (fixed == "white-king").sum() == 1 and fixed[4, 4] == "empty"


def test_position_validity_uses_chess_rules(twin):
    pytest.importorskip("chess")
    assert twin["check_position"](start_board())[0] is True
    bad = start_board()
    bad[4, 4] = "white-king"
    valid, problems = twin["check_position"](bad)
    assert valid is False and "TOO_MANY_KINGS" in problems


def test_notebooks_are_committed_without_outputs():
    for path in glob.glob(os.path.join(ROOT, "**", "*.ipynb"), recursive=True):
        for cell in json.load(open(path))["cells"]:
            if cell["cell_type"] == "code":
                assert not cell.get("outputs"), f"{os.path.relpath(path, ROOT)} contains outputs"


# --- learned corners: geometry, fallback and comparison with the classical finder -------------------------------

def true_corners(H):
    """Playing-area corners (a8, h8, h1, a1) in the photo, for the synthetic board with homography H."""
    inner = np.float32([[[55, 55], [745, 55], [745, 745], [55, 745]]])
    return cv2.perspectiveTransform(inner, H)[0]


@pytest.mark.parametrize("quarter_turns", range(4))
def test_learned_corners_give_the_right_orientation_without_any_heuristic(twin, quarter_turns):
    board = random_board(random.Random(quarter_turns))
    photo, dets, H = make_photo(board, QUADS[1], quarter_turns)
    _, M = twin["rectify_playing_area"](photo, true_corners(H))
    predicted, _ = twin["assign_to_squares"](dets, M, 0.25, 5 / 6)
    assert np.all(predicted == board)                      # k = 0 by construction: a8 is top-left


def _stub_pipeline(twin, board, quarter_turns, learned):
    photo, dets, H = make_photo(board, QUADS[0], quarter_turns)
    twin["load_image"] = lambda path: photo
    twin["detect_pieces"] = lambda img, min_conf=0.10: dets
    twin["predict_corners"] = (lambda img, conf=0.25: true_corners(H)) if learned else (lambda img, conf=0.25: None)
    return H


@pytest.mark.parametrize("quarter_turns", range(4))
def test_pipeline_uses_learned_corners_and_falls_back_to_classical(twin, quarter_turns):
    board = random_board(random.Random(100 + quarter_turns))
    for learned, expected_source in ((True, "learned"), (False, "classical")):
        _stub_pipeline(twin, board, quarter_turns, learned)
        an = twin["analyse_image"]("0.png")
        predicted, info = twin["predict_board"](an, plausible=False)
        assert info["source"] == expected_source
        assert np.all(predicted == board)                  # both finders end in the correct orientation


def test_pipeline_reports_failure_when_no_board_is_found(twin):
    twin["load_image"] = lambda path: np.full((800, 800, 3), 120, np.uint8)
    twin["detect_pieces"] = lambda img, min_conf=0.10: []
    twin["predict_corners"] = lambda img, conf=0.25: None
    board, info = twin["predict_board"](twin["analyse_image"]("0.png"))
    assert info["failed"] and (board == "empty").all()


def test_corner_report_compares_both_finders_with_annotated_corners(twin):
    board = random_board(random.Random(7))
    analyses, corner_annotations = [], []
    for i, turns in enumerate(range(4)):
        H = _stub_pipeline(twin, board, turns, learned=True)
        analyses.append(twin["analyse_image"](f"{i}.png"))
        names = ("top_left", "top_right", "bottom_right", "bottom_left")
        corner_annotations.append({"image_id": i, "corners": {n: list(map(float, p)) for n, p in zip(names, true_corners(H))}})
    ns = dict(twin)
    ns.update(anns={"images": [{"id": i, "width": 800, "height": 800} for i in range(4)],
                    "annotations": {"corners": corner_annotations}},
              test_an=analyses, display=lambda x: None)
    cell = next("".join(c["source"]) for c in json.load(open(NOTEBOOK))["cells"] if "def corner_report" in "".join(c["source"]))
    exec(cell, ns)
    df = ns["corner_df"]
    assert (df.learned_strict < 0.01).all() and df.learned_order_ok.all()      # exact corners, right order
    assert (df.classical_any_order < 2.0).all()                                # classical finder is within 2 % of the diagonal
    assert df.heuristic_agrees.all()                                           # heuristic confirms the corner model


def test_pose_label_has_normalized_box_and_four_ordered_keypoints():
    path = os.path.join(ROOT, "03_yolo_detection", "02_train_corner_detector.ipynb")
    source = next("".join(c["source"]) for c in json.load(open(path))["cells"] if "def corners_to_label" in "".join(c["source"]))
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "corners_to_label")
    ns = {"CORNER_ORDER": ("top_left", "top_right", "bottom_right", "bottom_left")}
    exec(ast.get_source_segment(source, function), ns)
    corners = {"top_left": [100, 200], "top_right": [900, 180], "bottom_right": [950, 800], "bottom_left": [80, 820]}
    values = ns["corners_to_label"](corners, 1000, 1000).split()
    assert len(values) == 5 + 4 * 3 and values[0] == "0"
    cx, cy, w, h = map(float, values[1:5])
    keypoints = np.array(values[5:], dtype=float).reshape(4, 3)
    assert list(keypoints[:, 2]) == [2, 2, 2, 2]                              # all visible
    assert np.allclose(keypoints[0, :2], [0.1, 0.2]) and np.allclose(keypoints[3, :2], [0.08, 0.82])   # a8 first, a1 last
    assert cx - w / 2 <= keypoints[:, 0].min() and cx + w / 2 >= keypoints[:, 0].max()                 # box contains the corners
    assert cy - h / 2 <= keypoints[:, 1].min() and cy + h / 2 >= keypoints[:, 1].max()
