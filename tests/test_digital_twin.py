"""Tests for the digital-twin notebook: its function cells are executed directly, so the notebook is the source of truth."""
import glob
import json
import os
import random

import numpy as np
import pytest

from synthetic import QUADS, make_photo, random_board, start_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "03_yolo_detection", "03_digital_twin.ipynb")
pytest.importorskip("cv2")
pytest.importorskip("tqdm")
pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def twin():
    """Namespace with the notebook's pure-function cells executed (no Colab, no YOLO)."""
    needles = ("BOARD_PX = 800", "def match_luminosity", "def assign_to_squares", "def square_brightness", "LIMITS = ")
    ns = {"os": os, "json": json}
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
