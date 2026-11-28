import json
import random

import cv2
import numpy as np

import chess_cv
from synthetic import QUADS, make_photo, random_board


def test_order_corners_orders_top_then_left_to_right():
    shuffled = np.array([[90, 80], [10, 12], [95, 10], [8, 85]])
    ordered = chess_cv.order_corners(shuffled)
    assert ordered.tolist() == [[10, 12], [95, 10], [8, 85], [90, 80]]   # two upper points, then two lower points


def test_line_intersections_finds_crossing_and_skips_parallel():
    segments = np.array([[0, 0, 100, 0],          # horizontal
                         [50, -50, 50, 50],       # vertical, crosses at (50, 0)
                         [0, 40, 100, 40]])       # parallel to the first
    points = chess_cv.line_intersections(segments)
    assert (50, 0) in {tuple(p) for p in points}
    assert len(points) == 2                       # (50, 0) and (50, 40); the parallel pair is skipped


def test_board_polygon_needs_enough_points():
    assert chess_cv.board_polygon(np.array([[1, 1], [5, 5]]), (100, 100)) is None


def test_board_polygon_simplifies_to_four_corners():
    # a square whose edges bulge slightly would give 8 hull vertices at the finest tolerance
    corners = np.array([[100, 100], [700, 110], [690, 700], [90, 690]])
    bulges = np.array([[400, 98], [704, 400], [400, 705], [86, 400]])
    polygon = chess_cv.board_polygon(np.vstack([corners, bulges]), (800, 800))
    assert polygon is not None and len(polygon) == 4


def test_match_luminosity_moves_mean_to_reference():
    dark = (np.random.RandomState(0).rand(100, 100, 3) * 60).astype(np.uint8)
    matched = chess_cv.match_luminosity(dark)
    l = cv2.cvtColor(matched, cv2.COLOR_BGR2LAB)[:, :, 0].mean()
    assert abs(l - chess_cv.REF_L_MEAN) < 10


def test_pipeline_finds_board_and_occupied_squares(tmp_path):
    rng = random.Random(3)
    for quad in QUADS:
        board = random_board(rng)
        photo, _, _ = make_photo(board, quad)
        path = str(tmp_path / "photo.png")
        cv2.imwrite(path, photo)
        result = chess_cv.process_chess_image(path)
        assert "error" not in result
        truth = (board != "empty").astype(int)
        # a board seen from the side may be rotated by a multiple of 90 degrees: accept the best rotation
        accuracy = max(np.mean(np.rot90(np.array(result["board"]), k) == truth) for k in range(4))
        assert accuracy > 0.95
        assert result["num_pieces"] == int(np.sum(result["board"]))
        assert len(result["detected_pieces"]) == result["num_pieces"]


def test_blank_image_gives_error_entry_not_crash(tmp_path):
    path = str(tmp_path / "blank.png")
    cv2.imwrite(path, np.full((300, 400, 3), 120, np.uint8))
    result = chess_cv.process_chess_image(path)
    assert result["error"] == "board not found"
    assert result["num_pieces"] == 0 and result["detected_pieces"] == []


def test_command_line_round_trip(tmp_path):
    photo, _, _ = make_photo(random_board(random.Random(1)))
    img_path = str(tmp_path / "a.png")
    cv2.imwrite(img_path, photo)
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps({"image_files": [img_path, str(tmp_path / "missing.png")]}))
    chess_cv.main(str(inp), str(out))
    results = json.loads(out.read_text())
    assert len(results) == 2
    assert "error" not in results[0] and "error" in results[1]     # a missing file does not stop the run
