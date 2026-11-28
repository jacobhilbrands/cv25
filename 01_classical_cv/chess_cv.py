"""Classical (non-learning) chessboard analysis with OpenCV.

Pipeline for one photo:

1. resize to 800 x 800 and normalize the luminosity (LAB L channel)
2. keep near-white pixels (the board's white border), Canny edges, Hough line segments
3. intersect all line pairs, take the convex hull, simplify it to the board's corner polygon
4. warp the board to a top-down square (homography) and cut off its fixed margin
5. mark each of the 8 x 8 squares as occupied if enough piece-colored pixels lie in its center
6. map every occupied square back into the photo to get a bounding box per piece

Command line (same input/output format as the course interface)::

    python chess_cv.py --input input.json --output output.json

``input.json`` is ``{"image_files": ["path/a.jpg", ...]}``. The output is a list with one entry per
image: ``image``, ``num_pieces``, ``board`` (8 x 8 occupancy matrix) and ``detected_pieces`` (boxes in
original image pixels). If no board is found in an image, its entry has ``num_pieces`` 0, an empty
board and an ``error`` field instead of stopping the run.
"""
import argparse
import json

import cv2
import numpy as np

# --- Constants (all tuned by hand on the ChessReD photos) -------------------------------------------
IMG_SIZE = 800                                   # photos are resized to IMG_SIZE x IMG_SIZE
REF_L_MEAN, REF_L_STD = 131.02156, 64.48178      # luminosity statistics of a reference photo

BOARD_WHITE_LOW = (0, 0, 200)                    # HSV range of the white board border
BOARD_WHITE_HIGH = (180, 15, 255)
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_THRESHOLD, HOUGH_MIN_LENGTH, HOUGH_MAX_GAP = 100, 50, 10
MIN_DETERMINANT = 3000                           # lines that are nearly parallel are not intersected
APPROX_EPSILON = 0.02                            # polygon simplification, relative to the hull perimeter

TRIM_PX = 55                                     # white margin around the 8 x 8 squares in the warped board
PIECE_WHITE_LOW, PIECE_WHITE_HIGH = (5, 50, 130), (50, 150, 255)   # HSV range of the white pieces
PIECE_BLACK_LOW, PIECE_BLACK_HIGH = (0, 0, 0), (180, 255, 30)      # HSV range of the black pieces
CENTER_RATIO = 0.2                               # only the central 20 % (of the side) of a square is examined
OCCUPIED_RATIO = 0.25                            # share of piece-colored pixels that marks a square occupied


# --- Step 1: loading and luminosity ---------------------------------------------------------------
def load_image(path):
    """Read an image. Returns (image resized to IMG_SIZE x IMG_SIZE, original (height, width))."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE)), img.shape[:2]


def match_luminosity(img):
    """Shift and scale the L channel (LAB) to the reference mean and standard deviation.

    Some photos are much brighter than others, which breaks fixed thresholds."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    l = (l - l.mean()) * (REF_L_STD / (l.std() + 1e-8)) + REF_L_MEAN
    l = np.clip(l, 0, 255)
    matched = cv2.merge([l, a, b]).astype(np.uint8)
    return cv2.cvtColor(matched, cv2.COLOR_LAB2BGR)


# --- Step 2 and 3: find the board ---------------------------------------------------------------
def white_mask(img):
    """Binary mask of near-white pixels (the board's white border and light squares)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(BOARD_WHITE_LOW), np.array(BOARD_WHITE_HIGH))


def line_segments(mask):
    """Canny edges of the mask, then Hough line segments as an (N, 4) array. Returns (edges, segments)."""
    edges = cv2.Canny(mask, CANNY_LOW, CANNY_HIGH, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, HOUGH_THRESHOLD,
                            minLineLength=HOUGH_MIN_LENGTH, maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return edges, np.zeros((0, 4), dtype=np.int32)
    return edges, lines.reshape(-1, 4)      # shape (N, 1, 4) in OpenCV 4, (N, 4) in OpenCV 5


def line_intersections(segments):
    """Intersection points (truncated to integers) of every pair of segments that are not near-parallel."""
    s = segments.astype(np.float64)
    x1, y1, x2, y2 = s.T
    dx, dy = x1 - x2, y1 - y2
    c = x1 * y2 - y1 * x2
    det = dx[:, None] * dy[None, :] - dy[:, None] * dx[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (c[:, None] * dx[None, :] - dx[:, None] * c[None, :]) / det
        py = (c[:, None] * dy[None, :] - dy[:, None] * c[None, :]) / det
    keep = np.triu(np.abs(det) >= MIN_DETERMINANT, k=1)
    return np.trunc(np.stack([px[keep], py[keep]], axis=1)).astype(np.int64)


def board_polygon(points, shape):
    """Corner polygon of the board: convex hull of the in-image intersection points, simplified.

    The hull is simplified with growing tolerance until exactly 4 corners remain. Returns a (k, 2) array
    (k = 4 unless no 4-gon was found) or None if there are too few points."""
    if len(points) < 4:
        return None
    h, w = shape[:2]
    inside = points[(points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)]
    if len(inside) < 4:
        return None
    hull = cv2.convexHull(inside.astype(np.float32))
    perimeter = cv2.arcLength(hull, True)
    first = cv2.approxPolyDP(hull, APPROX_EPSILON * perimeter, True)
    if len(first) < 4:
        return None
    for epsilon in (APPROX_EPSILON, 0.03, 0.04, 0.05, 0.07, 0.10):   # coarser until exactly 4 corners remain
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(-1, 2)
    return first.reshape(-1, 2)                                      # no 4-gon found: keep the first result


def find_board_corners(img):
    """Board corner polygon in image coordinates, or None. Also returns the intermediate results."""
    mask = white_mask(img)
    edges, segments = line_segments(mask)
    points = line_intersections(segments) if len(segments) else np.zeros((0, 2), dtype=np.int64)
    corners = board_polygon(points, img.shape)
    return corners, {"mask": mask, "edges": edges, "segments": segments, "points": points}


# --- Step 4: rectify ---------------------------------------------------------------------------
def order_corners(corners):
    """Order corner points as [upper-left, upper-right, lower-left, lower-right]: the two upper points by x,
    then the two lower points by x. This is the order of the destination points in `warp_board`."""
    corners = sorted(corners, key=lambda p: p[1])
    top_two = sorted(corners[:2], key=lambda p: p[0])
    bottom_two = sorted(corners[2:], key=lambda p: p[0])
    return np.array([top_two[0], top_two[1], bottom_two[0], bottom_two[1]], dtype=np.float32)


def warp_board(img, corners):
    """Top-down IMG_SIZE x IMG_SIZE view of the board. Returns (warped image, homography M)."""
    ordered = order_corners(corners)
    last = IMG_SIZE - 1
    destination = np.array([[0, 0], [last, 0], [0, last], [last, last]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(img, M, (IMG_SIZE, IMG_SIZE)), M


def trim_board(warped, crop_px=TRIM_PX):
    """Remove the board's white margin so that only the 8 x 8 squares remain."""
    h, w = warped.shape[:2]
    return warped[crop_px:h - crop_px, crop_px:w - crop_px]


# --- Step 5 and 6: pieces ----------------------------------------------------------------------
def detect_occupied_squares(board_img):
    """8 x 8 matrix with 1 where a square holds a piece, plus the two color masks (white, black pieces)."""
    hsv = cv2.cvtColor(board_img, cv2.COLOR_BGR2HSV)
    h, w = board_img.shape[:2]
    mask_white = cv2.inRange(hsv, np.array(PIECE_WHITE_LOW), np.array(PIECE_WHITE_HIGH))
    mask_black = cv2.inRange(hsv, np.array(PIECE_BLACK_LOW), np.array(PIECE_BLACK_HIGH))

    sq_x, sq_y = w // 8, h // 8
    margin_x = int((1 - CENTER_RATIO) * sq_x / 2)
    margin_y = int((1 - CENTER_RATIO) * sq_y / 2)
    board = np.zeros((8, 8), dtype=int)
    for i in range(8):
        for j in range(8):
            y0, y1 = i * sq_y + margin_y, (i + 1) * sq_y - margin_y
            x0, x1 = j * sq_x + margin_x, (j + 1) * sq_x - margin_x
            center_white = mask_white[y0:y1, x0:x1]
            center_black = mask_black[y0:y1, x0:x1]
            if np.count_nonzero(center_white) / center_white.size > OCCUPIED_RATIO:
                board[i, j] = 1
            elif np.count_nonzero(center_black) / center_black.size > OCCUPIED_RATIO:
                board[i, j] = 1
    return board, mask_white, mask_black


def piece_boxes(board, M, square_shape, crop_px=TRIM_PX):
    """Bounding box (in IMG_SIZE image coordinates) of every occupied square, via the inverse homography."""
    inv_M = np.linalg.inv(M)
    sq_h, sq_w = square_shape
    boxes = []
    for i in range(8):
        for j in range(8):
            if board[i, j] == 0:
                continue
            x0, y0 = j * sq_w + crop_px, i * sq_h + crop_px
            x1, y1 = (j + 1) * sq_w + crop_px, (i + 1) * sq_h + crop_px
            square = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.float32)
            pts = cv2.perspectiveTransform(square, inv_M).reshape(-1, 2)
            boxes.append({"xmin": int(pts[:, 0].min()), "ymin": int(pts[:, 1].min()),
                          "xmax": int(pts[:, 0].max()), "ymax": int(pts[:, 1].max())})
    return boxes


def scale_boxes(boxes, width, height):
    """Scale boxes from IMG_SIZE x IMG_SIZE back to the original image size."""
    return [{"xmin": int(b["xmin"] * width / IMG_SIZE), "ymin": int(b["ymin"] * height / IMG_SIZE),
             "xmax": int(b["xmax"] * width / IMG_SIZE), "ymax": int(b["ymax"] * height / IMG_SIZE)}
            for b in boxes]


# --- Whole pipeline ----------------------------------------------------------------------------
def analyse_image(path):
    """Run the pipeline and keep every intermediate result (used by the notebook for visualization).

    ``found`` is False if no board could be located; the later entries are then missing."""
    img, original_shape = load_image(path)
    matched = match_luminosity(img)
    corners, debug = find_board_corners(matched)
    out = {"path": path, "original_shape": original_shape, "image": img, "matched": matched,
           "corners": corners, "found": corners is not None, **debug}
    if corners is None:
        return out
    warped, M = warp_board(matched, corners)
    trimmed = trim_board(warped)
    board, mask_white, mask_black = detect_occupied_squares(trimmed)
    boxes = piece_boxes(board, M, (trimmed.shape[0] // 8, trimmed.shape[1] // 8))
    h, w = original_shape
    out.update(M=M, warped=warped, trimmed=trimmed, board=board, piece_mask_white=mask_white,
               piece_mask_black=mask_black, boxes=boxes, boxes_original=scale_boxes(boxes, w, h))
    return out


def process_chess_image(path):
    """Result dictionary for one image (the course output format)."""
    a = analyse_image(path)
    if not a["found"]:
        return {"image": path, "num_pieces": 0, "board": np.zeros((8, 8), dtype=int).tolist(),
                "detected_pieces": [], "error": "board not found"}
    return {"image": path, "num_pieces": int(np.sum(a["board"])), "board": a["board"].tolist(),
            "detected_pieces": a["boxes_original"]}


# --- Input / output and command line -----------------------------------------------------------
def read_input_json(json_path):
    with open(json_path, "r") as f:
        return json.load(f)["image_files"]


def write_output_json(output_path, results):
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)


def main(input_json_path="input.json", output_json_path="output.json", verbose=False):
    results = []
    for image_path in read_input_json(input_json_path):
        if verbose:
            print(f"Processing {image_path}")
        try:
            results.append(process_chess_image(image_path))
        except FileNotFoundError as e:
            results.append({"image": image_path, "num_pieces": 0, "board": np.zeros((8, 8), dtype=int).tolist(),
                            "detected_pieces": [], "error": str(e)})
    write_output_json(output_json_path, results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the chessboard and the occupied squares in photos.")
    parser.add_argument("--input", "-i", default="input.json", help='JSON file {"image_files": [...]}')
    parser.add_argument("--output", "-o", default="output.json", help="where to write the results")
    parser.add_argument("--verbose", "-v", action="store_true", help="print each image path")
    args = parser.parse_args()
    results = main(args.input, args.output, args.verbose)
    failed = sum("error" in r for r in results)
    print(f"Wrote {len(results)} results to {args.output}" + (f" ({failed} without a board)" if failed else ""))
