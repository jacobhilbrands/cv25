"""Synthetic chessboard "photos" for tests: a known board, drawn top-down and warped into a photo."""
import cv2
import numpy as np

BACK_RANK = ["rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"]
LIGHT, DARK = (235, 235, 235), (115, 100, 95)            # square colors (BGR); dark squares must stay above the black-piece range
WHITE_PIECE, BLACK_PIECE = (120, 170, 220), (20, 20, 20)  # piece colors (BGR), inside the pipeline's HSV ranges
TABLE = (90, 140, 190)                                  # tan table (BGR)

# Four photo corners (top-left, top-right, bottom-right, bottom-left) for different camera angles
QUADS = [np.float32([[150, 250], [650, 200], [720, 700], [80, 640]]),
         np.float32([[100, 180], [700, 230], [620, 720], [170, 600]]),
         np.float32([[200, 150], [640, 260], [690, 650], [110, 700]])]


def start_board():
    """Starting position as an 8x8 array of names (row 0 = rank 8, White at the bottom)."""
    board = np.full((8, 8), "empty", dtype=object)
    for c in range(8):
        board[0, c], board[1, c] = "black-" + BACK_RANK[c], "black-pawn"
        board[6, c], board[7, c] = "white-pawn", "white-" + BACK_RANK[c]
    return board


def random_board(rng, max_removed=14):
    board = start_board()
    for _ in range(rng.randint(0, max_removed)):
        board[rng.randrange(8), rng.randrange(8)] = "empty"
    return board


def top_down(board):
    """800 x 800 top-down board: white 55 px margin, dark squares where row + column is odd (a1 is dark)."""
    img = np.full((800, 800, 3), 255, np.uint8)
    for r in range(8):
        for c in range(8):
            x0, y0 = int(55 + c * 86.25), int(55 + r * 86.25)
            color = DARK if (r + c) % 2 == 1 else LIGHT
            cv2.rectangle(img, (x0, y0), (int(x0 + 86.25), int(y0 + 86.25)), color, -1)
            if board[r, c] != "empty":
                disc = WHITE_PIECE if board[r, c].startswith("white") else BLACK_PIECE
                cv2.circle(img, (int(x0 + 43), int(y0 + 43)), 24, disc, -1)
    return img


def make_photo(board, quad=None, quarter_turns=0):
    """Warp the top-down board into an 800 x 800 photo. Returns (photo, detections, homography).

    `quarter_turns` rotates the board in the photo; detections mimic a detector (box base at the piece's square)."""
    quad = QUADS[0] if quad is None else quad
    corners = np.float32([[0, 0], [799, 0], [799, 799], [0, 799]])
    H = cv2.getPerspectiveTransform(corners, np.roll(quad, quarter_turns, axis=0))
    photo = np.full((800, 800, 3), TABLE, np.uint8)
    photo = cv2.warpPerspective(top_down(board), H, (800, 800), dst=photo, borderMode=cv2.BORDER_TRANSPARENT)
    dets = []
    for r in range(8):
        for c in range(8):
            if board[r, c] != "empty":
                base = cv2.perspectiveTransform(
                    np.float32([[[55 + (c + 0.5) * 86.25, 55 + (r + 0.5) * 86.25]]]), H)[0, 0]
                y1 = base[1] - (5 / 6) * 60.0
                dets.append({"label": board[r, c], "conf": 0.9,
                             "box": np.array([base[0] - 20, y1, base[0] + 20, y1 + 60.0])})
    return photo, dets, H
