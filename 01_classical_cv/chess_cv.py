import cv2
import numpy as np
import json

def read_input_json(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)["image_files"]

def write_output_json(output_path, results):
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
def process_chess_image(image_path):

    def load_and_preprocess(image_path):
        """Loads and resizes the image."""
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error loading {image_path}")
            return None
        img = cv2.resize(img, (800, 800))
        return img
    
    def match_luminosity(target_img, reference_img):
        # Convert both images to LAB
        target_lab = cv2.cvtColor(target_img, cv2.COLOR_BGR2LAB).astype(np.float32)
  

        # Split channels
        l_target, a_target, b_target = cv2.split(target_lab)
         # Normalize L channel
        mean_ref, std_ref = 131.02156, 64.48178
        mean_tar, std_tar = l_target.mean(), l_target.std()

        l_matched = (l_target - mean_tar) * (std_ref / (std_tar + 1e-8)) + mean_ref
        l_matched = np.clip(l_matched, 0, 255)

        # Merge and convert back to BGR
        matched_lab = cv2.merge([l_matched, a_target, b_target]).astype(np.uint8)
        matched_bgr = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)

        return matched_bgr
    
  

        

    def get_chessboard_corners(img):
        """Detects the chessboard corners using edge detection and Hough transform."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 15, 255])
        
        mask = cv2.inRange(hsv, lower_white, upper_white)
        edges = cv2.Canny(mask, 50, 150, apertureSize=3)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)
        if lines is None:
            return None
        
        def line_intersection(line1, line2):
            x1, y1, x2, y2 = line1
            x3, y3, x4, y4 = line2
            det = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(det) < 3000:
                return None
            px = ((x1*y2 - y1*x2) * (x3 - x4) - (x1 - x2) * (x3*y4 - y3*x4)) / det
            py = ((x1*y2 - y1*x2) * (y3 - y4) - (y1 - y2) * (x3*y4 - y3*x4)) / det
            return int(px), int(py)

        bounding_box = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                point = line_intersection(lines[i][0], lines[j][0])
                if point:
                    bounding_box.append(point)

        if len(bounding_box) < 4:
            return None
        
        def fit_quadrilateral(bounding_box, img_shape):
            h, w = img_shape[:2]
            points = np.array([p for p in bounding_box if 0 <= p[0] < w and 0 <= p[1] < h], dtype=np.float32)
            if len(points) < 4:
                return None
            hull = cv2.convexHull(points)
            epsilon = 0.02 * cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, epsilon, True)
            if len(approx) < 4:
                return None
            return approx.reshape(-1, 2)

        return fit_quadrilateral(bounding_box, img.shape)

    def warp_chessboard(img, corners):
        """Applies a perspective transformation to get a top-down view of the chessboard."""
        def order_corners(corners):
            corners = sorted(corners, key=lambda x: x[1])
            top_two = sorted(corners[:2], key=lambda x: x[0])
            bottom_two = sorted(corners[2:], key=lambda x: x[0])
            return np.array([top_two[0], top_two[1], bottom_two[0], bottom_two[1]], dtype=np.float32)

        if corners is None:
            return None
        
        ordered_corners = order_corners(corners)
        dest_corners = np.array([[0, 0], [799, 0], [0, 799], [799, 799]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(ordered_corners, dest_corners)
        return cv2.warpPerspective(img, M, (800, 800)),M
    
    def manual_trim(img, crop_px=55):
        """Manually trims the chessboard by removing a fixed number of pixels from each side."""
 
        # Define the cropping margins (adjust these values as needed)
        h, w, _ = img.shape
        trimmed = img[crop_px:h-crop_px, crop_px:w-crop_px]

        return trimmed

    def detect_pieces(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w, _ = img.shape

        lower_white = np.array([5, 50, 130])  # More relaxed on hue/saturation
        upper_white = np.array([50, 150, 255])   

        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 30])  # Tightened range for black
    

        # Create masks
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
        mask_black = cv2.inRange(hsv, lower_black, upper_black)

        # Grid dimensions
        square_size_x = w // 8
        square_size_y = h // 8
        board_matrix = np.zeros((8, 8), dtype=int)

        # Center region parameters (20% of the square)
        center_ratio = 0.2
        margin_x = int((1 - center_ratio) * square_size_x / 2)
        margin_y = int((1 - center_ratio) * square_size_y / 2)

        # Check each square
        for i in range(8):
            for j in range(8):
                x_start, y_start = j * square_size_x, i * square_size_y
                x_end, y_end = x_start + square_size_x, y_start + square_size_y

                # Focus on the center region of the square
                center_x_start = x_start + margin_x
                center_x_end = x_end - margin_x
                center_y_start = y_start + margin_y
                center_y_end = y_end - margin_y

                # Crop the center region
                square_white = mask_white[center_y_start:center_y_end, center_x_start:center_x_end]
                square_black = mask_black[center_y_start:center_y_end, center_x_start:center_x_end]

                # Total number of pixels in the center region
                total_pixels = square_white.size

                # Count non-zero (i.e., white/black) pixels
                white_pixels = np.count_nonzero(square_white)
                black_pixels = np.count_nonzero(square_black)

                # Detection based on percentage of filled area (>25%)
                white_ratio = white_pixels / total_pixels
                black_ratio = black_pixels / total_pixels

                if white_ratio > 0.25:
                    board_matrix[i, j] = 1  # White piece
                            
                elif black_ratio > 0.25:
                    board_matrix[i, j] = 1  # Black piece
                    
        #find the cooridnates of the pieces in the unwarped image
        inv_M = np.linalg.inv(M)
        crop_px = 55  # Same as used in manual_trim
        detected_pieces = []

        for i in range(8):
            for j in range(8):
                if board_matrix[i, j] != 0:
                    x_start = j * square_size_x + crop_px
                    y_start = i * square_size_y + crop_px
                    x_end = (j + 1) * square_size_x + crop_px
                    y_end = (i + 1) * square_size_y + crop_px

                    pts = np.array([[[x_start, y_start]], [[x_end, y_start]], [[x_end, y_end]], [[x_start, y_end]]], dtype=np.float32)
                    original_pts = cv2.perspectiveTransform(pts, inv_M).reshape(-1, 2)

                    xmin = int(np.min(original_pts[:, 0]))
                    xmax = int(np.max(original_pts[:, 0]))
                    ymin = int(np.min(original_pts[:, 1]))
                    ymax = int(np.max(original_pts[:, 1]))

                    detected_pieces.append({
                        "xmin": xmin,
                        "ymin": ymin,
                        "xmax": xmax,
                        "ymax": ymax
                    })


        return board_matrix,detected_pieces
    img = load_and_preprocess(image_path)
    reference = load_and_preprocess('images/G000_IMG062.jpg')
    img = match_luminosity(img,reference )
    corners = get_chessboard_corners(img)
    warped_board,M = warp_chessboard(img, corners)
    board_matrix,detected_pieces= detect_pieces(manual_trim(warped_board))
    h,w=cv2.imread(image_path).shape[:2]
    # Scale the coordinates back to the original image size
    for piece in detected_pieces:
        piece["xmin"] = int(piece["xmin"] * w / 800)
        piece["ymin"] = int(piece["ymin"] * h / 800)
        piece["xmax"] = int(piece["xmax"] * w / 800)
        piece["ymax"] = int(piece["ymax"] * h / 800)
    result={
        "image": image_path,
        "num_pieces": int(np.sum(board_matrix)),
        "board": board_matrix.tolist(),
        "detected_pieces": detected_pieces
        }
    return result



def main(input_json_path, output_json_path):
    image_files = read_input_json(input_json_path)
    results = []

    for image_path in image_files:
        print(f"Processing {image_path}")
        result = process_chess_image(image_path)
        results.append(result)
        print(result)

    write_output_json(output_json_path, results)

if __name__ == "__main__":
    input_path = "input.json"
    output_path = "output.json"
    main(input_path, output_path)