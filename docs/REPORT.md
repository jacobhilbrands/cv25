# Chess Position Recognition from Photos: Technical Report

*Group project for a university computer vision course (three students), based on the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset.*

## Overview

The goal is to recover the state of a chess game from a photograph. The work was split into three assignments that build on each other:

| Assignment | Question | Method | Headline result |
|---|---|---|---|
| 1 | Where is the board, and which squares are occupied? | Classical CV (OpenCV) | Occupied squares: precision 87 %, recall 90 % (50-photo sample) |
| 2 | How many pieces are on the board? | ResNet50 transfer learning | MAE 0.99, 35 % exact-count accuracy |
| 3.1 | Which pieces are where in the image? | YOLOv8 object detection | mAP@50 0.983 (YOLOv8n, first version) |
| 3.2 | What is the position as an 8×8 board? | Detection + homography + orientation recovery ("digital twin") | 61.5 % strict in the first version; improved pipeline described in section 4.2 |

All code is in this repository: [`01_classical_cv/`](../01_classical_cv), [`02_resnet_baseline/`](../02_resnet_baseline) and [`03_yolo_detection/`](../03_yolo_detection).

---

## 1. Classical computer vision pipeline

**Goal:** detect the chessboard and the occupied squares without any learning, and output a bounding box for every piece.

![Sample ChessReD image](figures/chessred_sample.png)

**Pipeline** (`01_classical_cv/chess_cv.py`, walked through step by step in `classical_pipeline.ipynb`):

1. **Luminosity matching.** Some photos are much brighter than others. In the LAB color space, the L channel of each image is shifted and scaled to the mean and standard deviation of a reference image (stored as constants in the code).
2. **White thresholding.** An HSV range keeps only near-white pixels. This makes the white board border stand out. Occasionally very bright spots on the table survive the threshold and corrupt the result.
3. **Edges and lines.** Canny edge detection followed by a probabilistic Hough transform on the thresholded image. According to the original report, this works much better than running it on the original photo.
4. **Corners.** All pairwise line intersections are computed. The convex hull of the points inside the image is simplified with `cv2.approxPolyDP` to a quadrilateral, which gives the four board corners.
5. **Rectification.** The homography from the four corners to an 800×800 square produces a top-down view. The boards in the photos have the same margin, so a fixed 55 px border is trimmed, leaving a 690×690 board that is split into 8×8 squares.
6. **Occupancy.** For each square only the central region (20 % of the square's side) is examined, which makes the test robust to neighboring pieces leaning into the square. A square counts as occupied if more than 25 % of that region matches the HSV range for white pieces or for black pieces.
7. **Bounding boxes.** For each occupied square the corners are mapped back through the inverse homography and scaled to the original image size. The script writes the piece count, the 8×8 occupancy matrix and the boxes to a JSON file.

**Result.** The pipeline is fast (about 0.05 s per photo) and needs no training data. It was evaluated on a sample of 50 ChessReD photos (30 from the dataset's training split, 10 each from validation and test; nothing is learned, but the thresholds were tuned by hand on photos like these, so the sample is not a clean held-out set):

| Measure | Result |
|---|---|
| Board found | 50 of 50 photos |
| Occupied squares: precision / recall / F1 | 87.3 % / 89.9 % / 88.6 % |
| Piece-count error | mean 1.82, median 1 |
| Playing-area corners vs. annotated corners | mean 0.77 %, median 0.63 %, max 5.04 % of the image diagonal; 48 of 50 under 2 % |

Occupancy is compared with the ground truth in the best of the four board rotations, because the pipeline's orientation is arbitrary. The original submission did not score this assignment against the ground truth; the scores above come from the evaluation cells in `classical_pipeline.ipynb`. The numbers are for OpenCV 4.11 and 5.1; OpenCV 4.10 gives recall 90.2 % and F1 88.7 % (mean count error 1.78), because a box or two differ between versions. Visible errors are boxes on empty squares, mostly near the border of the board, and occasional missed pieces.

A one-off check (the script is not part of the repository) tuned the occupancy thresholds (the brightness limit for black pieces, the saturation limit for white pieces and the occupancy ratio) on the 30 training-split photos and scored the other 20: the held-out F1 did not improve (0.904 with the original values, 0.901 with the best tuned ones). The remaining errors are therefore not a matter of better threshold values.

**Limitations.** The color thresholds were tuned by hand, the pipeline outputs occupancy rather than piece type, and the order of the detected corners depends on how the photo was taken. The last point causes the orientation problem in section 4.

---

## 2. Piece counting with ResNet50

**Task.** Predict the number of pieces (1 to 32) on the board from a single image, formulated in two ways:

- **Regression:** one output, mean squared error, prediction rounded to an integer.
- **Classification:** 32 classes, cross-entropy with label smoothing 0.1.

**Setup** (`02_resnet_baseline/resnet_baseline.ipynb`):

- ImageNet-pretrained ResNet50. Images are resized to 256×256, center-cropped to 224×224 and normalized.
- Regression head: 2048 → 512 → 1 with ReLU and 50 % dropout. Classification head: 2048 → 256 → 32 with ReLU and 50 % dropout.
- AdamW (weight decay 0.01), batch size 64, 30 epochs, the checkpoint with the best validation metric is kept.
- Reproducibility note: the saved notebook contains only the no-freeze runs. The freeze schedule above follows the original report, whose code is not preserved, and the saved classification run uses a learning rate of 1e-3 in its fine-tuning phase where the original report states 1e-4.
- Two training schedules per formulation:
  - **Freeze:** the first 7 epochs train only the new head (lr 1e-3), then the whole network is fine-tuned (lr 1e-4).
  - **No freeze:** the whole network is trainable from epoch 1.
- Smaller backbones such as ResNet18 were tried and performed worse in every metric, so they were not documented further.

**Test-set results**

| Model | MSE | MAE | Accuracy | Macro recall | Macro precision |
|---|---|---|---|---|---|
| Regression, freeze | 4.208 | 1.621 | 0.209 | 0.238 | 0.246 |
| **Regression, no freeze** | **1.705** | **0.986** | **0.350** | **0.347** | **0.316** |
| Classification, freeze | 16.722 | 2.729 | 0.304 | 0.141 | 0.128 |
| Classification, no freeze | 5.712 | 1.699 | 0.320 | 0.190 | 0.161 |

![Regression training curves](figures/resnet_regression_curves.png)
![Classification training curves](figures/resnet_classification_curves.png)

**Findings.**

- Fine-tuning the whole network from the start clearly beats a head-only warm-up, in both formulations. For this dataset, freezing the backbone gives little benefit.
- Regression is best. Its mean error is about one piece. A likely reason is that classification treats "12 pieces" and "13 pieces" as unrelated labels, while regression can exploit that nearby counts are similar.
- Exact-count accuracy (35 %) looks low, but the MAE of about one piece shows that predictions are on average only about one piece off.
- `02_resnet_baseline/predict.py` is the inference script. It defaults to the best model (regression, no freeze).

---

## 3. Piece detection with YOLOv8

**Setup** (`03_yolo_detection/01_train_detector.ipynb`; the numbers below are from the first version with YOLOv8n):

- The dataset's annotations are converted to the YOLO format (images, label files, `data.yaml`) and the official train/validation/test split is used.
- The photos are high resolution, which makes training slow, so images are resized to 512×512.
- A pretrained `yolov8n` is fine-tuned for 10 epochs with batch size 16. According to the original report the metrics did not improve in the last two epochs, so training was stopped there.
- There are 12 classes: 6 piece types in 2 colors.

**Test-set results**

| Metric | Value |
|---|---|
| mAP@50 | 0.983 |
| Mean precision | 0.957 |
| Mean recall | 0.946 |

Among the six black-piece classes, AP@50 is at least 0.968. The black queen is the weakest (precision 0.893, recall 0.885).

![YOLO predictions on test images](figures/yolo_predictions_1.png)

---

## 4. Digital twin

**Goal:** turn an image into an 8×8 matrix of piece labels and render it as a clean digital board.

### 4.1 First version (as submitted)

**Approaches that did not work**

1. *A CNN that predicts the 8×8 matrix directly.* It overfit from the first epoch. The dataset is too small for this formulation.
2. *A CNN that regresses the four board corners.* It got close but was never exact, and the later steps need exact corners.

**Final approach**

1. Find the board corners and homography with the classical pipeline from section 1, with the corners ordered by their position in the image (top-left, top-right, bottom-right, bottom-left). This ordering follows the image, not the board's a1 to h8 axes, which is the source of the orientation problem below.
2. Detect pieces with the fine-tuned YOLO model.
3. Reduce each box to one point, the center of the **bottom third** of the box. This is where the piece touches the board, so it is meant to avoid assigning tall pieces to the square behind them.
4. Map that point through the homography, remove the 55 px margin, and take the square it falls into.
5. Render the board from piece icons.

![Digital twin input](figures/digital_twin_input.png)

**Evaluation.** Accuracy is the share of the 64 squares per image whose label matches the ground truth (empty squares count too). There are two variants:

- **Strict:** the predicted board must have the same orientation as the ground truth.
- **Rotation-invariant:** the best of the four 90° rotations of the prediction is used.

| Evaluation | Accuracy |
|---|---|
| Strict | 61.5 % |
| Rotation-invariant | about 97 %* |

\*The 97 % figure comes from the original submission. The notebook has since been corrected so that it computes both variants in one run (the earlier version of `best_rotation_accuracy` only compared the unrotated board), and the number should be re-confirmed by re-running the evaluation cell.

**Discussion.** The gap between the two numbers suggests that detection and square assignment are accurate and that the weak point is **board orientation** (the rotation-invariant figure was not re-measured). The corner order from the classical pipeline depends on how the photo is taken, so the board is often rotated by 90° relative to the ground truth. A reliable orientation step would lift the strict accuracy towards the rotation-invariant value.

### 4.2 Improved pipeline (`03_yolo_detection/03_digital_twin.ipynb`)

The discussion above points at one cause: the board is often rotated. The notebook was rebuilt around that finding, and it adds other fixes found while reviewing the code:

| Change | Why |
|---|---|
| **Learned board corners** | A YOLOv8-pose model (`02_train_corner_detector.ipynb`) predicts the four corners of the playing area, trained on the 2078 annotated images of the 2k subset. The annotation names follow the chess board, not the photo: the corner `bottom_left` is always a1, `bottom_right` is h1, `top_right` is h8 and `top_left` is a8 (checked on every image where a piece stands on a corner square, 2,734 cases without an exception; `top_left` is the upper-left point of the photo in only about a quarter of the images, so the board is turned in the others). Predicting the corners in this order therefore also fixes the board orientation. The classical finder remains as a fallback and as a baseline; both are compared with the annotated corners. |
| **Orientation recovery** | The corner order follows the image, not the board. Two training-free clues pick the rotation: (1) the checkerboard parity of the rectified board (the dark squares are those with row + column odd when a1 is dark; a quarter turn flips this), which rules out two rotations, and (2) the side on which White's pieces stand, which decides between the other two. If the pattern is unreadable, the piece clue alone decides. |
| **Most confident piece per square** | Previously the last detection written to a square silently overwrote earlier ones. |
| **Plausibility limits and FEN** | At most one king, 8 pawns and 16 pieces per side; extras with the lowest confidence are removed. The position is exported as FEN and validated with `python-chess`. |
| **Tuned base point and threshold** | The base-point height inside the box and the confidence threshold are chosen on the validation split, never on the test split. |
| **Robustness** | If no board is found the image is counted as a failure instead of crashing the run, and the failure rate is reported. The detector is loaded once instead of once per image. |
| **Evaluation** | Besides square accuracy: accuracy on occupied squares and the share of fully correct boards. An ablation compares the original behavior, plus orientation, plus plausibility limits, and an oracle that picks the best rotation with the ground truth (an upper bound, not a method). |

The orientation heuristic below is used for the classical corners and as a cross-check of the corner model. The logic was checked on synthetic photos of a board seen from different angles in all four rotations (12 of 12 recovered, including the case where only the piece colors decide). Those tests use clean, idealized images, so they only show that the logic is correct, not how well it works on real photos.

**Results.** The measured corner errors and the ablation on the real test split are produced by running the notebooks on Colab (it prints the table and saves it to `twin_results.json`). The numbers of the first version above (61.5 % strict) remain the verified baseline until then.

---

## 5. Conclusions and next steps

- The learned models give more than the classical pipeline: YOLO recognizes piece type and color, which occupancy alone cannot. On counting, the ResNet regression (MAE 0.99 on the test split) and the classical pipeline (mean error 1.82 on a 50-photo sample) were not measured on the same images, so they are not directly comparable.
- Fine-tuning the full network beats a frozen-backbone warm-up for counting.
- Orientation was the main weakness of the first digital twin. The rebuilt notebook recovers it from the checkerboard pattern and the piece colors; the ablation on the test split quantifies the gain.
- Further improvements: data augmentation for the ResNet baseline, longer YOLO training with a larger model, and measuring the learned corner detector, which is prepared but not yet trained.
