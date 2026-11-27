# Chess Position Recognition from Photos: Technical Report

*Group project for a university computer vision course (three students), based on the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset.*

## Overview

The goal is to recover the state of a chess game from a photograph. The work was split into three assignments that build on each other:

| Assignment | Question | Method | Headline result |
|---|---|---|---|
| 1 | Where is the board, and which squares are occupied? | Classical CV (OpenCV) | Works on many photos; sensitive to lighting |
| 2 | How many pieces are on the board? | ResNet50 transfer learning | MAE 0.99, 35 % exact-count accuracy |
| 3.1 | Which pieces are where in the image? | YOLOv8n object detection | mAP@50 0.983 |
| 3.2 | What is the position as an 8×8 board? | Detection + homography ("digital twin") | 61.5 % strict square accuracy |

All code is in this repository: [`01_classical_cv/`](../01_classical_cv), [`02_resnet_baseline/`](../02_resnet_baseline) and [`03_yolo_detection/`](../03_yolo_detection).

---

## 1. Classical computer vision pipeline

**Goal:** detect the chessboard and the occupied squares without any learning, and output a bounding box for every piece.

![Sample ChessReD image](figures/chessred_sample.png)

**Pipeline** (`01_classical_cv/script.py`):

1. **Luminosity matching.** Some photos are much brighter than others. In the LAB color space, the L channel of each image is shifted and scaled to the mean and standard deviation of a reference image (stored as constants in the code).
2. **White thresholding.** An HSV range keeps only near-white pixels. This makes the white board border stand out. Occasionally very bright spots on the table survive the threshold and corrupt the result.
3. **Edges and lines.** Canny edge detection followed by a probabilistic Hough transform on the thresholded image. This works much better than running it on the original photo.
4. **Corners.** All pairwise line intersections are computed. The convex hull of the points inside the image is simplified with `cv2.approxPolyDP` to a quadrilateral, which gives the four board corners.
5. **Rectification.** The homography from the four corners to an 800×800 square produces a top-down view. All boards in the dataset have the same margin, so a fixed 55 px border is trimmed, leaving a 690×690 board that is split into 8×8 squares.
6. **Occupancy.** For each square only the central region (20 % of the square's side) is examined, which makes the test robust to neighboring pieces leaning into the square. A square counts as occupied if more than 25 % of that region matches the HSV range for white pieces or for black pieces.
7. **Bounding boxes.** For each occupied square the corners are mapped back through the inverse homography and scaled to the original image size. The script writes the piece count, the 8×8 occupancy matrix and the boxes to a JSON file.

**Result.** The pipeline finds the board and pieces in many scenarios. It is sensitive to lighting and to non-standard setups. No quantitative metric was computed for this assignment.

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
- Regression is best. Its mean error is about one piece. Classification treats "12 pieces" and "13 pieces" as unrelated labels, while regression exploits that nearby counts are similar.
- Exact-count accuracy (35 %) looks low, but the MAE of about one piece shows that most predictions are close.
- `02_resnet_baseline/predict.py` is the inference script. It defaults to the best model (regression, no freeze).

---

## 3. Piece detection with YOLOv8

**Setup** (`03_yolo_detection/yolo_detection.ipynb`):

- The dataset's annotations are converted to the YOLO format (images, label files, `data.yaml`) and the official train/validation/test split is used.
- The photos are high resolution, which makes training slow, so images are resized to 512×512.
- A pretrained `yolov8n` is fine-tuned for 10 epochs with batch size 16. The metrics did not improve in the last two epochs, so longer training was not needed.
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

**Approaches that did not work**

1. *A CNN that predicts the 8×8 matrix directly.* It overfit from the first epoch. The dataset is too small for this formulation.
2. *A CNN that regresses the four board corners.* It got close but was never exact, and the later steps need exact corners.

**Final approach**

1. Find the board corners and homography with the classical pipeline from section 1, with the corners ordered by their position in the image (top-left, top-right, bottom-right, bottom-left). This ordering follows the image, not the board's a1 to h8 axes, which is the source of the orientation problem below.
2. Detect pieces with the fine-tuned YOLO model.
3. Reduce each box to one point, the center of the **bottom third** of the box. This is where the piece touches the board, so it avoids assigning tall pieces to the square behind them.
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

**Discussion.** The gap between the two numbers shows that detection and square assignment are accurate, and that the weak point is **board orientation**. The corner order from the classical pipeline depends on how the photo is taken, so the board is often rotated by 90° relative to the ground truth. A reliable orientation step would lift the strict accuracy towards the rotation-invariant value.

---

## 5. Conclusions and next steps

- Transfer learning and detection clearly outperform the hand-built pipeline wherever the task is well defined (counting and detecting pieces).
- Fine-tuning the full network beats a frozen-backbone warm-up for counting.
- Orientation is the main open problem for the digital twin. Possible fixes are using the color pattern of the corner squares (the a1 and h8 squares are dark), the arrangement of the pieces (kings and queens by color), or a learned orientation classifier.
- Further improvements: data augmentation for the ResNet baseline, longer YOLO training with a larger model, and replacing the hand-tuned thresholds in the corner detection with a learned detector.
