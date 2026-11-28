# Chess Position Recognition from Photos: Technical Report

This work started as a group submission (three students) for the Computer Vision course at the University of Porto, based on the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset, and was continued afterwards: the classical pipeline was evaluated against the ground truth, the digital twin was extended, a learned board-corner detector was added, and the code was cleaned up.

The goal is to recover the state of a chess game from a photograph. The work has five parts that build on each other:

| Part | Question | Method |
|---|---|---|
| 1. Classical pipeline | Where is the board, and which squares are occupied? | OpenCV: color masks, Hough lines, homography |
| 2. Piece counting | How many pieces are on the board? | ResNet50 transfer learning |
| 3. Piece detection | Which pieces (type and color) are where in the photo? | YOLOv8 |
| 4. Board corners and digital twin | Which square does each piece stand on, and what is the position? | YOLOv8-pose for the corners, homography, orientation recovery, FEN |
| 5. Vision transformers | How do large pretrained transformers compare on the same counting task? | DINOv2 features with a small head, OWLv2 zero-shot |

## Results at a glance

| Part | Measure | Result | Status |
|---|---|---|---|
| 1 | Occupied-square precision / recall / F1 (50-photo sample) | 87.3 % / 89.9 % / 88.6 % | measured |
| 1 | Board found, playing-area corner error | 50 of 50 photos, mean 0.77 % of the image diagonal | measured |
| 2 | Piece-count error, best model (regression, full fine-tuning), test split | MAE 0.99, 35 % exact counts | measured |
| 3 | Detection on the test split (YOLOv8n, 10 epochs) | mAP@50 0.983, precision 0.957, recall 0.946 | measured |
| 4 | Board accuracy, classical corners without orientation handling | 61.5 % strict | measured |
| 4 | Same, best of the four rotations (diagnostic) | about 97 % | reported in the course submission, not re-measured |
| 4 | Learned corner detector; extended twin (orientation recovery, plausibility limits, learned corners) | corner error, orientation accuracy, board accuracy | implemented, **not yet run on the dataset** |
| 5 | Counting with vision transformers (frozen DINOv2 + head, zero-shot OWLv2) against the ResNet and YOLO, same test photos | piece-count error | implemented, **not yet run on the dataset** |

"Measured" means the number was produced by the code in this repository or by the course submission's notebooks, as described in the sections below. The last row is explicit about what is still open: the notebooks that train and evaluate the corner detector and the extended twin print their tables when they are run (training needs a GPU, see the README), and those numbers will be added here.

---

## 1. Classical computer vision pipeline

**Goal:** find the chessboard and the occupied squares without any learning, and output a bounding box for every piece.

![Sample ChessReD image](figures/chessred_sample.png)

**Pipeline** (`01_classical_cv/chess_cv.py`, walked through step by step in `classical_pipeline.ipynb`):

![Classical pipeline](figures/classical_pipeline.png)

1. **Luminosity matching.** Some photos are much brighter than others. In the LAB color space, the L channel of each image is shifted and scaled to the mean and standard deviation of a reference image (stored as constants in the code).
2. **White thresholding.** An HSV range keeps only near-white pixels, which makes the white board border stand out. Occasionally very bright spots on the table survive the threshold and corrupt the result.
3. **Edges and lines.** Canny edge detection followed by a probabilistic Hough transform on the thresholded image. According to the original course report this works much better than running it on the photo itself.
4. **Corners.** All pairwise line intersections are computed. The convex hull of the points inside the image is simplified with `cv2.approxPolyDP`, with growing tolerance until exactly four corners remain.
5. **Rectification.** The homography from the four corners to an 800×800 square gives a top-down view. The boards in the photos have the same margin, so a fixed 55 px border is trimmed, leaving a 690×690 area that is split into 8×8 squares.
6. **Occupancy.** For each square only the central region (20 % of the square's side) is examined, which makes the test robust to neighboring pieces leaning into the square. A square counts as occupied if more than 25 % of that region matches the HSV range for white pieces or for black pieces.
7. **Bounding boxes.** Each occupied square is mapped back through the inverse homography and scaled to the original photo size. The command-line tool writes the piece count, the 8×8 occupancy matrix and the boxes to a JSON file.

**Results.** The pipeline is fast (about 0.05 s per photo) and needs no training data. It was evaluated on a sample of 50 ChessReD photos (30 from the dataset's training split, 10 each from validation and test). Nothing is learned, but the thresholds were tuned by hand on photos like these, so the sample is not a clean held-out set.

| Measure | Result |
|---|---|
| Board found | 50 of 50 photos |
| Occupied squares: precision / recall / F1 | 87.3 % / 89.9 % / 88.6 % |
| Piece-count error | mean 1.82, median 1 |
| Playing-area corners vs. annotated corners | mean 0.77 %, median 0.63 %, max 5.04 % of the image diagonal; 48 of 50 under 2 % |

Occupancy is compared with the ground truth in the best of the four board rotations, because the pipeline's orientation is arbitrary. The numbers are for OpenCV 4.11 and 5.1; OpenCV 4.10 gives recall 90.2 % and F1 88.7 % (mean count error 1.78), because a box or two differ between versions. Visible errors are boxes on empty squares, mostly near the border of the board, and occasional missed pieces.

A one-off check (the script is not part of the repository) tuned the occupancy thresholds (the brightness limit for black pieces, the saturation limit for white pieces and the occupancy ratio) on the 30 training-split photos and scored the other 20: the held-out F1 did not improve (0.904 with the original values, 0.901 with the best tuned ones). The remaining errors are therefore not a matter of better threshold values.

**Limitations.** The color thresholds were tuned by hand, the pipeline outputs occupancy rather than piece type or color, and the order of its corners follows the photo, not the board, so its orientation is arbitrary.

---

## 2. Piece counting with ResNet50

**Task.** Predict the number of pieces (1 to 32) on the board from a single photo, formulated in two ways:

- **Regression:** one output, mean squared error, prediction rounded to an integer for the accuracy.
- **Classification:** 32 classes, cross-entropy with label smoothing 0.1.

**Setup** (`02_resnet_counting/resnet_counting.ipynb`):

- Data: the official train, validation and test split of the 2k subset (1442, 330 and 306 photos). The label of a photo is the number of occupied squares, taken from the annotations.
- ImageNet-pretrained ResNet50. Photos are resized to 256×256, center-cropped to 224×224 and normalized.
- Regression head: 2048 → 512 → 1 with ReLU and 50 % dropout. Classification head: 2048 → 256 → 32 with ReLU and 50 % dropout.
- AdamW (weight decay 0.01), batch size 64, 30 epochs; the checkpoint with the best validation metric is kept.
- Two training schedules per formulation: **freeze** (the first 7 epochs train only the new head at lr 1e-3, then the whole network at lr 1e-4) and **no freeze** (the whole network is trainable from the first epoch at lr 1e-4). All four variants are entries of one configuration in the notebook.
- Smaller backbones such as ResNet18 were tried in the course project and performed worse in every metric, so they are not documented further.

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

- Fine-tuning the whole network from the start clearly beats a head-only warm-up, in both formulations.
- Regression is best, with a mean error of about one piece. A likely reason is that classification treats "12 pieces" and "13 pieces" as unrelated labels, while regression can exploit that nearby counts are similar.
- Exact-count accuracy (35 %) looks low, but the MAE shows that predictions are on average only about one piece off.
- `02_resnet_counting/predict.py` is the inference script; it defaults to the best model (regression, no freeze).
- The ResNet's counting error and the classical pipeline's count error (part 1) were measured on different images, so they are not directly comparable.

---

## 3. Piece detection with YOLOv8

**Setup** (`03_yolo_pipeline/01_train_piece_detector.ipynb`; the numbers below are from the course submission, which used YOLOv8n):

- The dataset's annotations are converted to the YOLO format (images, label files, `data.yaml`), and the official train, validation and test split of the 2k subset is used.
- The photos are high resolution, which makes training slow, so they are resized to 512×512.
- A pretrained `yolov8n` was fine-tuned for 10 epochs with batch size 16. According to the course report, the metrics did not improve in the last two epochs.
- There are 12 classes: 6 piece types in 2 colors.

**Test-set results**

| Metric | Value |
|---|---|
| mAP@50 | 0.983 |
| Mean precision | 0.957 |
| Mean recall | 0.946 |

Among the six black-piece classes, AP@50 is at least 0.968. The black queen is the weakest (precision 0.893, recall 0.885).

![YOLO predictions on test images](figures/yolo_predictions_1.png)

The notebook is configured for a larger model (`yolov8s`, 15 epochs, early stopping), keeps the best epoch instead of the last, and additionally reports mAP@50-95, a per-class table and a confusion matrix. These extended runs have not been performed yet.

---

## 4. Board corners and the digital twin

**Goal:** turn a photo into an 8×8 matrix of piece labels (and a FEN string), and render it as a clean digital board that can be compared square by square with the ground truth.

### 4.1 Board-corner detector

The ChessReD annotations contain the four corners of the 8×8 playing area for the 2078 images of the 2k subset. Their names follow the **chess board, not the photo**: in every case we could check (every image with a piece on a corner square, 2,734 cases) `bottom_left` is a1, `bottom_right` is h1, `top_right` is h8 and `top_left` is a8. In the photos, `top_left` is the upper-left point in only about a quarter of the images, so the board is turned in the others.

A model that predicts the corners in this fixed order therefore also gives the board orientation. `02_train_board_corner_detector.ipynb` trains a YOLOv8-pose model with one class (the board) and four keypoints (a8, h8, h1, a1) on the official split (1442 training, 330 validation, 306 test images). Horizontal flips and mosaic are switched off, because mirroring a board turns a1 into h1. The notebook reports the corner error as a percentage of the image diagonal, and how often the corner order (the orientation) is right.

An earlier attempt in the course project, a CNN that regressed the corners, got close but was never exact enough. Whether the pose model is precise enough is part of what the notebook measures.

### 4.2 Digital twin pipeline (`03_digital_twin.ipynb`)

![Digital twin input](figures/digital_twin_input.png)

1. **Find the board.** The learned corners are used when their weights exist; the classical finder from part 1 is the fallback, and the two are compared against the annotated corners. If no board is found, the image counts as a failure instead of stopping the run.
2. **Rectify.** The corners define a homography to a top-down view. With the learned corners the board is already in chess orientation (a8 top-left).
3. **Detect pieces** with the YOLO model of part 3, on the photo itself. The model is loaded once.
4. **Assign squares.** Each box is reduced to one point, its base (horizontal center, near the bottom of the box), which is the part that really lies on the board plane, so the homography maps it correctly. The point is mapped into the rectified board, and the most confident detection wins when several land on one square. The base height and the confidence threshold are tuned on the validation split only.
5. **Recover the orientation** (for the classical corners, whose order follows the photo): the checkerboard parity of the rectified board (the dark squares are those with row + column odd when a1 is dark; a quarter turn flips this) rules out two rotations, and the side on which White's pieces stand decides between the other two. If the pattern is unreadable, the piece clue alone decides. With the learned corners this step is a cross-check.
6. **Check plausibility.** At most one king, 8 pawns and 16 pieces per side; extras with the lowest confidence are removed. The position is exported as a FEN string and validated with `python-chess`.
7. **Render and evaluate.** The twin is drawn with Unicode chess glyphs, with wrong squares tinted red next to the ground truth.

**Evaluation.** Square accuracy is the share of the 64 squares whose content matches the ground truth (empty squares count). It is reported in two ways: **strict** (the orientation must match) and **rotation-invariant** (the best of the four rotations of the prediction, a diagnostic). The notebook also reports accuracy on occupied squares only, the share of exactly correct boards, and the number of board failures. An ablation compares the classical corners without orientation handling, plus the orientation heuristic, plus plausibility limits, the learned corners (the final pipeline), and an oracle that picks the best rotation using the ground truth (an upper bound, not a method).

**Results.**

| Variant | Square accuracy |
|---|---|
| Classical corners, no orientation handling, YOLOv8n (course submission) | 61.5 % strict |
| Same predictions, best of the four rotations (diagnostic) | about 97 % (reported in the course submission, not re-measured*) |
| Orientation heuristic, plausibility limits, learned corners | not yet measured |

\*The code that produced the 97 % figure compared only the unrotated board. The evaluation in the notebook now computes strict and rotation-invariant accuracy in one run, so the figure can be confirmed by running it.

The gap between 61.5 % and about 97 % suggests that detection and square assignment are accurate and that the weak point is board orientation: the corner order of the classical finder follows the photo, so the board is often rotated by a multiple of 90° relative to the ground truth.

---

## 5. Comparison with vision transformers

**Goal.** See how large pretrained vision transformers compare with the models above on one task all of them can do: counting the pieces on the board from a photo. `04_foundation_models/01_counting.ipynb` runs all methods on the same test photos (the 306 test photos of the 2k subset), with the label and the metrics of part 2 (MSE, MAE, exact-count accuracy, macro recall and precision), plus a baseline that always predicts the training mean. Settings (the confidence thresholds of the detectors, the epoch of the heads) are chosen on the validation photos, and the test photos are used once.

| Method | What it is | Supervision on this dataset |
|---|---|---|
| ResNet50 (part 2) | Convolutional network, all layers fine-tuned | piece counts |
| DINOv2 + head | Self-supervised vision transformer, frozen; a linear layer or a small network (one hidden layer of 512 units) is trained on its features, as regression or as 32-class classification | piece counts |
| YOLOv8 (part 3) | Detector; the detections above a confidence threshold are counted | a box per piece |
| OWLv2 | Open-vocabulary detector based on a vision transformer, zero-shot with the prompt "a chess piece"; the boxes above a score threshold after non-maximum suppression are counted | none |

DINOv2 features are the class token joined with the mean of the patch tokens of the photo resized to 224×224 (no cropping), cached on Drive. The model size (small, base, large) and the input size are settings of the notebook.

**What the comparison can and cannot say.** The methods do not get the same help. YOLO is trained with a box for every piece, far more than a single count per photo, so it is the reference and not a fair opponent. DINOv2 with a frozen backbone shows how much of the counting task is already contained in a general-purpose representation: if it comes close to the fine-tuned ResNet, dataset-specific fine-tuning adds little. OWLv2 shows what a vision-transformer detector does on chess photos without any training on them. Counting is only one task; the comparison does not cover the quality of the boxes or the recognition of piece types.

**Status.** The notebook is implemented. Its data handling, head training, threshold selection and tables were run with stand-in models, not with the real DINOv2, OWLv2, YOLO weights and the dataset, so there are no results yet. The table of the real run (with the model and input size used) will be added here.

## 6. Reproducibility notes

- **OpenCV versions.** Results of the classical pipeline differ slightly between OpenCV versions (see part 1). Compare numbers within one version. Both OpenCV 4 and 5 are supported.
- **ResNet training schedules.** The reported numbers come from the course project's runs. Its saved notebook contained only the no-freeze runs, and its classification run used a learning rate of 1e-3 for the whole network where the course report states 1e-4. The notebook in this repository now contains all four variants as configurable runs, with the settings stated in the course report as defaults (7 frozen epochs, learning rate 1e-3 for the head and 1e-4 for the whole network), so a re-run may differ slightly from the reported table.
- **The 97 % figure** in part 4 is explained there.
- **Data.** The photos and annotations are not part of the repository. The figures in `docs/figures/` show a few dataset photos with the pipeline's output.

## 7. Limitations and next steps

- The classical board finder can fail on difficult photos, and its thresholds are tuned by hand for this board and these lighting conditions. The learned corner detector is meant to replace it; its accuracy is still to be measured.
- The YOLO result comes from a short 10-epoch run of the smallest model, and the ResNet baseline uses no data augmentation.
- The counting comparison in part 5 uses piece counts only. Vision transformers could also be compared for the quality of the boxes and for recognizing piece types, and a fine-tuned transformer (for example DINOv2 with low-rank adapters) could replace the frozen one.
- Possible extensions: a second stage that classifies each rectified square to fix confused piece types, and a larger corner model trained on all photos if more corner annotations become available.
