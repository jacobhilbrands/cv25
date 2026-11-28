# Chess Position Recognition from Photos: Technical Report

This work started as a group submission (three students) for the Computer Vision course at the University of Porto, based on the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset, and was continued afterwards: the classical pipeline was evaluated against the ground truth, the digital twin was extended, a learned board-corner detector and a comparison with vision transformers were added, and all methods were put into one evaluation framework.

## 1. The problem: four nested tasks

The goal is to recover the state of a chess game from a photograph. It splits into four tasks that contain each other:

| Task | Result | Measure |
|---|---|---|
| **1. Board** | the four corners of the 8×8 playing area | corner error as a percentage of the image diagonal |
| **2. Occupancy** | which of the 64 squares hold a piece (no type, no color) | precision, recall and F1 of the occupied squares |
| **3. Count** | how many pieces are on the board | mean absolute error (MAE), MSE, exact-count accuracy |
| **4. Digital twin** | type and color of the piece on every square | accuracy per square, on occupied squares, share of exactly right boards |

A digital twin (Task 4) also answers Tasks 2 and 3, because occupancy is "not empty" and the count is the number of occupied squares, and it needs the board of Task 1. Every method is therefore evaluated for every task it can answer, directly or derived from its twin.

**Evaluation protocol.**
- Data: the official split of the 2k subset of ChessReD (1442 training, 330 validation and 306 test photos). The annotations hold a box and a square for every piece and the four corners of the playing area. Settings (confidence thresholds, the epoch of a head) are chosen on the validation photos, and the test photos are used once.
- Methods that do not know the board orientation (the classical pipeline, zero-shot detectors) are compared for Tasks 2 and 4 by the best of the four rotations of their board; methods with an orientation are also reported strictly.
- Every method notebook writes its numbers into `results/` in one format (`common/evaluation.py`), and `05_comparison/comparison.ipynb` builds one table per task from those files.
- Each result carries a status: **measured** (produced by the code in this repository), **reported** (taken from the course report, not re-measured) or **not yet run**. The tables below use the same labels.

## 2. Methods

| Method (folder) | Tasks answered |
|---|---|
| Classical computer vision (`01_classical_cv`) | 1, 2, and 3 (count = occupied squares) |
| ResNet50 counting (`02_resnet_counting`) | 3 |
| YOLOv8 piece detector, board-corner detector and digital twin (`03_yolo_pipeline`) | 1 (corners), 4, and 2 and 3 derived from the twin |
| Vision transformers (`04_foundation_models`) | 3 (DINOv2 features, zero-shot OWLv2); the twin is a planned extension |

### 2.1 Classical computer vision (Tasks 1 to 3)

Finds the board and the occupied squares without any learning (`01_classical_cv/chess_cv.py`, explained step by step in `classical_pipeline.ipynb`).

![Sample ChessReD image](figures/chessred_sample.png)

![Classical pipeline](figures/classical_pipeline.png)

1. **Luminosity matching.** Some photos are much brighter than others. In the LAB color space, the L channel of each image is shifted and scaled to the mean and standard deviation of a reference image (stored as constants in the code).
2. **White thresholding.** An HSV range keeps only near-white pixels, which makes the white board border stand out. Occasionally very bright spots on the table survive the threshold and corrupt the result.
3. **Edges and lines.** Canny edge detection followed by a probabilistic Hough transform on the thresholded image. According to the original course report this works much better than running it on the photo itself.
4. **Corners (Task 1).** All pairwise line intersections are computed. The convex hull of the points inside the image is simplified with `cv2.approxPolyDP`, with growing tolerance until exactly four corners remain.
5. **Rectification.** The homography from the four corners to an 800×800 square gives a top-down view. The boards in the photos have the same margin, so a fixed 55 px border is trimmed, leaving a 690×690 area that is split into 8×8 squares.
6. **Occupancy (Task 2).** For each square only the central region (20 % of the square's side) is examined, which makes the test robust to neighboring pieces leaning into the square. A square counts as occupied if more than 25 % of that region matches the HSV range for white pieces or for black pieces. The count (Task 3) is the number of occupied squares.
7. **Bounding boxes.** Each occupied square is mapped back through the inverse homography and scaled to the original photo size. The command-line tool writes the piece count, the 8×8 occupancy matrix and the boxes to a JSON file.

The pipeline is fast (about 0.05 s per photo) and needs no training data. Its limitations: the color thresholds were tuned by hand, it outputs occupancy rather than piece type or color, and the order of its corners follows the photo, not the board, so its orientation is arbitrary.

### 2.2 ResNet50 counting (Task 3)

Predicts the number of pieces (1 to 32) from a single photo (`02_resnet_counting/resnet_counting.ipynb`), formulated in two ways: **regression** (one output, mean squared error, rounded to an integer for the accuracy) and **classification** (32 classes, cross-entropy with label smoothing 0.1).

- Data: the official split of the 2k subset. The label of a photo is the number of occupied squares, taken from the annotations.
- ImageNet-pretrained ResNet50. Photos are resized to 256×256, center-cropped to 224×224 and normalized.
- Regression head: 2048 → 512 → 1 with ReLU and 50 % dropout. Classification head: 2048 → 256 → 32 with ReLU and 50 % dropout.
- AdamW (weight decay 0.01), batch size 64, 30 epochs; the checkpoint with the best validation metric is kept.
- Two training schedules per formulation: **freeze** (the first 7 epochs train only the new head at lr 1e-3, then the whole network at lr 1e-4) and **no freeze** (the whole network is trainable from the first epoch at lr 1e-4). All four variants are entries of one configuration in the notebook.
- Smaller backbones such as ResNet18 were tried in the course project and performed worse in every metric, so they are not documented further.

![Regression training curves](figures/resnet_regression_curves.png)
![Classification training curves](figures/resnet_classification_curves.png)

`02_resnet_counting/predict.py` is the inference script; it defaults to the best model (regression, no freeze).

### 2.3 YOLO pipeline (Tasks 1 to 4)

**Piece detector** (`01_train_piece_detector.ipynb`). The dataset's annotations are converted to the YOLO format (images, label files, `data.yaml`) with the official split. The photos are resized to 512×512 to make training manageable. A pretrained `yolov8n` was fine-tuned for 10 epochs with batch size 16 in the course project; according to the course report, the metrics did not improve in the last two epochs. There are 12 classes: 6 piece types in 2 colors. Detection on the test split: mAP@50 0.983, mean precision 0.957, mean recall 0.946; among the six black-piece classes AP@50 is at least 0.968, and the black queen is the weakest (precision 0.893, recall 0.885). The notebook is now configured for a larger model (`yolov8s`, 15 epochs, early stopping), keeps the best epoch instead of the last, and additionally reports mAP@50-95, a per-class table and a confusion matrix; these extended runs have not been performed yet.

![YOLO predictions on test images](figures/yolo_predictions_1.png)

**Board-corner detector** (`02_train_board_corner_detector.ipynb`, Task 1). The annotations contain the four corners of the 8×8 playing area for the 2078 images of the 2k subset. Their names follow the **chess board, not the photo**: in every case we could check (every image with a piece on a corner square, 2,734 cases) `bottom_left` is a1, `bottom_right` is h1, `top_right` is h8 and `top_left` is a8. In the photos, `top_left` is the upper-left point in only about a quarter of the images, so the board is turned in the others. A model that predicts the corners in this fixed order therefore also gives the board orientation. The notebook trains a YOLOv8-pose model with one class (the board) and four keypoints (a8, h8, h1, a1); horizontal flips and mosaic are switched off, because mirroring a board turns a1 into h1. It reports the corner error and how often the corner order is right. An earlier attempt in the course project, a CNN that regressed the corners, got close but was never exact enough; whether the pose model is precise enough is part of what the notebook measures.

**Digital twin** (`03_digital_twin.ipynb`, Task 4, with Tasks 1 to 3 as by-products).

![Digital twin input](figures/digital_twin_input.png)

1. **Find the board.** The learned corners are used when their weights exist; the classical finder (the one from part 2.1, imported, so that both notebooks use one copy) is the fallback, and the two are compared against the annotated corners. If no board is found, the photo counts as a failure instead of stopping the run.
2. **Rectify.** The corners define a homography to a top-down view. With the learned corners the board is already in chess orientation (a8 top-left).
3. **Detect pieces** with the YOLO model, on the photo itself. The model is loaded once.
4. **Assign squares.** Each box is reduced to one point, its base (horizontal center, near the bottom of the box), which is the part that really lies on the board plane, so the homography maps it correctly. The point is mapped into the rectified board, and the most confident detection wins when several land on one square. The base height and the confidence threshold are tuned on the validation split only.
5. **Recover the orientation** (for the classical corners, whose order follows the photo): the checkerboard parity of the rectified board (the dark squares are those with row + column odd when a1 is dark; a quarter turn flips this) rules out two rotations, and the side on which White's pieces stand decides between the other two. If the pattern is unreadable, the piece clue alone decides. With the learned corners this step is a cross-check.
6. **Check plausibility.** At most one king, 8 pawns and 16 pieces per side; extras with the lowest confidence are removed. The position is exported as a FEN string and validated with `python-chess`.
7. **Render and evaluate.** The twin is drawn with Unicode chess glyphs, with wrong squares tinted red next to the ground truth. The notebook writes the twin result (Task 4) and the occupancy (Task 2), count (Task 3) and corner error (Task 1) that follow from it.

An ablation compares the classical corners without orientation handling, plus the orientation heuristic, plus plausibility limits, the learned corners (the final pipeline), and an oracle that picks the best rotation using the ground truth (an upper bound, not a method).

### 2.4 Vision transformers (Task 3)

`04_foundation_models/01_counting.ipynb` counts the pieces on the same test photos with large pretrained vision transformers and the models above, with the label and the metrics of Task 3 and a baseline that always predicts the training mean.

| Method | What it is | Supervision on this dataset |
|---|---|---|
| ResNet50 (part 2.2) | Convolutional network, all layers fine-tuned | piece counts |
| DINOv2 + head | Self-supervised vision transformer, frozen; a linear layer or a small network (one hidden layer of 512 units) is trained on its features, as regression or as 32-class classification | piece counts |
| YOLOv8 (part 2.3) | Detector; the detections above a confidence threshold are counted | a box per piece |
| OWLv2 | Open-vocabulary detector based on a vision transformer, zero-shot with the prompt "a chess piece"; the boxes above a score threshold after non-maximum suppression are counted | none |

DINOv2 features are the class token joined with the mean of the patch tokens of the photo resized to 224×224 (no cropping), cached on Drive; the model size (small, base, large) and the input size are settings. The methods do not get the same help. YOLO is trained with a box for every piece, far more than a single count per photo, so it is the reference and not a fair opponent. DINOv2 with a frozen backbone shows how much of the counting task is already contained in a general-purpose representation: if it comes close to the fine-tuned ResNet, dataset-specific fine-tuning adds little. OWLv2 shows what a vision-transformer detector does on chess photos without any training on them. A transformer detector trained on the same boxes as YOLO (for example RT-DETR) and a per-square classifier on DINOv2 features for Task 4 are possible next experiments.

## 3. Results by task

The live tables, with the evaluation set and the supervision of every row, are in `05_comparison/comparison.ipynb`. The numbers so far:

### Task 1: board

| Method | Photos | Mean corner error | Status |
|---|---|---|---|
| Classical pipeline | 50-photo sample | 0.77 % of the diagonal (median 0.63 %, max 5.04 %, 48 of 50 under 2 %); board found in 50 of 50 | measured |
| Classical board finder on the test split | 306 | | not yet run |
| Learned corners (YOLOv8-pose) | 306 | corner error, share of correct corner orders | not yet run |

The classical corners are compared in the best cyclic order, because they follow the photo; they are moved inwards by the known margin to the playing area before the comparison.

### Task 2: occupancy

| Method | Photos | Precision / recall / F1 (best rotation) | Status |
|---|---|---|---|
| Classical pipeline | 50-photo sample | 87.3 % / 89.9 % / 88.6 % | measured |
| YOLOv8 + classical or learned corners (derived from the twin) | 306 | | not yet run |

With the orientation required to match, the classical F1 is 49.3 %, as expected for a method that does not know the orientation. The numbers are for OpenCV 4.11 and 5.1; OpenCV 4.10 gives recall 90.2 % and F1 88.7 %, because a box or two differ between versions. Visible errors are boxes on empty squares, mostly near the border of the board, and occasional missed pieces.

A one-off check (the script is not part of the repository) tuned the occupancy thresholds (the brightness limit for black pieces, the saturation limit for white pieces and the occupancy ratio) on the 30 training-split photos of the sample and scored the other 20: the held-out F1 did not improve (0.904 with the original values, 0.901 with the best tuned ones). The remaining errors are therefore not a matter of better threshold values.

### Task 3: count

| Method | Photos | MAE | MSE | Exact count | Status |
|---|---|---|---|---|---|
| ResNet50 regression, whole network | 306 | **0.99** | 1.70 | 35.0 % | reported |
| ResNet50 regression, head first | 306 | 1.62 | 4.21 | 20.9 % | reported |
| ResNet50 classification, whole network | 306 | 1.70 | 5.71 | 32.0 % | reported |
| ResNet50 classification, head first | 306 | 2.73 | 16.72 | 30.4 % | reported |
| Classical pipeline (occupied squares) | 50-photo sample | 1.82 | | | measured |
| DINOv2 + head, YOLOv8 detections, OWLv2 zero-shot | 306 | | | | not yet run |

Fine-tuning the whole network from the start beats a head-only warm-up, in both formulations. Regression is best, with a mean error of about one piece; a likely reason is that classification treats "12 pieces" and "13 pieces" as unrelated labels, while regression can exploit that nearby counts are similar. The exact-count accuracy (35 %) looks low, but the MAE shows that predictions are on average only about one piece off. The ResNet rows and the classical row were measured on different photos, so they are not directly comparable.

### Task 4: digital twin

| Method | Photos | Square accuracy | Status |
|---|---|---|---|
| YOLOv8n + classical corners, no orientation handling (course submission) | 306 | 61.5 % strict; about 97 % best of four rotations* | reported |
| YOLOv8 + classical corners with orientation heuristic and plausibility limits | 306 | | not yet run |
| YOLOv8 + learned corners | 306 | | not yet run |

\*The code that produced the 97 % figure compared only the unrotated board. The evaluation in the notebook now computes strict and rotation-invariant accuracy in one run, so the figure can be confirmed by running it. The gap between 61.5 % and about 97 % suggests that detection and square assignment are accurate and that the weak point is board orientation (the rotation-invariant figure was not re-measured): the corner order of the classical finder follows the photo, so the board is often rotated by a multiple of 90° relative to the ground truth.

## 4. What the results say so far, and what they cannot say

- The four tasks nest, so the weakest link shows up everywhere. The classical pipeline's arbitrary orientation does not matter for counting, but it costs about 40 percentage points of occupancy F1 (88.6 % to 49.3 %) when the orientation must match, and the same effect is the likely explanation of the gap in the course twin. The learned corners are meant to remove it, and whether they do is the main open measurement.
- The methods are not supervised equally. YOLO sees a box for every piece, the ResNet and DINOv2 only a count, OWLv2 nothing. The tables compare what each approach can do; they are not a fair race.
- Several rows use different evaluation sets (the classical measurements use a 50-photo sample, the rest the 306 test photos). The comparison notebook shows the set of every row, and the classical pipeline should be run on the test split before its numbers are put next to the others.
- Everything marked "not yet run" has been implemented and the data handling and tables have been run with stand-in models, but not with the real models and the dataset.

## 5. Reproducibility notes

- **OpenCV versions.** Results of the classical pipeline differ slightly between OpenCV versions (see Task 2). Compare numbers within one version. Both OpenCV 4 and 5 are supported.
- **ResNet training schedules.** The reported numbers come from the course project's runs. Its saved notebook contained only the no-freeze runs, and its classification run used a learning rate of 1e-3 for the whole network where the course report states 1e-4. The notebook in this repository now contains all four variants as configurable runs, with the settings stated in the course report as defaults (7 frozen epochs, learning rate 1e-3 for the head and 1e-4 for the whole network), so a re-run may differ slightly from the reported table.
- **Data.** The photos and annotations are not part of the repository. The figures in `docs/figures/` show a few dataset photos with the pipeline's output.

## 6. Limitations and next steps

- The classical board finder can fail on difficult photos, and its thresholds are tuned by hand for this board and these lighting conditions. The learned corner detector is meant to replace it; its accuracy is still to be measured.
- The YOLO result comes from a short 10-epoch run of the smallest model, and the ResNet baseline uses no data augmentation.
- The remaining runs, in order: the classical pipeline on the 306 test photos, the twin with and without learned corners (Tasks 1 to 4), the vision-transformer counting, then the planned extensions: a per-square classifier on DINOv2 features and a transformer detector trained on the same boxes as YOLO for Task 4, and a fine-tuned transformer (for example DINOv2 with low-rank adapters) instead of the frozen one.
