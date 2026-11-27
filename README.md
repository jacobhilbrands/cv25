# Chess Position Recognition from Photos

Three computer-vision approaches to the same problem: **recognizing chess pieces and board state from real photographs**, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The full write-up is in [`docs/REPORT.md`](docs/REPORT.md). Each approach is a course assignment; together they compare classical image processing, transfer learning, and object detection.

| # | Approach | Task | Key result |
|---|----------|------|------------|
| 1 | Classical CV (OpenCV: color masking, Hough lines, perspective warp) | Locate the board and detect pieces on it | Finds the board and pieces in many photos; sensitive to lighting and unusual setups (qualitative, no metric reported) |
| 2 | Transfer learning (ResNet50, two-phase fine-tuning) | Estimate the number of pieces on the board (regression vs. 32-class classification) | Best: regression with full fine-tuning, MAE 0.99, 35 % exact-count accuracy |
| 3 | Object detection (YOLOv8n) + "digital twin" | Detect and classify 12 piece types, then rebuild the board as an 8×8 grid | mAP@50 **0.983**, precision 0.957, recall 0.946; board accuracy 61 % strict, **97 %** when the board orientation is ignored |

## 1. Classical computer vision (`01_classical_cv/`)

A hand-engineered pipeline without any learning: normalize luminosity (LAB color space), find the board with an HSV mask, Canny edges and a Hough transform, fit a quadrilateral, warp to a top-down view with a perspective transform, then detect pieces per square. `script.py` reads a JSON list of image paths and writes a JSON file with the results.

## 2. ResNet50 baseline (`02_resnet_baseline/`)

A pretrained ResNet50 with a new head, trained in two phases (head only, then the whole network), for two formulations of the same task: regression (MSE) and classification (cross-entropy with label smoothing). Test-set results:

| Model | MSE | MAE | Accuracy |
|-------|-----|-----|----------|
| Regression, frozen backbone | 4.21 | 1.62 | 0.21 |
| **Regression, full fine-tuning** | **1.70** | **0.99** | **0.35** |
| Classification, frozen backbone | 16.72 | 2.73 | 0.30 |
| Classification, full fine-tuning | 5.71 | 1.70 | 0.32 |

Fine-tuning the backbone clearly helps. Regression gives lower error because it respects the ordering of counts, which classification ignores.

![Regression training curves](docs/figures/resnet_regression_curves.png)

`predict.py` is a command-line inference script (`python predict.py --model reg_freeze`).

## 3. YOLOv8 detection and digital twin (`03_yolo_detection/`)

A YOLOv8n model fine-tuned for 10 epochs at 512 px to detect 12 classes (6 piece types × 2 colors). Detections are mapped onto the warped board to build an 8×8 matrix, which is rendered as a digital twin of the position. Board accuracy is evaluated per square, once strictly and once taking the best of the four possible board rotations.

Two other ideas were tried and dropped: a CNN that predicts the 8×8 matrix directly (it overfit from the first epoch) and a CNN that regresses the board corners (close, but never precise enough). The final pipeline reuses the corners and homography from assignment 1 and takes the center of the bottom third of each bounding box to decide which square a piece stands on.

![YOLO predictions](docs/figures/yolo_predictions_1.png)

Detection quality is high (mAP@50 0.983). Strict square-level accuracy is 61 %, but it rises to 97 % when the board rotation is ignored. The weak point is board **orientation**: the corner order from assignment 1 depends on how the photo was taken, so the board is often rotated by 90°. Fixing that is the main next step.

## Running it

Each notebook runs on **Google Colab** or **locally**.

**Colab:** open the notebook and run the setup cell. It mounts Google Drive and expects the dataset zip and `annotations.json` there (the paths are at the top of the setup cell).

**Local:**

```bash
pip install -r requirements.txt
export CHESSRED_DIR=/path/to/chessred   # folder with annotations.json and the images
jupyter notebook
```

The dataset is not included. Download ChessReD from the link above. Notebook 3 additionally needs 12 PNG piece icons in `$CHESSRED_DIR/pieces` for the digital twin.

## Repository layout

```
01_classical_cv/     OpenCV pipeline (script.py)
02_resnet_baseline/  ResNet50 notebook + predict.py
03_yolo_detection/   YOLOv8 notebook
docs/REPORT.md       Full technical report (all three assignments)
docs/figures/        Figures used in the report
```

Notebooks are committed without bulky outputs; the figures above come from the original runs.

## Limitations and next steps

- Training budgets are small (10 epochs for YOLO), and there is no data augmentation in the ResNet baseline.
- Consistent board orientation (for example from the a1/h8 corner colors or the piece layout) would lift strict accuracy from 61 % toward the 97 % rotation-invariant figure.
- Assignment 1 contains hard-coded constants and would benefit from being split into testable functions.
