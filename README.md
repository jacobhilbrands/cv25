# Chess Position Recognition from Photos

Three computer-vision approaches to the same problem: **recognizing chess pieces and board state from real photographs**, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The full write-up is in [`docs/REPORT.md`](docs/REPORT.md). Each approach is a course assignment; together they compare classical image processing, transfer learning, and object detection.

| # | Approach | Task | Key result |
|---|----------|------|------------|
| 1 | Classical CV (OpenCV: color masking, Hough lines, perspective warp) | Locate the board and detect pieces on it | Occupied squares: precision 87 %, recall 90 % (50-photo sample); board found in 50 of 50 |
| 2 | Transfer learning (ResNet50, two-phase fine-tuning) | Estimate the number of pieces on the board (regression vs. 32-class classification) | Best: regression with full fine-tuning, MAE 0.99, 35 % exact-count accuracy |
| 3 | Object detection (YOLOv8) + "digital twin" | Detect and classify 12 piece types, then rebuild the board as an 8×8 grid | mAP@50 **0.983**, precision 0.957, recall 0.946 (first version); board accuracy 61 % strict, and about 97 % when the board orientation is ignored (reported in the original submission, not re-measured) |

## 1. Classical computer vision (`01_classical_cv/`)

A hand-engineered pipeline without any learning: normalize the luminosity (LAB color space), find the board with an HSV mask, Canny edges and a Hough transform, fit a quadrilateral, warp to a top-down view with a perspective transform, and mark each of the 8×8 squares as occupied from the colors in its center. Occupied squares are mapped back into the photo as bounding boxes.

![Classical pipeline](docs/figures/classical_pipeline.png)

- `chess_cv.py` is the pipeline as a small, documented module with a command-line interface: `python chess_cv.py --input input.json --output output.json` (input `{"image_files": [...]}`, output piece count, 8×8 occupancy matrix and boxes per image).
- `classical_pipeline.ipynb` walks through every step on one photo, runs a whole folder, lists the photos with the most wrong squares and, if `annotations.json` is available, reports occupancy precision and recall and the board-corner error.
- Results on a sample of 50 ChessReD photos, scored against the annotations: occupied-square **precision 87.3 %, recall 89.9 %, F1 88.6 %**; piece-count error 1.82 on average (median 1); the playing-area corners lie within 0.77 % of the image diagonal on average (48 of 50 photos under 2 %). The board was found in all 50. These numbers are for OpenCV 4.11 and 5.1; OpenCV 4.10 gives recall 90.2 % and F1 88.7 % (a box or two differ between versions).

## 2. ResNet50 baseline (`02_resnet_baseline/`)

A pretrained ResNet50 with a new head, trained in two phases (head only, then the whole network), for two formulations of the same task: regression (MSE) and classification (cross-entropy with label smoothing). Test-set results:

| Model | MSE | MAE | Accuracy |
|-------|-----|-----|----------|
| Regression, frozen backbone | 4.21 | 1.62 | 0.21 |
| **Regression, full fine-tuning** | **1.70** | **0.99** | **0.35** |
| Classification, frozen backbone | 16.72 | 2.73 | 0.30 |
| Classification, full fine-tuning | 5.71 | 1.70 | 0.32 |

Fine-tuning the backbone clearly helps. Regression probably gives the lower error because it respects the ordering of counts, which classification ignores.

![Regression training curves](docs/figures/resnet_regression_curves.png)

`predict.py` is a command-line inference script (`python predict.py --model reg_freeze`).

## 3. YOLOv8 detection and digital twin (`03_yolo_detection/`)

Three notebooks, run in this order:

- **`01_train_detector.ipynb`** fine-tunes a COCO-pretrained YOLOv8 to detect 12 classes (6 piece types × 2 colors). Model size, epochs and image size are set in one configuration cell, runs are stored on Drive with resume support, and the best weights (not the last epoch) are exported. Evaluation reports mAP@50 and mAP@50-95, a per-class table and a confusion matrix.
- **`02_train_corner_detector.ipynb`** trains a YOLOv8-pose model that finds the four corners of the playing area. The dataset's corner names follow the chess board (a1 is `bottom_left` in every image where a piece stands on a corner square; 2,734 such cases checked, no exception), so predicting the corners in that order also gives the **board orientation**, which was the main weakness of the first version.
- **`03_digital_twin.ipynb`** turns a photo into a position: find the board (learned corners, classical finder as fallback), detect the pieces, map each piece's base point to a square, drop impossible extras, and output a FEN string and a rendered board with errors highlighted. An ablation on the test split quantifies what each step adds, and the two board finders are compared against the annotated corners.

![YOLO predictions](docs/figures/yolo_predictions_1.png)

Results of the original version (YOLOv8n, 10 epochs): mAP@50 0.983, precision 0.957, recall 0.946. Its board accuracy was 61 % strict and about 97 % when the board rotation was ignored, which points to **orientation**, not detection, as the weak point. The new notebooks add the learned corner detector (which fixes the orientation by its corner order), keep an orientation heuristic (checkerboard parity plus the side White stands on) for the classical fallback, and write their measured numbers to `twin_results.json`. These runs on Colab are still to be done, so the numbers above are those of the first version.

## Running it

Each notebook runs on **Google Colab** or **locally**.

**Colab:** open the notebook and run the setup cell. It mounts Google Drive and expects the dataset zip and `annotations.json` there (the paths are at the top of the setup cell).

**Local:**

```bash
pip install -r requirements.txt
export CHESSRED_DIR=/path/to/chessred   # folder with annotations.json and the images
jupyter notebook
```

The dataset is not included. Download ChessReD from the link above. Run the notebooks of assignment 3 in order: `01_train_detector.ipynb` converts the data, trains YOLO and writes `finetuned-yolo.pt`; `02_train_corner_detector.ipynb` writes `finetuned-corners.pt`; `03_digital_twin.ipynb` loads both. A GPU is strongly recommended for training (Colab: T4). **A step-by-step guide for Colab and for the Mac is in [`docs/RUNNING.md`](docs/RUNNING.md).**

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests
```

The tests use synthetic chessboard photos (a known board warped into different camera angles and rotations), so they need no dataset. They cover the classical module and the pure functions of the digital-twin notebook (board finding, orientation recovery, square assignment, FEN, plausibility limits), and they fail if a notebook is committed with outputs. `pre-commit install` strips notebook outputs automatically on commit. A GitHub Actions workflow is set up to run the suite against OpenCV 4 and 5.

## Repository layout

```
01_classical_cv/     chess_cv.py (OpenCV pipeline + CLI) and classical_pipeline.ipynb
02_resnet_baseline/  ResNet50 notebook + predict.py
03_yolo_detection/   01_train_detector, 02_train_corner_detector, 03_digital_twin (notebooks)
docs/REPORT.md       Full technical report (all three assignments)
docs/RUNNING.md      How to run everything on Colab and on a Mac
docs/figures/        Figures used in the report
tests/               pytest suite on synthetic chessboard photos
```

Notebooks are committed without bulky outputs; the figures above come from the original runs.

## Limitations and next steps

- The reported YOLO result comes from a short 10-epoch run of the small YOLOv8n; the new notebooks default to 15 epochs of YOLOv8s but have not been run yet. The ResNet baseline uses no data augmentation.
- The classical board finder (color threshold plus Hough lines) can fail on difficult photos. A learned corner detector is prepared in notebook 02, but it has not been trained and measured yet.
- The classical pipeline's color thresholds are tuned by hand for this board and these lighting conditions, and it reports occupancy only (no piece type or color).
