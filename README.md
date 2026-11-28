# Chess Position Recognition from Photos

Three computer-vision approaches to the same problem: **recognizing chess pieces and board state from real photographs**, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The full write-up is in [`docs/REPORT.md`](docs/REPORT.md). Each approach is a course assignment; together they compare classical image processing, transfer learning, and object detection.

| # | Approach | Task | Key result |
|---|----------|------|------------|
| 1 | Classical CV (OpenCV: color masking, Hough lines, perspective warp) | Locate the board and detect pieces on it | Finds the board and pieces in many photos; sensitive to lighting and unusual setups (qualitative, no metric reported) |
| 2 | Transfer learning (ResNet50, two-phase fine-tuning) | Estimate the number of pieces on the board (regression vs. 32-class classification) | Best: regression with full fine-tuning, MAE 0.99, 35 % exact-count accuracy |
| 3 | Object detection (YOLOv8) + "digital twin" | Detect and classify 12 piece types, then rebuild the board as an 8×8 grid | mAP@50 **0.983**, precision 0.957, recall 0.946; board accuracy 61 % strict, **97 %** when the board orientation is ignored |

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

**`01_train_detector.ipynb`** fine-tunes a COCO-pretrained YOLOv8 to detect 12 classes (6 piece types × 2 colors). Model size, epochs and image size are set in one configuration cell, runs are stored on Drive with resume support, and the best weights (not the last epoch) are exported. Evaluation reports mAP@50 and mAP@50-95, a per-class table and a confusion matrix.

**`02_digital_twin.ipynb`** turns a photo into a position: find the board and rectify it, detect the pieces, map each piece's base point to a square, recover the board orientation, drop impossible extras, and output a FEN string and a rendered board with errors highlighted. An ablation on the test split quantifies what each step adds.

![YOLO predictions](docs/figures/yolo_predictions_1.png)

Results of the original version (YOLOv8n, 10 epochs): mAP@50 0.983, precision 0.957, recall 0.946. Its board accuracy was 61 % strict and about 97 % when the board rotation was ignored, which showed that **orientation**, not detection, was the weak point. The new notebooks add an explicit orientation step (checkerboard parity plus the side White stands on) and write their measured numbers to `twin_results.json`.

## Running it

Each notebook runs on **Google Colab** or **locally**.

**Colab:** open the notebook and run the setup cell. It mounts Google Drive and expects the dataset zip and `annotations.json` there (the paths are at the top of the setup cell).

**Local:**

```bash
pip install -r requirements.txt
export CHESSRED_DIR=/path/to/chessred   # folder with annotations.json and the images
jupyter notebook
```

The dataset is not included. Download ChessReD from the link above. Run the notebooks of assignment 3 in order: `01_train_detector.ipynb` converts the data, trains YOLO and writes `finetuned-yolo.pt`; `02_digital_twin.ipynb` loads those weights. A GPU is needed for training (Colab: T4).

## Repository layout

```
01_classical_cv/     OpenCV pipeline (script.py)
02_resnet_baseline/  ResNet50 notebook + predict.py
03_yolo_detection/   01_train_detector.ipynb (YOLOv8) and 02_digital_twin.ipynb
docs/REPORT.md       Full technical report (all three assignments)
docs/figures/        Figures used in the report
```

Notebooks are committed without bulky outputs; the figures above come from the original runs.

## Limitations and next steps

- Training budgets are small (10 epochs for YOLO), and there is no data augmentation in the ResNet baseline.
- The board finder is still classical (color threshold plus Hough lines). A learned corner detector would be more robust on difficult photos.
- Assignment 1 contains hard-coded constants and would benefit from being split into testable functions.
