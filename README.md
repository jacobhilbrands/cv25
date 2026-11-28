# Chess Position Recognition from Photos

Recovering the position of a chess game from a photograph, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The repository compares a classical OpenCV pipeline, a ResNet50 piece counter and a YOLOv8 piece detector, and combines detection with a board-corner model into a "digital twin" (an 8×8 board and a FEN string).

It started as a group submission for the Computer Vision course at the University of Porto and was continued afterwards. **Methods and results are in [`docs/REPORT.md`](docs/REPORT.md).**

## Repository

```
01_classical_cv/     chess_cv.py (pipeline and command-line tool), classical_pipeline.ipynb (explanation)
02_resnet_baseline/  resnet_baseline.ipynb (piece counting, four training variants), predict.py (inference)
03_yolo_detection/   01_train_detector.ipynb, 02_train_corner_detector.ipynb, 03_digital_twin.ipynb
tests/               pytest suite on synthetic chessboard photos
docs/                REPORT.md and the figures used in it
```

The photos and annotations of the dataset are not included. Download ChessReD and respect its license.

### What is what in `01_classical_cv/`

- **`chess_cv.py`** is the pipeline itself: finding the board, rectifying it, deciding which of the 64 squares are occupied and returning a box per piece. It is a Python file and not part of the notebook for three reasons. The course tested the submission by running a script on a JSON list of photos, and this file keeps that interface (`python chess_cv.py --input input.json --output output.json`). The notebook imports the same functions, so the logic exists once and cannot drift apart. And the code runs without Jupyter and can be tested.
- **`classical_pipeline.ipynb`** contains no pipeline code of its own. It calls `chess_cv.py` and explains it: every step on one photo with a picture and a short text, then a whole folder, the photos with the most errors, and, if annotations are available, precision, recall and the board-corner error.

Use the script for results in JSON, the notebook to understand what happens.

## Running on Google Colab

Training needs a GPU, so it is meant for Colab. The classical notebook and the digital twin need no GPU.

1. Put `annotations.json` and the dataset zip in one folder of your Google Drive: `chessred2k.zip` for the notebooks in `03_yolo_detection/` and the classical notebook, `chessred.zip` (the full dataset) for the ResNet notebook.
2. Open a notebook in Colab (File, Open notebook, GitHub tab). For the training notebooks choose a GPU runtime (Runtime, Change runtime type); `!nvidia-smi` should print a GPU.
3. In the setup cell (the one that mounts Drive), set `DRIVE_FOLDER` to your Drive folder from step 1 (the path below "My Drive", for example `Projects/ChessReD`), then run the cells from the top. The first cell mounts Drive and asks for permission.

| Notebook | Reads from the Drive folder | Writes to it |
|---|---|---|
| `01_classical_cv/classical_pipeline.ipynb` | dataset zip (the first photos), `annotations.json` | nothing; it clones this repository to get `chess_cv.py` |
| `02_resnet_baseline/resnet_baseline.ipynb` | `chessred.zip`, `annotations.json` | `models/` |
| `03_yolo_detection/01_train_detector.ipynb` | dataset zip, `annotations.json` | `yolo_format/`, `runs/`, `finetuned-yolo.pt` |
| `03_yolo_detection/02_train_corner_detector.ipynb` | dataset zip, `annotations.json` | `runs_corners/`, `finetuned-corners.pt` |
| `03_yolo_detection/03_digital_twin.ipynb` | `annotations.json`, `yolo_format/`, `finetuned-yolo.pt`, optionally `finetuned-corners.pt` | `twin_results.json` |

The notebooks never read each other; they share files through the Drive folder, so run `01` and `02` of `03_yolo_detection/` before `03`. The twin notebook works without the corner weights (it then uses the classical board finder). The classical notebook clones this repository to get `chess_cv.py`, so the repository must be readable from Colab.

Tips:
- Try a short run first. In the ResNet notebook set a small `EPOCHS` and keep one entry in `RUN` (the four variants are regression or classification, each with or without a frozen backbone). In the YOLO notebooks set `MODEL = "yolov8n.pt"` (`"yolov8n-pose.pt"` for the corners) and `EPOCHS = 5`, then use the defaults.
- After a disconnect, rerun the setup and configuration cells and use the resume cell of the notebook.
- The setup cells list the contents of the Drive folder if a file is missing.
- Colab saves notebooks with their outputs. Do not commit those; `pre-commit install` strips outputs on commit.

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

**Classical pipeline** (no GPU needed). Command line, with `input.json` like `{"image_files": ["photo1.jpg", "photo2.jpg"]}`:

```bash
cd 01_classical_cv
python chess_cv.py --input input.json --output output.json --verbose
```

The output has, per photo, the piece count, an 8×8 occupancy matrix and the bounding boxes. For the notebook, start Jupyter in the `01_classical_cv` folder:

```bash
cd 01_classical_cv
jupyter notebook classical_pipeline.ipynb
```

It reads photos from `../data/assignment1/images` and the annotations from `../data/annotations.json` (both git-ignored), or from the folders in the environment variables `CHESSRED_IMAGES` and `CHESSRED_ANNOTATIONS`. Without annotations the evaluation sections are skipped.

**Digital twin and ResNet inference** run on the CPU once the weights are available locally. Set `CHESSRED_DIR` to a folder with `annotations.json`, `yolo_format/images/val` and `yolo_format/images/test`, and the weights files, then start the notebook:

```bash
CHESSRED_DIR=/path/to/folder jupyter notebook 03_yolo_detection/03_digital_twin.ipynb
```

Training the models locally is possible but slow without a GPU. `02_resnet_baseline/predict.py --model reg_no_freeze` predicts piece counts with a trained checkpoint placed next to the script.

## Tests

```bash
pytest tests
```

The tests need no dataset: they warp a known synthetic board into different camera angles and rotations. They cover the classical module and the pure functions of the digital-twin notebook, and they fail if a notebook is committed with outputs. A GitHub Actions workflow is set up to run them with OpenCV 4 and 5.

## Notes

- Both OpenCV 4 and 5 are supported. Results of the classical pipeline differ by a box or two between versions, so compare numbers within one version.
- `DRIVE_FOLDER` (Colab) and `CHESSRED_DIR` or `CHESSRED_IMAGES` (local) are the only paths you need to set.
