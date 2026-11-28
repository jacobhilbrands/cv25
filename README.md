# Chess Position Recognition from Photos

Recovering the position of a chess game from a photograph, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The repository compares a classical OpenCV pipeline, a ResNet50 piece counter and a YOLOv8 piece detector, and combines detection with a board-corner model into a "digital twin" (an 8×8 board and a FEN string).

It started as a group submission for the Computer Vision course at the University of Porto and was continued afterwards. **Methods and results are in [`docs/REPORT.md`](docs/REPORT.md).**

## Repository

```
01_classical_cv/     chess_cv.py (OpenCV pipeline and command-line tool), classical_pipeline.ipynb
02_resnet_baseline/  resnet_baseline.ipynb (piece counting), predict.py (inference)
03_yolo_detection/   01_train_detector.ipynb, 02_train_corner_detector.ipynb, 03_digital_twin.ipynb
tests/               pytest suite on synthetic chessboard photos
docs/                REPORT.md and the figures used in it
```

The photos and annotations of the dataset are not included. Download ChessReD and respect its license.

## Running on Google Colab

Training needs a GPU, so it is meant for Colab.

1. Put `annotations.json` and the dataset zip in one folder of your Google Drive: `chessred2k.zip` for the notebooks in `03_yolo_detection/`, `chessred.zip` (the full dataset) for the ResNet notebook.
2. Open a notebook in Colab (File, Open notebook, GitHub tab) and choose a GPU runtime (Runtime, Change runtime type). `!nvidia-smi` should print a GPU.
3. In the setup cell (the one that mounts Drive), set `DRIVE_FOLDER` to your Drive folder from step 1 (the path below "My Drive", for example `Projects/ChessReD`), then run the cells from the top. The first cell mounts Drive and asks for permission.

| Notebook | Reads from the Drive folder | Writes to it |
|---|---|---|
| `03_yolo_detection/01_train_detector.ipynb` | dataset zip, `annotations.json` | `yolo_format/`, `runs/`, `finetuned-yolo.pt` |
| `03_yolo_detection/02_train_corner_detector.ipynb` | dataset zip, `annotations.json` | `runs_corners/`, `finetuned-corners.pt` |
| `03_yolo_detection/03_digital_twin.ipynb` | `annotations.json`, `yolo_format/`, `finetuned-yolo.pt`, optionally `finetuned-corners.pt` | `twin_results.json` |
| `02_resnet_baseline/resnet_baseline.ipynb` | `chessred.zip`, `annotations.json` | `models/` |

The notebooks never read each other; they share files through the Drive folder, so run `01` and `02` before `03`. The twin notebook runs without a GPU and without the corner weights (it then uses the classical board finder).

Tips:
- Try a short run first: in the configuration cell set `MODEL = "yolov8n.pt"` and `EPOCHS = 5` (`yolov8n-pose.pt` for the corner detector), then use the defaults.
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

The output has, per photo, the piece count, an 8×8 occupancy matrix and the bounding boxes. `classical_pipeline.ipynb` walks through every step; started from the `01_classical_cv` folder it reads photos from `../data/assignment1/images` and the annotations from `../data/annotations.json` (git-ignored), or from the folders in the environment variables `CHESSRED_IMAGES` and `CHESSRED_ANNOTATIONS`. With the annotations it also reports precision, recall and the corner error.

**Digital twin and ResNet inference** run on the CPU once the weights are available locally. Set `CHESSRED_DIR` to a folder with `annotations.json`, `yolo_format/images/val` and `yolo_format/images/test`, and the weights files, then start the notebook:

```bash
CHESSRED_DIR=/path/to/folder jupyter notebook 03_yolo_detection/03_digital_twin.ipynb
```

Training the models locally is possible but slow without a GPU. `02_resnet_baseline/predict.py --model reg_nofreeze` predicts piece counts with a trained checkpoint placed next to the script.

## Tests

```bash
pytest tests
```

The tests need no dataset: they warp a known synthetic board into different camera angles and rotations. They cover the classical module and the pure functions of the digital-twin notebook, and they fail if a notebook is committed with outputs. A GitHub Actions workflow is set up to run them with OpenCV 4 and 5.

## Notes

- Both OpenCV 4 and 5 are supported. Results of the classical pipeline differ by a box or two between versions, so compare numbers within one version.
- `DRIVE_FOLDER` (Colab) and `CHESSRED_DIR` (local) are the only paths you need to set.
