# Chess Position Recognition from Photos

Recovering the position of a chess game from a photograph, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The repository compares a classical OpenCV pipeline, a ResNet50 piece counter and a YOLOv8 piece detector, and combines detection with a board-corner model into a "digital twin" (an 8×8 board and a FEN string).

It started as a group submission for the Computer Vision course at the University of Porto and was continued afterwards. **Methods and results are in [`docs/REPORT.md`](docs/REPORT.md).**

## The repository at a glance

| Folder / file | What it does | Needs | Produces | Where to run |
|---|---|---|---|---|
| `01_classical_cv/chess_cv.py` | The classical pipeline (OpenCV) as a command-line tool and a module: finds the board, the occupied squares and a box per piece | a JSON list of photos | a JSON file with count, 8×8 matrix, boxes | on your computer |
| `01_classical_cv/classical_pipeline.ipynb` | Explains `chess_cv.py` step by step, runs a folder of photos and evaluates against the annotations | photos, optionally `annotations.json` | figures and numbers | locally or Colab, no GPU |
| `02_resnet_counting/resnet_counting.ipynb` | Piece counting with ResNet50, four variants (regression or classification, backbone frozen or not) | dataset zip, `annotations.json` | checkpoints in `models/` | Colab with GPU |
| `02_resnet_counting/predict.py` | Predicts piece counts for a list of photos with a trained checkpoint | a checkpoint, a JSON list of photos | a JSON file | on your computer |
| `03_yolo_pipeline/01_train_piece_detector.ipynb` | Trains the YOLOv8 piece detector (12 classes) and evaluates it | dataset zip, `annotations.json` | `yolo_format/`, `runs/`, `finetuned-yolo.pt` | Colab with GPU |
| `03_yolo_pipeline/02_train_board_corner_detector.ipynb` | Trains a YOLOv8-pose model for the four board corners | dataset zip, `annotations.json` | `runs_corners/`, `finetuned-corners.pt` | Colab with GPU |
| `03_yolo_pipeline/03_digital_twin.ipynb` | Turns a photo into an 8×8 board and a FEN string, and evaluates it | `annotations.json`, `yolo_format/`, `finetuned-yolo.pt`, optionally `finetuned-corners.pt` | `twin_results.json` | Colab or locally, a CPU is enough |
| `04_foundation_models/01_counting.ipynb` | Compares vision transformers (frozen DINOv2 with a small head, zero-shot OWLv2) with the ResNet and YOLO on piece counting, on the same test photos | dataset zip, `annotations.json`, `finetuned-yolo.pt`, optionally a ResNet checkpoint | `foundation_results.json`, cached features in `features/` | Colab with GPU |
| `docs/REPORT.md`, `docs/figures/` | Methods, results and the figures | | | read |

The notebooks never read each other. They share files through one folder (on Colab your Google Drive folder, locally the folder in `CHESSRED_DIR`), so in `03_yolo_pipeline/` run notebooks `01` and `02` before `03`, and `01` before `04_foundation_models`. The twin works without the corner weights and then uses the classical board finder.

The photos and annotations of the dataset are not included. Download ChessReD and respect its license.

## Running on Google Colab

Training needs a GPU, so it is meant for Colab. The classical notebook and the digital twin need no GPU.

1. Put `annotations.json` and the dataset zip in one folder of your Google Drive. All notebooks use the official split of the 2k subset, so `chessred2k.zip` is enough; the full `chessred.zip` also works.
2. Open a notebook in Colab (File, Open notebook, GitHub tab). For the training notebooks choose a GPU runtime (Runtime, Change runtime type); `!nvidia-smi` should print a GPU.
3. In the setup cell (the one that mounts Drive), set `DRIVE_FOLDER` to your Drive folder from step 1 (the path below "My Drive", for example `Projects/ChessReD`), then run the cells from the top. The first cell mounts Drive and asks for permission.

Details per notebook:
- **Classical notebook:** it clones this repository to get `chess_cv.py` (so the repository must be readable from Colab), takes the first 50 photos from the dataset zip and reads the annotations from your Drive folder. These are different photos than a local sample, so the numbers differ slightly.
- **Training notebooks:** the setup cell lists the contents of the Drive folder if a file is missing. Try a short run first. In the ResNet notebook set a small `EPOCHS` and keep one entry in `RUN` (the four variants are regression or classification, each with or without a frozen backbone). In the YOLO notebooks set `MODEL = "yolov8n.pt"` (`"yolov8n-pose.pt"` for the corners) and `EPOCHS = 5`, then use the defaults. After a disconnect, rerun the setup and configuration cells and use the resume cell.
- **Committing results:** notebooks are meant to be committed **with their outputs**, so that the results are visible on GitHub. After a Colab run, save the notebook (File, Download .ipynb, or File, Save a copy in GitHub). Before committing, clear noisy cells such as install logs and keep the file small, because GitHub does not render very large notebooks. Outputs can contain dataset photos, so check the dataset license before publishing them.

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Classical pipeline (`01_classical_cv/`, no GPU needed)

There are two files, and they do different jobs:

- **`chess_cv.py`** is the pipeline itself: finding the board, rectifying it, deciding which of the 64 squares are occupied and returning a box per piece. It is a Python file and not part of the notebook for three reasons. The course tested the submission by running a script on a JSON list of photos, and this file keeps that interface. The notebook imports the same functions, so the logic exists once and cannot drift apart. And the code runs without Jupyter.
- **`classical_pipeline.ipynb`** contains no pipeline code of its own. It calls `chess_cv.py` and explains it: every step on one photo with a picture and a short text, then a whole folder, the photos with the most errors and, if annotations are available, precision, recall and the board-corner error.

Use the script for results in JSON, the notebook to understand what happens.

Script, with `input.json` like `{"image_files": ["photo1.jpg", "photo2.jpg"]}`:

```bash
cd 01_classical_cv
python chess_cv.py --input input.json --output output.json --verbose
```

The output has, per photo, the piece count, an 8×8 occupancy matrix and the bounding boxes.

Notebook, started in the same folder:

```bash
cd 01_classical_cv
jupyter notebook classical_pipeline.ipynb
```

It reads photos from `../data/assignment1/images` and the annotations from `../data/annotations.json` (both git-ignored), or from the folders in the environment variables `CHESSRED_IMAGES` and `CHESSRED_ANNOTATIONS`. Without annotations the evaluation sections are skipped.

### Digital twin and ResNet inference

These run on the CPU once the weights are available locally. Set `CHESSRED_DIR` to a folder with `annotations.json`, `yolo_format/images/val` and `yolo_format/images/test`, and the weights files, then start the notebook:

```bash
CHESSRED_DIR=/path/to/folder jupyter notebook 03_yolo_pipeline/03_digital_twin.ipynb
```

`02_resnet_counting/predict.py --model reg_nofreeze` predicts piece counts with a trained checkpoint placed next to the script. Training the models locally is possible but slow without a GPU.

## Notes

- Both OpenCV 4 and 5 are supported. Results of the classical pipeline differ by a box or two between versions, so compare numbers within one version.
- `DRIVE_FOLDER` (Colab) and `CHESSRED_DIR` or `CHESSRED_IMAGES` (local) are the only paths you need to set.
