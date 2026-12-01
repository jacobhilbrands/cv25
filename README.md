# Chess Position Recognition from Photos

Recovering the position of a chess game from a photograph, using the [ChessReD](https://data.4tu.nl/articles/dataset/Chess_Recognition_Dataset_ChessReD/21218123) dataset. The repository compares several methods on four nested tasks, from a classical OpenCV pipeline to YOLO and vision transformers.

It started as a group submission for the Computer Vision course at the University of Porto and was continued afterwards. **Methods, results and discussion are in [`docs/REPORT.md`](docs/REPORT.md).**

## Four tasks, five folders

| Task | Result |
|---|---|
| **1. Board** | the four corners of the 8×8 playing area |
| **2. Occupancy** | which squares hold a piece (no type, no color) |
| **3. Count** | how many pieces are on the board |
| **4. Digital twin** | type and color of the piece on every square |

The tasks contain each other: a digital twin also gives the occupancy and the count, and it needs the board. So a method is evaluated for every task it can answer, directly (✓) or derived from its twin (◐).

| Method (folder) | 1 Board | 2 Occupancy | 3 Count | 4 Twin |
|---|---|---|---|---|
| `01_classical_cv` classical OpenCV pipeline | ✓ | ✓ | ◐ | |
| `02_resnet_counting` ResNet50 | | | ✓ | |
| `03_yolo_pipeline` YOLOv8, learned corners, twin | ✓ | ◐ | ◐ | ✓ |
| `04_foundation_models` DINOv2, OWLv2 | | | ✓ | planned |

`05_comparison` collects the numbers of all methods in one table per task.

## The repository at a glance

| Folder / file | What it does | Needs | Produces | Where to run |
|---|---|---|---|---|
| `01_classical_cv/chess_cv.py` | The classical pipeline as a command-line tool and a module: finds the board, the occupied squares and a box per piece | a JSON list of photos | a JSON file with count, 8×8 matrix, boxes | on your computer |
| `01_classical_cv/classical_pipeline.ipynb` | Explains `chess_cv.py` step by step, runs a folder of photos and evaluates Tasks 1 to 3 | photos, optionally `annotations.json` | figures, numbers, result files | locally or Colab, no GPU |
| `02_resnet_counting/resnet_counting.ipynb` | Task 3 with ResNet50, four variants (regression or classification, backbone frozen first or not) | dataset zip, `annotations.json` | checkpoints in `models/`, result files | Colab with GPU |
| `02_resnet_counting/predict.py` | Predicts piece counts for a list of photos with a trained checkpoint | a checkpoint, a JSON list of photos | a JSON file | on your computer |
| `03_yolo_pipeline/01_train_piece_detector.ipynb` | Trains the YOLOv8 piece detector (12 classes) and evaluates it | dataset zip, `annotations.json` | `yolo_format/`, `runs/`, `finetuned-yolo.pt` | Colab with GPU |
| `03_yolo_pipeline/02_train_board_corner_detector.ipynb` | Task 1: trains a YOLOv8-pose model for the four board corners | dataset zip, `annotations.json` | `runs_corners/`, `finetuned-corners.pt`, result file | Colab with GPU |
| `03_yolo_pipeline/03_digital_twin.ipynb` | Task 4: turns a photo into an 8×8 board and a FEN string, and derives Tasks 1 to 3 | `annotations.json`, `yolo_format/`, `finetuned-yolo.pt`, optionally `finetuned-corners.pt` | `twin_results.json`, result files | Colab or locally, a CPU is enough |
| `04_foundation_models/01_counting.ipynb` | Task 3 with vision transformers (frozen DINOv2 with a small head, zero-shot OWLv2) next to the ResNet and YOLO, on the same photos | dataset zip, `annotations.json`, `finetuned-yolo.pt`, optionally a ResNet checkpoint | `foundation_results.json`, cached features, result files | Colab with GPU |
| `05_comparison/comparison.ipynb` | One table and chart per task, from the files in `results/` | `results/` | the tables | anywhere, seconds |
| `common/evaluation.py` | The metrics of the four tasks and the result-file format, shared by all notebooks | | | imported |
| `results/` | One small JSON file per method and task, with its status (measured, reported) | | | read |
| `docs/REPORT.md`, `docs/figures/` | Methods, results and the figures | | | read |

The notebooks never read each other. They share files through one folder (on Colab your Google Drive folder, locally the folder in `CHESSRED_DIR`), so in `03_yolo_pipeline/` run notebooks `01` and `02` before `03`, and `01` before `04_foundation_models`. The twin works without the corner weights and then uses the classical board finder.

The photos and annotations of the dataset are not included. Download ChessReD and respect its license.

## Running on Google Colab

Training needs a GPU, so it is meant for Colab. The classical notebook and the digital twin need no GPU.

1. Put `annotations.json` and the dataset zip in one folder of your Google Drive. All notebooks use the official split of the 2k subset, so `chessred2k.zip` is enough; the full `chessred.zip` also works.
2. Open a notebook in Colab (File, Open notebook, GitHub tab). For the training notebooks choose a GPU runtime (Runtime, Change runtime type); `!nvidia-smi` should print a GPU.
3. In the setup cell (the one that mounts Drive), set `DRIVE_FOLDER` to your Drive folder from step 1 (the path below "My Drive", for example `Projects/ChessReD`), then run the cells from the top. The first cell mounts Drive and asks for permission.

Details per notebook:
- **The repository code:** the classical notebook, the twin and the notebooks that write results need `chess_cv.py` and `common/evaluation.py`. On Colab they find them in this order: an existing `/content/repo`; a copy in your Drive folder at `<DRIVE_FOLDER>/repo/` (copy the folders `common` and `01_classical_cv` of this repository there, which also works for a private repository); otherwise `git clone` of `REPO_URL` and `REPO_BRANCH` from the setup cell (the repository must be public, and the branch must contain `common/`). Set `REPO_BRANCH` if the code is not on `main` yet.
- **Classical notebook:** it takes the first 50 photos from the dataset zip and reads the annotations from your Drive folder. These are different photos than a local sample, so the numbers differ slightly.
- **Training notebooks:** the setup cell lists the contents of the Drive folder if a file is missing. Try a short run first. In the ResNet notebook set a small `EPOCHS` and keep one entry in `RUN` (the four variants are regression or classification, each with or without a frozen backbone). In the YOLO notebooks set `MODEL = "yolov8n.pt"` (`"yolov8n-pose.pt"` for the corners) and `EPOCHS = 5`, then use the defaults. After a disconnect, rerun the setup and configuration cells and use the resume cell.
- **Results:** every notebook writes its numbers as small JSON files into a `results/` folder of your Drive folder. Copy them into the `results/` folder of the repository and run `05_comparison/comparison.ipynb` to see them next to the other methods.
- **Committing notebooks:** notebooks are meant to be committed **with their outputs**, so that the results are visible on GitHub. After a Colab run, save the notebook (File, Download .ipynb, or File, Save a copy in GitHub). Before committing, clear noisy cells such as install logs and keep the file small, because GitHub does not render very large notebooks. Outputs can contain dataset photos, so check the dataset license before publishing them.

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Classical pipeline (`01_classical_cv/`, no GPU needed)

There are two files, and they do different jobs:

- **`chess_cv.py`** is the pipeline itself: finding the board, rectifying it, deciding which of the 64 squares are occupied and returning a box per piece. It is a Python file and not part of the notebook for three reasons. The course tested the submission by running a script on a JSON list of photos, and this file keeps that interface. The notebook and the twin import the same functions, so the logic exists once and cannot drift apart. And the code runs without Jupyter.
- **`classical_pipeline.ipynb`** contains no pipeline code of its own. It calls `chess_cv.py` and explains it: every step on one photo with a picture and a short text, then a whole folder, the photos with the most errors and, if annotations are available, the numbers for Tasks 1 to 3.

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

It reads photos from `../data/assignment1/images` and the annotations from `../data/annotations.json` (both git-ignored), or from the folders in the environment variables `CHESSRED_IMAGES` and `CHESSRED_ANNOTATIONS`. Without annotations the evaluation sections are skipped. With annotations it writes its result files into the repository's `results/` folder.

### Digital twin and ResNet inference

These run on the CPU once the weights are available locally. Set `CHESSRED_DIR` to a folder with `annotations.json`, `yolo_format/images/val` and `yolo_format/images/test`, and the weights files, then start the notebook from its folder:

```bash
cd 03_yolo_pipeline
CHESSRED_DIR=/path/to/folder jupyter notebook 03_digital_twin.ipynb
```

`02_resnet_counting/predict.py --model reg_nofreeze` predicts piece counts with a trained checkpoint placed next to the script. Training the models locally is possible but slow without a GPU.

### The comparison

```bash
cd 05_comparison
jupyter notebook comparison.ipynb
```

It reads the files in `results/` and needs no data.

## Notes

- Both OpenCV 4 and 5 are supported. Results of the classical pipeline differ by a box or two between versions, so compare numbers within one version.
- `DRIVE_FOLDER` (Colab) and `CHESSRED_DIR` or `CHESSRED_IMAGES` (local) are the only paths you need to set.
