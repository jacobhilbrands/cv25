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

| Folder / file | What it does | Needs in your Drive folder | Writes | Runtime |
|---|---|---|---|---|
| `01_classical_cv/chess_cv.py` | The classical pipeline as a command-line tool and a module: finds the board, the occupied squares and a box per piece | | | on any computer |
| `01_classical_cv/classical_pipeline.ipynb` | Explains `chess_cv.py` step by step and evaluates Tasks 1 to 3 on the 306 photos of the official test split | dataset zip (with `annotations.json`) | result files | CPU |
| `02_resnet_counting/resnet_counting.ipynb` | Task 3 with ResNet50, four variants (regression or classification, backbone frozen first or not) | dataset zip (with `annotations.json`) | `models/`, result files | GPU |
| `02_resnet_counting/predict.py` | Predicts piece counts for a list of photos with a trained checkpoint | | | on any computer |
| `03_yolo_pipeline/01_train_piece_detector.ipynb` | Trains the YOLOv8 piece detector (12 classes) and evaluates it | dataset zip (with `annotations.json`) | `yolo_format/`, `runs/`, `finetuned-yolo.pt` | GPU |
| `03_yolo_pipeline/02_train_board_corner_detector.ipynb` | Task 1: trains a YOLOv8-pose model for the four board corners | dataset zip (with `annotations.json`) | `runs_corners/`, `finetuned-corners.pt`, result file | GPU |
| `03_yolo_pipeline/03_digital_twin.ipynb` | Task 4: turns a photo into an 8×8 board and a FEN string, and derives Tasks 1 to 3 | `annotations.json`, `yolo_format/`, `finetuned-yolo.pt`, optionally `finetuned-corners.pt` | `twin_results.json`, result files | CPU is enough |
| `04_foundation_models/01_counting.ipynb` | Task 3 with vision transformers (frozen DINOv2 with a small head, zero-shot OWLv2) next to the ResNet and YOLO, on the same photos | dataset zip (with `annotations.json`), `finetuned-yolo.pt`, optionally a ResNet checkpoint | `features/`, result files | GPU |
| `05_comparison/comparison.ipynb` | One table and chart per task, from the result files | | | CPU |
| `common/` | `evaluation.py` (the metrics of the four tasks and the result-file format) and `colab_setup.py` (Drive and dataset setup), shared by all notebooks | | | imported |
| `results/` | One small JSON file per method and task, with its status (measured, reported) | | | read |
| `docs/REPORT.md`, `docs/figures/` | Methods, results and the figures | | | read |

The notebooks never read each other. They share files through your Drive folder, so in `03_yolo_pipeline/` run notebooks `01` and `02` before `03`, and `01` before `04_foundation_models`. The twin works without the corner weights and then uses the classical board finder.

The photos and annotations of the dataset are not included. Download ChessReD and respect its license.

## Running the notebooks (Google Colab)

All notebooks run on [Google Colab](https://colab.research.google.com), also from VS Code with the Colab extension. Training notebooks need a GPU runtime; the others run on the CPU.

1. **Put the data on your Drive.** Create a folder in your Google Drive and put the dataset zip in it. All notebooks use the official split of the 2k subset, so `chessred2k.zip` is enough; the full `chessred.zip` also works. `annotations.json` is read from inside the zip; if your zip does not contain it, put the file in the same folder.
2. **Open a notebook** in Colab (File, Open notebook, GitHub tab, or from VS Code) and, for a training notebook, choose a GPU runtime (Runtime, Change runtime type). `!nvidia-smi` should print a GPU.
3. **Set your folder.** The first code cell of every notebook has two settings: `DRIVE_FOLDER`, the path of your folder below "My Drive" (for example `Projects/ChessReD`), and `BRANCH`, the branch or tag of this repository to use (`main`; a tag such as `v1.0` pins the code to a fixed version). Run the cells from the top. The first cell clones this repository (it must be public), mounts your Drive (a permission dialog appears once) and unpacks the dataset to Colab's local disk once per session. Nothing has to be copied or uploaded.

Good to know:
- **Results:** every notebook writes its numbers as small JSON files into the `results/` folder of your Drive folder. `05_comparison/comparison.ipynb` reads that folder directly together with the files committed in `results/` of the repository, so you see new runs there without copying anything. To publish a result, download its file from Drive into `results/` of the repository.
- **Short runs first:** in the ResNet notebook set a small `EPOCHS` and keep one entry in `RUN` (the four variants are regression or classification, each with or without a frozen backbone). In the YOLO notebooks set `MODEL = "yolov8n.pt"` (`"yolov8n-pose.pt"` for the corners) and `EPOCHS = 5`, then use the defaults.
- **After a disconnect:** rerun the first cells and use the resume cell of the training notebook. Everything on Colab's local disk is gone, but your Drive folder keeps weights, runs and results.
- **Missing files:** the setup cell names the folder and lists what it found if the zip is not there, or says that `annotations.json` is neither in the folder nor inside the zip.
- **Committing notebooks:** notebooks are meant to be committed **with their outputs**, so that the results are visible on GitHub. After a Colab run, save the notebook (File, Download .ipynb, or File, Save a copy in GitHub). Before committing, clear noisy cells such as install logs and keep the file small, because GitHub does not render very large notebooks. Outputs can contain dataset photos, so check the dataset license before publishing them.

## The classical pipeline as a script

`01_classical_cv` has two files that do different jobs:

- **`chess_cv.py`** is the pipeline itself: finding the board, rectifying it, deciding which of the 64 squares are occupied and returning a box per piece. It is a Python file and not part of the notebook for three reasons. The course tested the submission by running a script on a JSON list of photos, and this file keeps that interface. The notebooks import the same functions, so the logic exists once and cannot drift apart. And it runs without Jupyter, on any computer.
- **`classical_pipeline.ipynb`** contains no pipeline code of its own. It calls `chess_cv.py` and explains it: every step on one photo with a picture and a short text, then the first photos of the test split, the photos with the most errors and the numbers for Tasks 1 to 3.

Use the script for results in JSON, the notebook to understand what happens. The script needs only `numpy` and `opencv-python`; with `input.json` like `{"image_files": ["photo1.jpg", "photo2.jpg"]}`:

```bash
cd 01_classical_cv
python chess_cv.py --input input.json --output output.json --verbose
```

The output has, per photo, the piece count, an 8×8 occupancy matrix and the bounding boxes. Likewise `02_resnet_counting/predict.py --model reg_nofreeze` predicts piece counts with a trained checkpoint placed next to it (it needs `torch`, `torchvision` and `opencv-python`).

## Notes

- Both OpenCV 4 and 5 are supported. Results of the classical pipeline differ by a box or two between versions, so compare numbers within one version.
- `DRIVE_FOLDER` and `BRANCH` in the first cell of a notebook are the only things you need to set.
