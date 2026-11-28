# Running the project: Google Colab and your Mac

Nothing here needs more than a free Colab account and a Mac. **Training happens on Colab (GPU), everything else can run on your Mac.**

## What runs where

| Part | Colab (T4 GPU) | Mac (CPU) |
|---|---|---|
| Tests (`pytest`) | not needed | yes, seconds |
| Assignment 1: `chess_cv.py`, `classical_pipeline.ipynb` | possible | **yes, recommended** (pure OpenCV, 0.05 s per photo) |
| Assignment 2: train the ResNet (`resnet_baseline.ipynb`) | **yes** | too slow |
| Assignment 2: predict with saved weights (`predict.py`) | possible | yes |
| Assignment 3: train the piece detector (`01_train_detector.ipynb`) | **yes** | too slow |
| Assignment 3: train the corner detector (`02_train_corner_detector.ipynb`) | **yes** | too slow |
| Assignment 3: digital twin and evaluation (`03_digital_twin.ipynb`) | yes | yes, once weights and data are on the Mac (slower, no GPU) |

The dataset is large, so the training notebooks read it from your Google Drive. The photos and `annotations.json` are not part of the repository (dataset license).

---

## A. One-time preparation

### Google Drive
Keep everything in `MyDrive/Uni/ChessReD/`:

```
MyDrive/Uni/ChessReD/
    annotations.json
    chessred2k.zip        # the 2k subset, used by the assignment 3 notebooks
    chessred.zip          # the full dataset, expected by the assignment 2 notebook (see note below)
```

The notebooks create everything else in this folder (`yolo_format/`, `runs/`, `runs_corners/`, `models/`, `finetuned-yolo.pt`, `finetuned-corners.pt`, `twin_results.json`).

> Assignment 2 expects `chessred.zip`. If you only have the 2k subset, change the zip name in its setup cell. The results will then not be comparable with the numbers in the report.

### Your Mac
```bash
cd ~/GitHub/computer_vision
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest tests          # should print: 37 passed
```
Put your local data in the git-ignored `data/` folder:
```
data/annotations.json
data/assignment1/images/*.jpg        # the 50 sample photos
```

---

## B. Colab, step by step

**How to open a notebook on Colab.** Push the branch, then in Colab: *File, Open notebook, GitHub tab*, paste the repository URL and pick the notebook. (For a private repository, authorize GitHub first, or upload the `.ipynb` file instead.)

**Every notebook, every time**
1. *Runtime, Change runtime type, T4 GPU*, then Save.
2. Check the GPU: run `!nvidia-smi` in a cell. It must print a Tesla T4. If it says "command not found", you have no GPU (see Troubleshooting).
3. Run the cells from the top. The first cell mounts Drive (a Google permission dialog appears once).

### B1. Piece detector: `03_yolo_detection/01_train_detector.ipynb`
1. Run the setup and configuration cells. First do a **short test run**: set `MODEL = "yolov8n.pt"` and `EPOCHS = 5` so you see how fast your runtime is. (I have not timed training on Colab.) When it works, use `MODEL = "yolov8s.pt"` with `EPOCHS = 15` (the default) for the real run; early stopping ends it sooner if the validation score stops improving.
2. Run the conversion cell. It writes the YOLO dataset to Drive (`yolo_format/`) and can be run again after an interruption; finished images are skipped.
3. Run the training cell. If Colab disconnects, reconnect, rerun the setup and configuration cells and use the *resume* cell instead.
4. Run the export cell: it writes `finetuned-yolo.pt` to Drive.
5. Run the evaluation cells and note mAP@50, mAP@50-95, precision and recall.

### B2. Corner detector: `03_yolo_detection/02_train_corner_detector.ipynb`
1. Setup and configuration. Again try `MODEL = "yolov8n-pose.pt"`, `EPOCHS = 5` first, then the default (`yolov8s-pose.pt`, `EPOCHS = 30`). Corner accuracy benefits from more epochs than the piece detector, so it gets more.
2. The check cell should show that a1 is always next to `bottom_left`, h1 next to `bottom_right`, and so on. This is the assumption the whole approach rests on.
3. Convert (to Colab's local disk, so it is repeated in every new session), train, export. The export writes `finetuned-corners.pt` to Drive.
4. The evaluation cell prints the corner error and how often the corner order (orientation) is right. **This is the key number of this notebook.**

### B3. Digital twin: `03_yolo_detection/03_digital_twin.ipynb`
1. Needs from Drive: `annotations.json`, `yolo_format/` (made by B1), `finetuned-yolo.pt` (B1) and, optionally, `finetuned-corners.pt` (B2). The setup cell prints which files exist.
2. Run all cells. The classical board finder runs without the corner weights, and the learned one is added automatically when they exist.
3. Sections 13 and 14 tune on the validation split and then evaluate the test split once. Section 14b compares the two board finders.
4. The last cell writes `twin_results.json` to Drive. **Send me the ablation table and the section 14b table** and I will put the real numbers into the README and the report.

### B4. ResNet baseline: `02_resnet_baseline/resnet_baseline.ipynb`
Needs `chessred.zip` (see the note above). Training uses the GPU, the last cell runs `predict.py`, which must be next to the notebook. Open questions for this notebook, so the table in the report can be reproduced exactly: how the *freeze* runs were trained (7 head-only epochs) and whether the classification model used a learning rate of 1e-3 or 1e-4 in phase 2.

### After a Colab run
Colab notebooks come back **with outputs**. Do not commit those. Download the notebook, copy the numbers you need, and let the pre-commit hook strip the outputs (`pip install pre-commit` then `pre-commit install` once). The test suite also fails if a notebook has outputs.

---

## C. Mac, step by step

Always: `cd ~/GitHub/computer_vision && source .venv/bin/activate`.

### C1. Tests
```bash
pytest tests
```

### C2. Assignment 1 from the command line
Create `input.json` next to the script:
```json
{"image_files": ["../data/assignment1/images/G000_IMG062.jpg", "../data/assignment1/images/G028_IMG062.jpg"]}
```
```bash
cd 01_classical_cv
python chess_cv.py --input input.json --output output.json --verbose
```
The output has one entry per image: piece count, 8x8 occupancy matrix and bounding boxes.

### C3. Assignment 1 notebook (with the evaluation against the annotations)
```bash
cd 01_classical_cv
jupyter notebook classical_pipeline.ipynb
```
The notebook looks for the photos in `../data/assignment1/images` and for the annotations in `../data/annotations.json`. To use other locations:
```bash
CHESSRED_IMAGES=/path/to/photos CHESSRED_ANNOTATIONS=/path/to/annotations.json jupyter notebook classical_pipeline.ipynb
```
Run all cells. The last two evaluation cells report the occupied-square precision and recall and the board-corner error.

### C4. Digital twin on the Mac (after the Colab training)
1. Download these from Drive into one folder, for example `~/chessred/` (Drive for Desktop or the browser):
   - `annotations.json`
   - `yolo_format/images/val` and `yolo_format/images/test` (only these two splits are needed)
   - `finetuned-yolo.pt` and `finetuned-corners.pt`
2. Start the notebook with that folder:
   ```bash
   cd 03_yolo_detection
   CHESSRED_DIR=~/chessred jupyter notebook 03_digital_twin.ipynb
   ```
3. Run all cells. There is no GPU, so detection is slower than on Colab, but it should be a matter of minutes for the validation and test splits (not measured).

### C5. ResNet inference
Put a trained checkpoint (`.pth`) next to `predict.py` and run
```bash
cd 02_resnet_baseline
python predict.py --model reg_nofreeze --input input.json --output output.json
```

---

## D. Troubleshooting

| Problem | Fix |
|---|---|
| `nvidia-smi: command not found` | No GPU attached. *Runtime, Change runtime type, T4 GPU*, reconnect, rerun the setup cell. If no GPU is offered, the free quota is used up, try again later. |
| Mac notebook says "no GPU / cpu" | Expected. A Mac has no CUDA. Use Colab for training. |
| `FileNotFoundError` in a setup cell | The zip or `annotations.json` is not in `MyDrive/Uni/ChessReD/`. The error lists what the folder contains. |
| Drive write errors during conversion | Rerun the cell. It resumes and only retries what failed. |
| Colab disconnected during training | Reconnect, rerun setup and configuration, use the resume cell. |
| `ModuleNotFoundError: chess_cv` on Colab | Run the first cell, which clones the repository (it must be readable by Colab). |
| OpenCV 4 or 5 | Both are supported. Results differ slightly between versions (a box or two on the 50 sample photos; recall 90.2 % with OpenCV 4.10, 89.9 % with 4.11 and 5.1), so compare numbers within one version. |
