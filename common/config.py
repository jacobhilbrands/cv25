"""The settings of all notebooks, set once here. The notebooks read this file right after cloning the repository."""

# --- Where things are -------------------------------------------------------------------------------
# Path of your Google Drive folder (below "My Drive") that holds the dataset zip, for example "Projects/ChessReD".
DRIVE_FOLDER = "Uni/ChessReD"

# Branch or tag of this repository that the notebooks use. Leave empty for the default branch.
BRANCH = ""

# --- Shared by all notebooks ------------------------------------------------------------------------
SEED = 42                                    # random seed of the splits, the trainings and the example photos

# --- Files and folders inside your Drive folder, written by one notebook and read by others -----------
YOLO_DATA = "yolo_format"                    # photos and labels converted for YOLO (01 writes, 03 reads)
YOLO_WEIGHTS = "finetuned-yolo.pt"           # piece detector (01 writes, 03 and 04 read)
CORNER_WEIGHTS = "finetuned-corners.pt"      # board-corner detector (02 writes, 03 reads)
MODELS_DIR = "models"                        # ResNet checkpoints (02_resnet_counting writes)
RESNET_CHECKPOINT = "resnet50_chesscount_best_regression_no_freeze.pth"   # the one 04 compares with
