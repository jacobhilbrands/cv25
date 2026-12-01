"""Setup shared by all notebooks. They run on Google Colab.

One call prepares everything a notebook needs:

    paths = colab_setup.setup("MyDriveFolder")

- mounts Google Drive,
- finds your Drive folder (the one that holds annotations.json and the dataset zip),
- unpacks the dataset to Colab's fast local disk (or only the first few photos, or nothing),
- creates a results folder in your Drive folder.

The returned object has: data_dir (local disk), work_dir (your Drive folder), results_dir, annotations (path to
annotations.json), zip_path and photo_dir (when only some photos were extracted).
"""
import os
import shutil
import zipfile
from types import SimpleNamespace

DRIVE_ROOT = "/content/drive/MyDrive"
DATA_DIR = "/content"                      # Colab's local disk: fast, but empty after every restart
ZIP_NAMES = ("chessred2k.zip", "chessred.zip")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def _mount_drive():
    try:
        from google.colab import drive
    except ImportError as error:
        raise RuntimeError("These notebooks are meant to run on Google Colab (colab.research.google.com).") from error
    if not os.path.isdir(DRIVE_ROOT):
        drive.mount("/content/drive")


def _find_zip(work_dir):
    zip_path = next((f"{work_dir}/{n}" for n in ZIP_NAMES if os.path.exists(f"{work_dir}/{n}")), None)
    if zip_path is None:
        raise FileNotFoundError(f"No {' or '.join(ZIP_NAMES)} in {work_dir}. Found: {sorted(os.listdir(work_dir))}")
    return zip_path


def setup(drive_folder, *, dataset=True, photos=None, annotations=True):
    """Prepare Drive and the data. Returns the paths as a namespace.

    drive_folder: folder inside "My Drive" with annotations.json and the dataset zip.
    dataset:      unpack the dataset zip to the local disk (skipped when it is already there).
    photos:       instead of the whole dataset, take only the first `photos` photos into a flat folder (photo_dir).
    annotations:  require annotations.json (copied to the local disk when the dataset is unpacked).
    """
    _mount_drive()
    work_dir = f"{DRIVE_ROOT}/{drive_folder}"
    if not os.path.isdir(work_dir):
        raise FileNotFoundError(f"Drive folder {work_dir} does not exist. Create it, or set DRIVE_FOLDER to your folder "
                                f"(the path below 'My Drive'). Folders in My Drive: {sorted(os.listdir(DRIVE_ROOT))[:25]}")
    results_dir = f"{work_dir}/results"
    os.makedirs(results_dir, exist_ok=True)
    paths = SimpleNamespace(data_dir=DATA_DIR, work_dir=work_dir, results_dir=results_dir, annotations=None, zip_path=None, photo_dir=None)

    if annotations:
        source = f"{work_dir}/annotations.json"
        if not os.path.exists(source):
            raise FileNotFoundError(f"annotations.json not found in {work_dir}. Found: {sorted(os.listdir(work_dir))}")
        paths.annotations = source

    if photos:                                                   # a handful of photos, flat, no sub folders
        paths.zip_path = _find_zip(work_dir)
        paths.photo_dir = f"{DATA_DIR}/photos"
        os.makedirs(paths.photo_dir, exist_ok=True)
        if not os.listdir(paths.photo_dir):
            with zipfile.ZipFile(paths.zip_path) as z:
                names = [n for n in z.namelist() if n.lower().endswith(IMAGE_SUFFIXES) and not n.startswith("__MACOSX")]
                for n in names[:photos]:
                    with open(os.path.join(paths.photo_dir, os.path.basename(n)), "wb") as f:
                        f.write(z.read(n))
    elif dataset:
        paths.zip_path = _find_zip(work_dir)
        marker = f"{DATA_DIR}/.unpacked_{os.path.basename(paths.zip_path)}"
        if not os.path.exists(marker):                           # unpack once per Colab session
            with zipfile.ZipFile(paths.zip_path) as z:
                z.extractall(DATA_DIR)
            open(marker, "w").close()
        if annotations:
            shutil.copy(paths.annotations, f"{DATA_DIR}/annotations.json")
            paths.annotations = f"{DATA_DIR}/annotations.json"

    print("Drive folder:", work_dir)
    print("results to:  ", results_dir)
    if paths.photo_dir:
        print("photos:      ", paths.photo_dir, f"({len(os.listdir(paths.photo_dir))} files)")
    elif dataset:
        print("dataset:     ", DATA_DIR, "(from", os.path.basename(paths.zip_path) + ")")
    return paths
