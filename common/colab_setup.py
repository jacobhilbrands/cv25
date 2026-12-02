"""Setup shared by all notebooks. They run on Google Colab.

One call prepares everything a notebook needs:

    paths = colab_setup.setup("MyDriveFolder")

- mounts Google Drive,
- finds your Drive folder (the one that holds the dataset zip, and annotations.json unless it is inside the zip),
- unpacks the dataset to Colab's fast local disk (or only the first few photos, or nothing),
- creates a results folder in your Drive folder.

The returned object has: data_dir (local disk), work_dir (your Drive folder), results_dir, annotations (path to
annotations.json), zip_path and photo_dir (when only some photos were extracted).
"""
import json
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


def _annotations_member(zip_path):
    """Name of annotations.json inside the zip, or None."""
    with zipfile.ZipFile(zip_path) as z:
        return next((n for n in z.namelist() if os.path.basename(n) == "annotations.json" and not n.startswith("__MACOSX")), None)


def _load_annotations(work_dir, zip_path):
    """annotations.json as a dict, from the Drive folder or from inside the zip."""
    drive_file = f"{work_dir}/annotations.json"
    if os.path.exists(drive_file):
        with open(drive_file) as f:
            return json.load(f)
    member = _annotations_member(zip_path)
    if member is None:
        raise FileNotFoundError(f"annotations.json is neither in {work_dir} nor inside {os.path.basename(zip_path)}.")
    with zipfile.ZipFile(zip_path) as z:
        return json.loads(z.read(member))


def _split_members(work_dir, zip_path, split):
    """Names inside the zip of the photos of one split of the 2k subset (train, val or test)."""
    anns = _load_annotations(work_dir, zip_path)
    path_of = {i["id"]: i["path"] for i in anns["images"]}
    wanted = {os.path.basename(path_of[i]) for i in anns["splits"]["chessred2k"][split]["image_ids"] if i in path_of}
    with zipfile.ZipFile(zip_path) as z:
        return [n for n in z.namelist() if n.lower().endswith(IMAGE_SUFFIXES) and os.path.basename(n) in wanted]


def setup(drive_folder, *, dataset=True, photos=None, split=None, annotations=True):
    """Prepare Drive and the data. Returns the paths as a namespace.

    drive_folder: folder inside "My Drive" with the dataset zip. annotations.json is taken from this folder if it is
                  there, otherwise from inside the zip.
    dataset:      unpack the dataset zip to the local disk (skipped when it is already there).
    photos:       instead of the whole dataset, take only the first `photos` photos into a flat folder (photo_dir).
    split:        instead of the whole dataset, take the photos of one split of the 2k subset ("train", "val" or "test")
                  into the flat folder photo_dir. With `photos` as well, only the first `photos` photos of the split.
    annotations:  require annotations.json; it ends up at <data_dir>/annotations.json (or stays in the Drive folder
                  when nothing is unpacked and the file is there).
    """
    _mount_drive()
    work_dir = f"{DRIVE_ROOT}/{drive_folder.strip('/')}"   # "/Uni/ChessReD" and "Uni/ChessReD" mean the same
    if not os.path.isdir(work_dir):
        raise FileNotFoundError(f"Drive folder {work_dir} does not exist. Create it, or set DRIVE_FOLDER in common/config.py to your folder "
                                f"(the path below 'My Drive'). Folders in My Drive: {sorted(os.listdir(DRIVE_ROOT))[:25]}")
    results_dir = f"{work_dir}/results"
    os.makedirs(results_dir, exist_ok=True)
    paths = SimpleNamespace(data_dir=DATA_DIR, work_dir=work_dir, results_dir=results_dir, annotations=None, zip_path=None, photo_dir=None)
    local_annotations = f"{DATA_DIR}/annotations.json"
    drive_annotations = f"{work_dir}/annotations.json"
    unpacked_member = None                                      # where annotations.json lands when the whole zip is unpacked

    if dataset or photos or split or (annotations and not os.path.exists(drive_annotations)):
        paths.zip_path = _find_zip(work_dir)

    if photos or split:                                          # some photos, flat, no sub folders
        paths.photo_dir = f"{DATA_DIR}/photos" + (f"_{split}" if split else "")
        os.makedirs(paths.photo_dir, exist_ok=True)
        done_marker = f"{paths.photo_dir}/.complete"
        if not os.path.exists(done_marker):                      # (re)extract unless a complete extraction is there
            with zipfile.ZipFile(paths.zip_path) as z:
                if split:
                    names = _split_members(work_dir, paths.zip_path, split)
                else:
                    names = [n for n in z.namelist() if n.lower().endswith(IMAGE_SUFFIXES) and not n.startswith("__MACOSX")]
                for n in (names[:photos] if photos else names):
                    with open(os.path.join(paths.photo_dir, os.path.basename(n)), "wb") as f:
                        f.write(z.read(n))
            open(done_marker, "w").close()
    elif dataset:
        marker = f"{DATA_DIR}/.unpacked_{os.path.basename(paths.zip_path)}"
        if not os.path.exists(marker):                           # unpack once per Colab session
            with zipfile.ZipFile(paths.zip_path) as z:
                z.extractall(DATA_DIR)
            open(marker, "w").close()
        unpacked_member = _annotations_member(paths.zip_path)

    if annotations:
        if os.path.exists(drive_annotations):                    # a file in your Drive folder wins
            if dataset and not photos:
                shutil.copy(drive_annotations, local_annotations)
                paths.annotations = local_annotations
            else:
                paths.annotations = drive_annotations
        else:                                                    # otherwise it is inside the zip
            member = unpacked_member or _annotations_member(paths.zip_path)
            if member is None:
                raise FileNotFoundError(f"annotations.json is neither in {work_dir} nor inside {os.path.basename(paths.zip_path)}.")
            if unpacked_member and os.path.exists(f"{DATA_DIR}/{member}"):
                if os.path.abspath(f"{DATA_DIR}/{member}") != os.path.abspath(local_annotations):
                    shutil.copy(f"{DATA_DIR}/{member}", local_annotations)
            else:
                with zipfile.ZipFile(paths.zip_path) as z, open(local_annotations, "wb") as f:
                    f.write(z.read(member))
            paths.annotations = local_annotations

    print("Drive folder:", work_dir)
    print("results to:  ", results_dir)
    if paths.photo_dir:
        print("photos:      ", paths.photo_dir, f"({len([f for f in os.listdir(paths.photo_dir) if not f.startswith('.')])} files" + (f", {split} split)" if split else ")"))
    elif dataset:
        print("dataset:     ", DATA_DIR, "(from", os.path.basename(paths.zip_path) + ")")
    if paths.annotations:
        print("annotations: ", paths.annotations)
    return paths
