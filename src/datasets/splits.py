"""Dataset split creation, verification, and manifest persistence."""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional


def list_jpg_paths(directory: str | os.PathLike) -> list[str]:
    p = Path(directory)
    if not p.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = [str(x) for x in p.iterdir() if x.suffix.lower() in exts]
    return sorted(paths)


def compute_file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def create_disjoint_splits(
    image_paths: list[str],
    val_size: int = 5000,
    test_size: int = 5000,
    seed: int = 42,
    expected_total: Optional[int] = None,
) -> dict[str, list[str]]:
    total = len(image_paths)
    if expected_total is not None and total != expected_total:
        raise ValueError(
            f"Dataset integrity error: Expected exactly {expected_total:,} source images, but found {total:,}. "
            f"Refusing to generate research splits from an incomplete dataset."
        )

    if total < (val_size + test_size):
        val_n = max(1, int(total * 0.1))
        test_n = max(1, int(total * 0.1))
    else:
        val_n = val_size
        test_n = test_size

    rng = random.Random(seed)
    shuffled = sorted(image_paths)
    rng.shuffle(shuffled)

    test_paths = sorted(shuffled[:test_n])
    val_paths = sorted(shuffled[test_n : test_n + val_n])
    train_paths = sorted(shuffled[test_n + val_n :])

    set_train = set(train_paths)
    set_val = set(val_paths)
    set_test = set(test_paths)

    assert len(set_train & set_val) == 0, "Train and Val splits overlap!"
    assert len(set_train & set_test) == 0, "Train and Test splits overlap!"
    assert len(set_val & set_test) == 0, "Val and Test splits overlap!"

    return {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }


def assert_val2017_isolation(
    v2_splits: dict[str, list[str]],
    val2017_paths: list[str],
) -> None:
    """Strictly verify that historical COCO val2017 images are 100% excluded from all V2 splits.

    Checks both exact paths and base filenames to guarantee zero contamination across path conventions.
    """
    val2017_names = {Path(p).name for p in val2017_paths}
    val2017_set = set(val2017_paths)

    for split_name in ("train", "val", "test"):
        paths = v2_splits.get(split_name, [])
        # Check exact paths
        path_overlap = set(paths) & val2017_set
        if path_overlap:
            raise ValueError(
                f"CRITICAL SPLIT CONTAMINATION: {len(path_overlap)} historical val2017 images found in V2 '{split_name}' split! "
                f"COCO val2017 must be preserved exclusively for historical V1 evaluation."
            )
        # Check base filename overlap
        split_names = {Path(p).name for p in paths}
        name_overlap = split_names & val2017_names
        if name_overlap:
            raise ValueError(
                f"CRITICAL SPLIT CONTAMINATION: {len(name_overlap)} image filenames from val2017 overlap with V2 '{split_name}' split! "
                f"COCO val2017 must be preserved exclusively for historical V1 evaluation."
            )


def create_v2_coco_research_splits(
    train2017_dir: str | os.PathLike,
    val2017_dir: Optional[str | os.PathLike] = None,
    val_size: int = 5000,
    test_size: int = 5000,
    seed: int = 42,
    verify_full_coco: bool = True,
) -> dict[str, list[str]]:
    """Generate canonical V2 research splits exclusively from COCO train2017.

    Guarantees:
    - Source images originate 100% from COCO train2017 (exactly 118,287 images in full COCO mode).
    - Incomplete or missing datasets are strictly rejected.
    - Yields exactly:
        - train: 108,287 images
        - val: 5,000 images
        - test: 5,000 images (held-out)
    - If val2017_dir is provided or required under full COCO mode, verifies existence and enforces
      that val2017 (5,000 images) is 100% disjoint and isolated from all V2 splits.
    """
    train_p = Path(train2017_dir)
    if not train_p.exists():
        raise FileNotFoundError(f"Specified COCO train2017 directory does not exist: {train2017_dir}")

    train_paths = list_jpg_paths(train2017_dir)
    expected_total = 118287 if verify_full_coco else None

    if verify_full_coco and len(train_paths) != 118287:
        raise ValueError(
            f"Dataset integrity error: Full COCO train2017 must contain exactly 118,287 images, "
            f"but found {len(train_paths):,} in '{train2017_dir}'. "
            f"Refusing to generate research splits from an incomplete dataset."
        )

    splits = create_disjoint_splits(
        train_paths,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
        expected_total=expected_total,
    )

    if verify_full_coco:
        expected_train = 118287 - val_size - test_size
        if len(splits["train"]) != expected_train or len(splits["val"]) != val_size or len(splits["test"]) != test_size:
            raise ValueError(
                f"Split count error: Expected train={expected_train:,}, val={val_size:,}, test={test_size:,}, "
                f"got train={len(splits['train']):,}, val={len(splits['val']):,}, test={len(splits['test']):,}."
            )

    # Historical val2017 isolation verification
    target_val_dir = val2017_dir
    if target_val_dir is None and verify_full_coco:
        default_val = Path("data/coco/val2017")
        if default_val.exists():
            target_val_dir = str(default_val)
        else:
            raise FileNotFoundError(
                "Full COCO verification mode requires a valid val2017 directory to verify historical V1 isolation, "
                "but neither an explicit val2017_dir was provided nor does the default 'data/coco/val2017' exist."
            )

    if target_val_dir is not None:
        val_p = Path(target_val_dir)
        if not val_p.exists():
            raise FileNotFoundError(f"Specified COCO val2017 directory does not exist: {target_val_dir}")
        val2017_paths = list_jpg_paths(target_val_dir)
        if verify_full_coco and len(val2017_paths) != 5000:
            raise ValueError(
                f"Dataset integrity error: Full COCO val2017 must contain exactly 5,000 images, "
                f"but found {len(val2017_paths):,} in '{target_val_dir}'. "
                f"Refusing to proceed with an incomplete historical evaluation dataset."
            )
        assert_val2017_isolation(splits, val2017_paths)

    return splits


def load_manifest_paths(manifest_path: str | os.PathLike) -> list[str]:
    """Load image paths from a .json or plain-text manifest file.

    Supports:
    - .json: {"paths": [...]}, {"files": [...]}, or a list of strings
    - .txt: one file path per line, ignoring comments (#) and blank lines
    """
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if "paths" in data:
                return data["paths"]
            elif "files" in data:
                return data["files"]
            else:
                raise ValueError(f"JSON manifest at {manifest_path} lacks 'paths' or 'files' key.")
        elif isinstance(data, list):
            return data
        else:
            raise ValueError(f"Unexpected JSON root type in {manifest_path}: {type(data)}")
    else:
        with open(p, "r", encoding="utf-8") as f:
            paths = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
        return paths


def assert_no_test_leakage(
    train_paths: list[str],
    val_paths: list[str],
    test_paths: list[str],
) -> None:
    """Strictly verify that the test split is 100% disjoint from train and val."""
    s_train = set(train_paths)
    s_val = set(val_paths)
    s_test = set(test_paths)

    train_test_overlap = s_train & s_test
    if train_test_overlap:
        raise ValueError(
            f"CRITICAL TEST LEAKAGE DETECTED: {len(train_test_overlap)} images overlap between TRAIN and TEST splits!"
        )

    val_test_overlap = s_val & s_test
    if val_test_overlap:
        raise ValueError(
            f"CRITICAL TEST LEAKAGE DETECTED: {len(val_test_overlap)} images overlap between VAL and TEST splits!"
        )


def save_split_manifests(
    splits: dict[str, list[str]],
    output_dir: str | os.PathLike,
) -> dict[str, str]:
    """Save split manifests in both .json (structured metadata) and .txt (line-delimited) formats."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_paths = {}
    for name, paths in splits.items():
        # JSON manifest
        json_file = out_path / f"{name}_manifest.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "split_name": name,
                    "count": len(paths),
                    "paths": paths,
                },
                f,
                indent=2,
            )
        manifest_paths[name] = str(json_file)

        # Line-delimited TXT manifest (e.g. v2_train_split.txt)
        txt_name = f"v2_{name}_split.txt" if not name.startswith("v2_") else f"{name}.txt"
        txt_file = out_path / txt_name
        with open(txt_file, "w", encoding="utf-8") as f:
            for p in paths:
                f.write(f"{p}\n")
        manifest_paths[f"{name}_txt"] = str(txt_file)

    return manifest_paths


def verify_splits_disjoint(manifest_paths: dict[str, str]) -> bool:
    """Verify mutual disjointness across all provided manifests (.json or .txt)."""
    loaded = {}
    for name, p in manifest_paths.items():
        if name.endswith("_txt"):
            continue  # avoid checking duplicate text mirror
        loaded[name] = set(load_manifest_paths(p))

    names = list(loaded.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = loaded[names[i]] & loaded[names[j]]
            if len(overlap) > 0:
                raise ValueError(
                    f"Leakage detected between {names[i]} and {names[j]}: {len(overlap)} overlapping images!"
                )
    return True


def resolve_research_manifests(
    train_manifest_arg: Optional[str | os.PathLike] = None,
    val_manifest_arg: Optional[str | os.PathLike] = None,
    test_manifest_arg: Optional[str | os.PathLike] = None,
    allow_sample_manifests: bool = False,
) -> tuple[list[str], list[str], Optional[list[str]]]:
    """Strictly resolve and validate research dataset manifests.

    Enforces:
    1. Explicit manifest paths OR verified default configuration split files.
    2. Existence of all specified manifest files on disk.
    3. Rejection of empty manifests.
    4. Strict mutual disjointness between train, val, and test splits.
    5. Rejection of test split images from train/val sets.
    6. Complete prohibition of silent on-the-fly random split replacement.
    """
    train_file = str(train_manifest_arg) if train_manifest_arg else None
    val_file = str(val_manifest_arg) if val_manifest_arg else None
    test_file = str(test_manifest_arg) if test_manifest_arg else None

    # Search for canonical default manifests if not explicitly provided
    default_train = Path("configs/splits/v2_train_split.txt")
    default_val = Path("configs/splits/v2_val_split.txt")
    default_test = Path("configs/splits/v2_test_split.txt")

    if not train_file and default_train.exists():
        train_file = str(default_train)
    if not val_file and default_val.exists():
        val_file = str(default_val)
    if not test_file and default_test.exists():
        test_file = str(default_test)

    if not train_file or not val_file:
        raise ValueError(
            "Research Manifest Error: Training requires explicit verified split manifests.\n"
            "Missing --train_manifest and/or --val_manifest, and default manifests "
            "('configs/splits/v2_train_split.txt', 'configs/splits/v2_val_split.txt') were not found.\n"
            "Silent generation of replacement splits is strictly prohibited for research integrity.\n"
            "Please generate split manifests first via Colab Pre-Flight Step 5 or pass explicit --train_manifest and --val_manifest."
        )

    # Check manifest file existence on disk
    if not Path(train_file).exists():
        raise ValueError(f"Training manifest file does not exist: {train_file}")
    if not Path(val_file).exists():
        raise ValueError(f"Validation manifest file does not exist: {val_file}")
    if test_file and not Path(test_file).exists():
        raise ValueError(f"Test manifest file does not exist: {test_file}")

    # Load paths
    train_paths = load_manifest_paths(train_file)
    val_paths = load_manifest_paths(val_file)

    if len(train_paths) == 0:
        raise ValueError(f"Training manifest is empty: {train_file}")
    if len(val_paths) == 0:
        raise ValueError(f"Validation manifest is empty: {val_file}")

    # Check mutual disjointness between train and val
    train_set = set(train_paths)
    val_set = set(val_paths)
    train_val_overlap = train_set & val_set
    if train_val_overlap:
        raise ValueError(
            f"CRITICAL SPLIT CONTAMINATION: {len(train_val_overlap)} images overlap between TRAIN and VAL splits!"
        )

    test_paths = None
    if test_file:
        test_paths = load_manifest_paths(test_file)
        if len(test_paths) == 0:
            raise ValueError(f"Test manifest is empty: {test_file}")
        assert_no_test_leakage(train_paths, val_paths, test_paths)

    return train_paths, val_paths, test_paths
