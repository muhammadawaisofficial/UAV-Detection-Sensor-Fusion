# grabs the UAV dataset from roboflow and remaps to 3 classes
# run once before training

import os
import sys
import re
from pathlib import Path


# Mapping from original class indices to our 3-class system
# Original order from dataset.yaml is what determines the index
REMAP = {
    "Cinewhoop": 2,          # FPV Drone
    "DJI FPV": 2,            # FPV Drone
    "DJI Mavic": 0,          # Quadcopter
    "DJI Phantom": 0,        # Quadcopter
    "Fixed wing": 1,         # Fixed-wing UAV
    "Hexacopter": 0,         # Quadcopter (multi-rotor family)
    "Octocopter": 0,         # Quadcopter (multi-rotor family)
    "Pluto Mini Drone": 0,   # Quadcopter
    "Quadcopter": 0,         # Quadcopter
    "VTOL": 1,               # Fixed-wing UAV
}


def download_dataset():
    from roboflow import Roboflow

    print("Downloading UAV dataset from Roboflow...")

    rf = Roboflow(api_key="sq6AexI7ZrcsyvfoBXvy")

    project = rf.workspace("paresh-makwana").project("drone-detect-suvzw")
    version = project.version(6)

    dest = str(Path(__file__).parent / "dataset")
    print(f"\nDownloaded to: {dest}")

    # now remap the labels
    remap_labels(dest)

    print("\nLabels remapped to 3 classes:")
    print("      0: Quadcopter")
    print("      1: Fixed-wing UAV")
    print("      2: FPV Drone")
    print("\nNext step: run  python train.py")


def remap_labels(dataset_dir):
    # rewrites the txt files for our custom 3-class setup
    dataset_path = Path(dataset_dir)

    # read original yaml to get original class names in order
    yaml_files = list(dataset_path.glob("*.yaml")) + list(dataset_path.glob("**/*.yaml"))
    if not yaml_files:
        print("Warning: Could not find dataset yaml to read original class names. Skipping remap.")
        return

    orig_yaml = yaml_files[0]
    orig_names = []
    with open(orig_yaml) as f:
        in_names = False
        for line in f:
            line = line.rstrip()
            if line.strip().startswith("names:"):
                in_names = True
                # handle inline list: names: ['a', 'b']
                match = re.search(r"\[(.+)\]", line)
                if match:
                    raw = match.group(1)
                    orig_names = [x.strip().strip("'\"") for x in raw.split(",")]
                    in_names = False
                continue
            if in_names:
                m = re.match(r"\s*-\s*(.+)", line) or re.match(r"\s*\d+:\s*(.+)", line)
                if m:
                    orig_names.append(m.group(1).strip().strip("'\""))
                elif line.strip() and not line.startswith(" ") and not line.startswith("\t"):
                    in_names = False

    if not orig_names:
        print("Warning: Could not parse original class names. Skipping remap.")
        return

    print(f"\nOriginal classes ({len(orig_names)}): {orig_names}")

    # build index->new_index map
    idx_map = {}
    for i, name in enumerate(orig_names):
        new_idx = REMAP.get(name)
        if new_idx is not None:
            idx_map[i] = new_idx
        else:
            print(f"Warning: Class '{name}' (idx {i}) not in REMAP - dropping it")

    # rewrite all label txt files
    label_dirs = list(dataset_path.glob("**/labels"))
    total_files = 0
    skipped = 0
    for ldir in label_dirs:
        for txt_file in ldir.glob("**/*.txt"):
            if txt_file.name == "classes.txt":
                continue
            new_lines = []
            with open(txt_file) as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                orig_idx = int(parts[0])
                if orig_idx in idx_map:
                    parts[0] = str(idx_map[orig_idx])
                    new_lines.append(" ".join(parts))
                # else: drop this annotation (class not in our mapping)
            with open(txt_file, "w") as f:
                f.write("\n".join(new_lines) + ("\n" if new_lines else ""))
    print(f"Finished remapping labels in {total_files} annotation files")


def write_dataset_yaml(dataset_dir):
    # Writes a simple dataset.yaml
    dataset_path = Path(dataset_dir)

    # find train/val/test split folders
    def find_split(split):
        candidates = [
            dataset_path / "images" / split,
            dataset_path / split / "images",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return None

    train_path = find_split("train")
    val_path = find_split("valid") or find_split("val")
    test_path = find_split("test")

    yaml_content = f"""# UAV Type Classification Dataset
# Auto-generated after class remapping
# Original dataset: Drone Detect by Paresh Makwana (Roboflow)

path: {dataset_path.resolve()}

train: {train_path or 'images/train'}
val: {val_path or 'images/valid'}
{"test: " + test_path if test_path else "# test: images/test"}

nc: 3

names:
  0: Quadcopter
  1: Fixed-wing UAV
  2: FPV Drone
"""

    print(f"Saved dataset.yaml to: {out_yaml}")


if __name__ == "__main__":
    download_dataset()

