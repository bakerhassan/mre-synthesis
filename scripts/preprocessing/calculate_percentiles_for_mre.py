"""
Per-fold MRE normalization landmarks (group percentiles of mu and dr).

Reproduces MRE3DDataModule's split exactly (same subject filter, same sorted
order, same monai partition_dataset call and seed), then computes the
percentiles on each fold's TRAINING subjects only.

Output (same format as before: columns mu/dr, rows "1%"/"99%"):
  landmarks/mre_precentiles_fold{k}   k = 0..NUM_FOLDS-1
  landmarks/mre_precentiles_all       all subjects (only for a final model)
  landmarks/folds.csv                 subject_id -> validation fold (for reference)

Keep DATA_DIR, MODALITIES, NUM_FOLDS, SEED and DRY_RUN identical to the
data module's arguments, or the folds won't match.
"""
import os

import numpy as np
import nibabel as nib
import pandas as pd
from monai.data import partition_dataset
from scipy.ndimage import binary_erosion


DATA_DIR = "/lustre/scratch/bakerh/mre_preprocessed/"
OUT_DIR = "./landmarks"

# --- must match MRE3DDataModule ---
MODALITIES = ["mu", "dr"]
NUM_FOLDS = 5
#IMPORTANT. This has to match the seed in train.yaml
SEED = 1111

# --- landmark settings ---
TARGETS = ["mu", "dr"]
LOWER, UPPER = 0.5, 99.5           # percentiles (row labels become "1%", "99%")
THRESHOLD = 1e-5                  # voxels above this count as tissue
ERODE_ITER = 1                    # drop the interpolation rim at each map's edge
VOXELS_PER_SUBJECT = 300_000      # fixed sample -> each subject weighted equally


def load_subject_ids(data_dir):
    """Same rule and order as MRE3DDataModule._load_data."""
    subject_dirs = sorted(os.path.join(data_dir, d) for d in os.listdir(data_dir)
                          if os.path.isdir(os.path.join(data_dir, d)))
    ids = []
    for sdir in subject_dirs:
        if all(os.path.exists(os.path.join(sdir, f"{m}.nii.gz")) for m in MODALITIES):
            ids.append(os.path.basename(sdir))
        else:
            print(f"{os.path.basename(sdir)} is skipped")
    return ids


def split_like_datamodule(ids):
    """Fold k = validation subjects of fold_idx=k (same call as _split_data)."""
    return partition_dataset(ids, num_partitions=NUM_FOLDS, shuffle=True, seed=SEED)


def sample_voxels(path, rng):
    img = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    mask = np.isfinite(img) & (img > THRESHOLD)
    if ERODE_ITER > 0:
        mask = binary_erosion(mask, iterations=ERODE_ITER)
    vox = img[mask]
    if vox.size == 0:
        return None
    if VOXELS_PER_SUBJECT is not None:
        vox = rng.choice(vox, size=VOXELS_PER_SUBJECT, replace=vox.size < VOXELS_PER_SUBJECT)
    return vox


def percentile_table(samples, train_ids):
    table = {}
    for m in TARGETS:
        used = [samples[m][s] for s in train_ids if s in samples[m]]
        pooled = np.concatenate(used)
        lo, hi = np.percentile(pooled, [LOWER, UPPER])
        table[m] = {f"{LOWER:g}%": lo, f"{UPPER:g}%": hi}
    return pd.DataFrame(table)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    ids = load_subject_ids(DATA_DIR)
    folds = split_like_datamodule(ids)
    pd.DataFrame([{"subject_id": s, "val_fold": k} for k, f in enumerate(folds) for s in f]) \
        .sort_values("subject_id").to_csv(os.path.join(OUT_DIR, "folds.csv"), index=False)
    print(f"[INFO] {len(ids)} subjects, validation fold sizes {[len(f) for f in folds]}")

    # Read every map once; reuse the samples for all folds.
    samples = {m: {} for m in TARGETS}
    for i, s in enumerate(ids, 1):
        for m in TARGETS:
            try:
                vox = sample_voxels(os.path.join(DATA_DIR, s, f"{m}.nii.gz"), rng)
            except Exception as e:
                print(f"[WARNING] {s}/{m}: {e}")
                continue
            if vox is None:
                print(f"[WARNING] {s}/{m}: no tissue voxels")
            else:
                samples[m][s] = vox
        if i % 25 == 0:
            print(f"[INFO] sampled {i}/{len(ids)} subjects")

    for k in range(NUM_FOLDS):
        train_ids = [s for j, f in enumerate(folds) if j != k for s in f]
        df = percentile_table(samples, train_ids)
        df.to_csv(os.path.join(OUT_DIR, f"mre_precentiles_fold{k}"))
        print(f"\n[fold {k}] {len(train_ids)} training subjects\n{df}")

    df = percentile_table(samples, ids)
    df.to_csv(os.path.join(OUT_DIR, "mre_precentiles_all"))
    print(f"\n[all] {len(ids)} subjects\n{df}")
    print(f"\n[DONE] landmarks written to {OUT_DIR}")


if __name__ == "__main__":
    main()