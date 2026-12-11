#!/usr/bin/env python3
"""
MCI "healthy counterfactual" evaluation for T1 -> MRE synthesis (stiffness `mu`, damping ratio `dr`).

Scope (this script does ONLY this — no voxelwise alignment tests, no ensemble diagnostics, no
generic agreement tables):

    Your model was trained only on healthy subjects. For an MCI subject, the synthetic MRE it
    produces from that subject's T1 is (by construction) a prediction of "what MRE would look
    like for a healthy person with this T1 anatomy." The residual

        Res = GT_MRE - synthetic_MRE

    should therefore be close to zero (noise only) in healthy held-out subjects, but should carry
    a real signal in MCI subjects IF ground-truth MRE contains disease-related information that
    T1 does not (and hence the model could not have synthesized).

    The complication you flagged: T1 itself is not pathology-blind in MCI (atrophy, ventricular
    enlargement, etc. are visible on T1). So a naive Res difference between groups could just be
    re-discovering "T1 looks different in MCI" rather than "MRE carries extra information beyond
    T1." This script controls for that directly (see PART 2 below) instead of just asserting it.

Assumes your data is already registered into SRI24 atlas space (as in your pipeline), and that you
have an SRI24-space label volume available (--atlas). If you don't pass one, it falls back to an
anatomy-free 16-voxel cubic grid (same as before) so the script still runs, but you lose the
ability to name regions anatomically (e.g. "hippocampus") and to compare against the literature.

Expected layout (parent folder -> subject folders), unchanged from before:
    <parent>/<subject>/t1.nii(.gz)
                       mu_gt.nii(.gz), dr_gt.nii(.gz)
                       mu_0.nii(.gz) ... mu_9.nii(.gz)
                       dr_0.nii(.gz) ... dr_9.nii(.gz)
All volumes already on the same grid.

Usage
    python mci_counterfactual_eval.py --healthy_dir /path/healthy --mci_dir /path/mci \
        --atlas /path/sri24_labels.nii.gz --atlas_lut /path/sri24_labels.csv

--atlas_lut is a 2-column CSV/TSV with headers "id,name" (e.g. "17,Left-Hippocampus"), or a raw
FreeSurfer/LPBA40/tzo116plus-style label file (id "name" R G B A, whitespace/tab-delimited, no
header) -- both are auto-detected. If omitted, regions are just named "region_<id>".

The atlas does NOT need to already be on your data's exact voxel grid: pass it in its native space
(e.g. the stock 240x240x155, 1mm SRI24-space tzo116plus/LPBA40 volume) and it is automatically
reoriented + resampled + center-padded/cropped to match your data's grid, replicating the same
MONAI preprocessing (Orientationd -> Spacingd -> SpatialPadd -> CenterSpatialCropd) you used for
T1/MRE, with nearest-neighbor interpolation (order=0) so label integers are preserved exactly.
Override --atlas_axcodes / --atlas_spacing if your pipeline used something other than "RAI" / 1mm.

PART 1 — region-level MCI vs healthy group test on Res (Welch + Mann-Whitney, FDR-BH across
    regions), at the whole-brain level and per atlas region. Also a subject-level normative
    z-score summary (each subject's Res regions scored against the *healthy* Res distribution,
    leave-one-out for healthy subjects).

PART 2 — T1-control: for each region, fit Res ~ T1_region using HEALTHY subjects only (i.e. "given
    this region's T1 value, what residual is normal?"), then compute
        Res_ctrl = Res - predicted_Res_from_T1(healthy fit)
    for every subject (healthy and MCI) and repeat the group test on Res_ctrl. If a region's MCI
    signal in Res survives (or barely changes) in Res_ctrl, that's regional MRE information beyond
    what T1 already predicts. If it disappears, T1 alone was probably behind it.

Everything is delivered as figures (PNG) with the underlying numbers also written to CSV.
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

CH = ("mu", "dr")
GT_BASE = {"mu": "mu_gt", "dr": "dr_gt"}
T1_BASE = "t1"
SYN_RE = {c: re.compile(rf"^{c}(\d+)\.nii(\.gz)?$") for c in CH}
CH_LABEL = {"mu": "stiffness (mu)", "dr": "damping ratio (dr)"}
BLOCK_FALLBACK = 16
MIN_VOX_PER_REGION = 200


# ============================================================================ I/O (unchanged)
def find_nii(folder: Path, stem: str):
    for ext in (".nii.gz", ".nii"):
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def load(path) -> np.ndarray:
    a = nib.load(str(path)).get_fdata(dtype=np.float32)
    if a.ndim > 3:
        a = np.squeeze(a)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


FOLD_RE = re.compile(r"^(?:fold[_-]?)?(\d+)$", re.IGNORECASE)   # 0, 1, fold0, fold_1


def _discover_one(folder, group, tag):
    """Usable subjects directly inside one folder (your original logic)."""
    subs = []
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        t1 = find_nii(d, T1_BASE)
        gt = {c: find_nii(d, GT_BASE[c]) for c in CH}
        syn = {c: [] for c in CH}
        for f in d.iterdir():
            for c in CH:
                m = SYN_RE[c].match(f.name)
                if m:
                    syn[c].append((int(m.group(1)), f))
        syn = {c: [f for _, f in sorted(v)] for c, v in syn.items()}
        if t1 is None or any(v is None for v in gt.values()) or any(len(v) == 0 for v in syn.values()):
            print(f"[skip] {group}/{tag}{d.name}: missing t1 / GT / synthetic files")
            continue
        subs.append(dict(id=d.name, group=group, t1=t1, gt=gt, syn=syn))
    return subs


def discover(parent, group):
    """
    Pool usable subjects from every fold folder under `parent` (0, 1, ... or fold0, fold_1, ...).
    `id` stays the plain subject name; the fold only decides where files are read from.
    If `parent` has no fold folders, its subjects are read directly (old behaviour).
    """
    parent = Path(parent)
    folds = sorted((int(m.group(1)), p) for p in parent.iterdir()
                   if p.is_dir() and (m := FOLD_RE.match(p.name)))
    if not folds:
        folds = [(None, parent)]

    subs, seen = [], set()
    for num, folder in folds:
        tag = f"{folder.name}/" if num is not None else ""
        found = _discover_one(folder, group, tag)
        if num is not None:
            print(f"[info] {group}: fold {folder.name}: {len(found)} usable subjects")
        for s in found:
            if s["id"] in seen:
                print(f"[skip] {group}/{tag}{s['id']}: already found in an earlier fold")
                continue
            seen.add(s["id"])
            subs.append(s)

    subs.sort(key=lambda s: s["id"])
    print(f"[info] {group}: {len(subs)} usable subjects in {parent} "
          f"({len(folds) if folds[0][0] is not None else 'no'} fold folders)")
    return subs


def common_mask(subs, erode, min_dice):
    masks, shape = [], None
    for s in subs:
        m = load(s["t1"]) > 0
        for c in CH:
            m &= load(s["gt"][c]) > 0
        if erode:
            m = ndimage.binary_erosion(m, iterations=erode)
        if shape is None:
            shape = m.shape
        elif m.shape != shape:
            raise SystemExit(f"Grid mismatch in {s['id']}: {m.shape} vs {shape}.")
        masks.append(m)
    cnt = np.zeros(shape, np.int16)
    for m in masks:
        cnt += m
    maj = cnt >= len(masks) / 2
    dice = np.array([2 * (m & maj).sum() / max(m.sum() + maj.sum(), 1) for m in masks])
    keep = dice >= min_dice
    qc = pd.DataFrame(dict(subject=[s["id"] for s in subs], group=[s["group"] for s in subs],
                           mask_dice=dice, mask_voxels=[int(m.sum()) for m in masks], kept=keep))
    print(f"[QC] mask Dice vs majority: min={np.nanmin(dice):.3f} median={np.nanmedian(dice):.3f} "
          f"max={np.nanmax(dice):.3f} (threshold --min_dice={min_dice})")
    if (~keep).any():
        print("[QC] excluded (mask Dice < %.2f): %s" % (min_dice, list(qc.subject[~keep])))
    M = None
    for m, k in zip(masks, keep):
        if k:
            M = m.copy() if M is None else (M & m)
    subs = [s for s, k in zip(subs, keep) if k]
    return subs, M, shape, qc


def load_all(subs, Midx, shape):
    """T1 + GT + posterior-mean-of-10-synthetic-samples, per subject, restricted to the common mask."""
    N, V = len(subs), len(Midx)
    T1 = np.empty((N, V), np.float32)
    G = {c: np.empty((N, V), np.float32) for c in CH}
    S = {c: np.empty((N, V), np.float32) for c in CH}
    for i, s in enumerate(subs):
        print(f"[load] {i + 1}/{N} {s['group']}/{s['id']}", flush=True)
        T1[i] = load(s["t1"]).reshape(-1)[Midx]
        for c in CH:
            y = load(s["gt"][c]).reshape(-1)[Midx]
            G[c][i] = y
            samples = []
            for f in s["syn"][c]:
                a = load(f)
                if a.shape != shape:
                    raise SystemExit(f"{f}: shape {a.shape} != {shape}")
                samples.append(a.reshape(-1)[Midx])
            S[c][i] = np.mean(samples, axis=0)
    for c in CH:
        g, s_ = float(G[c].mean()), float(S[c].mean())
        print(f"[units check] {c}: mean GT = {g:.4g}, mean synthetic = {s_:.4g}")
        if not (0.5 < s_ / g < 2):
            print(f"  WARNING: {c} synthetic/GT means differ >2x -> same units/normalisation?")
    return T1, G, S


# ============================================================================ stats helpers
def fdr_bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1)
    q[ok] = tmp
    return q


def mwu(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(p), float(u / (len(a) * len(b)))


def loo_z(ref, X, is_h):
    """z-score X against mean/SD of `ref` computed over healthy rows (leave-one-out for healthy)."""
    H = ref[is_h].astype(np.float64)
    n = H.shape[0]
    s1, s2 = H.sum(0), (H ** 2).sum(0)
    Z = np.empty(X.shape, np.float64)
    for i in range(X.shape[0]):
        if is_h[i]:
            m1 = (s1 - ref[i]) / (n - 1)
            var = (s2 - ref[i] ** 2 - (n - 1) * m1 ** 2) / (n - 2)
        else:
            m1 = s1 / n
            var = (s2 - n * m1 ** 2) / (n - 1)
        Z[i] = (X[i] - m1) / np.sqrt(np.maximum(var, 1e-12))
    return Z


def region_means(X, lab, n):
    keep = lab >= 0
    l = lab[keep]
    cnt = np.bincount(l, minlength=n).astype(float)
    out = np.empty((X.shape[0], n))
    for i in range(X.shape[0]):
        out[i] = np.bincount(l, weights=X[i][keep], minlength=n) / np.maximum(cnt, 1e-9)
    return out


def center_pad_crop(a, target_shape, cval=0):
    """Symmetric pad (if smaller) then center-crop (if larger) per axis -> exactly target_shape.
    Same net effect as MONAI's SpatialPadd followed by CenterSpatialCropd."""
    out = a
    for ax, t in enumerate(target_shape):
        n = out.shape[ax]
        if n < t:
            before = (t - n) // 2
            after = t - n - before
            pad_width = [(0, 0)] * out.ndim
            pad_width[ax] = (before, after)
            out = np.pad(out, pad_width, mode="constant", constant_values=cval)
    for ax, t in enumerate(target_shape):
        n = out.shape[ax]
        if n > t:
            start = (n - t) // 2
            sl = [slice(None)] * out.ndim
            sl[ax] = slice(start, start + t)
            out = out[tuple(sl)]
    return out


def preprocess_atlas(path, target_shape, axcodes="RAI", spacing=1.0):
    """Reorient -> isotropic-resample (nearest neighbor, label-safe) -> center pad/crop, to match
    the grid your T1/GT/synthetic volumes are already on. Mirrors the MONAI transform chain
    (Orientationd -> Spacingd -> SpatialPadd -> CenterSpatialCropd) but label-safe (order=0) and
    with no MONAI dependency."""
    img = nib.load(str(path))
    data = np.squeeze(np.asarray(img.dataobj)).astype(np.int64)
    affine = img.affine
    zooms = np.array(img.header.get_zooms()[:3], dtype=float)

    orig_ornt = nib.io_orientation(affine)
    targ_ornt = nib.orientations.axcodes2ornt(tuple(axcodes))
    transform = nib.orientations.ornt_transform(orig_ornt, targ_ornt)
    data = nib.orientations.apply_orientation(data, transform)
    zooms = zooms[transform[:, 0].astype(int)]

    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    zoom_factor = zooms / spacing
    if not np.allclose(zoom_factor, 1.0, atol=1e-3):
        data = ndimage.zoom(data, zoom_factor, order=0)          # nearest-neighbor: exact for label maps

    data = center_pad_crop(data, target_shape, cval=0)
    print(f"[atlas] loaded {path}: native {img.shape[:3]} @ {tuple(img.header.get_zooms()[:3])}mm -> "
          f"reoriented/resampled/cropped to {data.shape} (target {target_shape})")
    return data.astype(np.int64)


def load_lut(path):
    """Accepts either a plain 'id,name' CSV *or* a FreeSurfer/LPBA40/tzo116plus-style label file:
    whitespace- or tab-delimited, no header, columns  id  "name"  R G B A  (color columns ignored),
    e.g.:  21  "L_superior_frontal_gyrus"  255 128 128 255"""
    lut = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[,\t ]+", line) if p != ""]
        if len(parts) < 2:
            continue
        if parts[0].strip().lower() == "id":     # header row of a plain "id,name" CSV
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        lut[idx] = parts[1].strip().strip('"').strip("'")
    return lut


# ============================================================================ regions: SRI24 atlas or block fallback
def load_region_scheme(Midx, shape, atlas_full, lut_path, min_vox):
    """`atlas_full`: pre-loaded, already-reoriented/resampled/cropped label volume (see
    preprocess_atlas), same shape as the data grid; or None to fall back to the block grid.
    Returns: lab (per common-mask-voxel region index, -1 = excluded), names (list), ids (original
    atlas ids, for re-use when painting a stat map back into a full volume), atlas_full (3D int array
    or None), used_atlas (bool)."""
    if atlas_full is not None:
        if atlas_full.shape != shape:
            raise SystemExit(f"atlas shape {atlas_full.shape} != data grid {shape} even after "
                              f"reorient/resample/crop -- check --atlas_axcodes / --atlas_spacing.")
        lab_full = atlas_full
        lut = {} if lut_path is None else load_lut(lut_path)
        lab_masked = lab_full.reshape(-1)[Midx]
        uniq = np.array(sorted(i for i in np.unique(lab_masked) if i > 0))
        counts = np.array([(lab_masked == u).sum() for u in uniq])
        keep = uniq[counts >= min_vox]
        remap = {int(u): i for i, u in enumerate(keep)}
        lab = np.array([remap.get(int(v), -1) for v in lab_masked])
        names = [lut.get(int(u), f"region_{int(u)}") for u in keep]
        print(f"[regions] SRI24 atlas: {len(keep)}/{len(uniq)} regions kept (>= {min_vox} vox); "
              f"{'LUT names loaded' if lut else 'no LUT given, using region_<id> names'}")
        # figures paint a stat map by looking up region_stat_volume(values, lab_full_seq), which expects
        # lab_full_seq to hold each *kept* region's 1-indexed position in `names` (0 = background/dropped)
        # -- NOT the atlas's own (arbitrary, non-contiguous) label ids. Remap the full-res volume too.
        id_to_seq = np.zeros(int(lab_full.max()) + 1, np.int64)
        for u, i in remap.items():
            id_to_seq[u] = i + 1
        lab_full_seq = id_to_seq[np.clip(lab_full, 0, None)]
        return lab, names, keep.tolist(), lab_full_seq, True
    # ---- fallback: anatomy-free cubic grid (no atlas available) ----
    print("[regions] no --atlas given -> falling back to anatomy-free 16-voxel block grid "
          "(cannot be matched to anatomical literature)")
    coords = np.stack(np.unravel_index(Midx, shape), 1)
    k = coords // BLOCK_FALLBACK
    dims = k.max(0) + 1
    code = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    uniq, inv = np.unique(code, return_inverse=True)
    inv = inv.ravel()
    keep = np.flatnonzero(np.bincount(inv, minlength=len(uniq)) >= min_vox)
    remap = -np.ones(len(uniq), int)
    remap[keep] = np.arange(len(keep))
    names = []
    for u in uniq[keep]:
        kz = u % dims[2]; ky = (u // dims[2]) % dims[1]; kx = u // (dims[2] * dims[1])
        names.append(f"blk_x{kx}_y{ky}_z{kz}")
    lab = remap[inv]
    # build a full-volume label array so figures can still paint a stat map
    lab_full = np.full(shape, -1, np.int64)
    lab_full.reshape(-1)[Midx] = np.where(lab >= 0, lab, -1)
    return lab, names, list(range(len(names))), lab_full + 1, False   # +1 so 0 means background like an atlas


# ============================================================================ PART 1: MCI vs healthy on Res
def group_test_by_region(Res, names, is_h, is_m):
    recs = []
    for r, nm in enumerate(names):
        a, b = Res[is_h, r], Res[is_m, r]
        p_w = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
        p_m, auc = mwu(b, a)
        recs.append(dict(region=nm, resid_healthy=a.mean(), resid_mci=b.mean(),
                         diff_mci_minus_healthy=b.mean() - a.mean(),
                         cohend=float((b.mean() - a.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2 + 1e-12)),
                         p_welch=p_w, p_mannwhitney=p_m, auc_mci_gt_healthy=auc))
    df = pd.DataFrame(recs)
    df["q_welch_fdr"] = fdr_bh(df.p_welch.values)
    df["q_mwu_fdr"] = fdr_bh(df.p_mannwhitney.values)
    return df


def subject_normative_scores(Res, is_h, is_m, ids):
    Z = loo_z(Res, Res, is_h)
    thr = 1.96
    out = pd.DataFrame(dict(subject=ids, group=np.where(is_m, "mci", "healthy"),
                            mean_signed_z=np.nanmean(Z, 1), mean_abs_z=np.nanmean(np.abs(Z), 1),
                            frac_abs_z_gt_1p96=np.nanmean(np.abs(Z) > thr, 1)))
    return out


# ============================================================================ PART 2: T1 control
def t1_controlled_residual(Res, T1feat, is_h):
    """Fit Res ~ T1feat on healthy subjects ONLY (per region), then subtract that healthy-normative
    prediction from every subject's Res. What's left is the part of the residual T1 (as fit on
    healthy data) does NOT predict."""
    n_regions = Res.shape[1]
    ctrl = np.empty_like(Res)
    slope = np.empty(n_regions)
    for r in range(n_regions):
        x, y = T1feat[is_h, r], Res[is_h, r]
        if np.std(x) > 1e-8:
            b, a = np.polyfit(x, y, 1)
        else:
            b, a = 0.0, float(y.mean())
        slope[r] = b
        ctrl[:, r] = Res[:, r] - (a + b * T1feat[:, r])
    return ctrl, slope


# ============================================================================ figures
def region_stat_volume(stat_per_region, lab_full):
    """lab_full: 3D array of region id (1-indexed position in `names`, 0 = background/excluded)."""
    lut = np.full(lab_full.max() + 1, np.nan)
    lut[1:len(stat_per_region) + 1] = stat_per_region
    return lut[lab_full]


def _edge_mask(bool_slice):
    """Pixels sitting on the border of a True/False region -- used for the brain outline and for
    ringing statistically-significant regions, NOT for outlining every single atlas region (with
    100+ small regions that turns into a solid black grid and becomes unreadable)."""
    b = np.zeros(bool_slice.shape, bool)
    b[:-1, :] |= bool_slice[:-1, :] != bool_slice[1:, :]
    b[1:, :] |= bool_slice[:-1, :] != bool_slice[1:, :]
    b[:, :-1] |= bool_slice[:, :-1] != bool_slice[:, 1:]
    b[:, 1:] |= bool_slice[:, :-1] != bool_slice[:, 1:]
    return b


def _region_rgba(stat_slice, lab_slice, cmap, norm):
    """White = no atlas label here (outside the brain). Light gray = the atlas has a label here,
    but that region has no value (dropped -- too few voxels, or outside the common cross-subject
    mask). Colored = the region's value. Only the outer brain outline is drawn in black; individual
    regions are NOT outlined against each other (with 100+ small regions that would turn into a
    solid black grid)."""
    rgba = np.ones(stat_slice.shape + (4,))
    has_label = lab_slice > 0
    has_stat = has_label & np.isfinite(stat_slice)
    rgba[has_label & ~has_stat] = (0.82, 0.82, 0.82, 1.0)
    rgba[has_stat] = cmap(norm(stat_slice[has_stat]))
    rgba[_edge_mask(has_label)] = (0.25, 0.25, 0.25, 1.0)
    return rgba


def _brain_bbox(lab_full):
    """Tight (x,y) bounding box (shared across all slices) and the z-range that actually contains
    labeled voxels, so slices aren't mostly empty margin."""
    nz_any = lab_full > 0
    xs = np.flatnonzero(nz_any.any(axis=(1, 2)))
    ys = np.flatnonzero(nz_any.any(axis=(0, 2)))
    zs = np.flatnonzero(nz_any.any(axis=(0, 1)))
    pad = 2
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, lab_full.shape[0])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, lab_full.shape[1])
    return (x0, x1), (y0, y1), (zs.min(), zs.max())


def slice_mosaic(fig_ax_row, lab_full, stat, n_slices, vmax, bbox, sig_mask=None, cmap_name="RdBu_r"):
    (x0, x1), (y0, y1), (z0, z1) = bbox
    zs = np.linspace(z0 + 0.06 * (z1 - z0), z1 - 0.06 * (z1 - z0), n_slices).astype(int)
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(-vmax, vmax)
    for ax, z in zip(fig_ax_row, zs):
        lab_s = lab_full[x0:x1, y0:y1, z].T
        stat_s = stat[x0:x1, y0:y1, z].T
        ax.imshow(_region_rgba(stat_s, lab_s, cmap, norm), origin="lower", interpolation="nearest")
        if sig_mask is not None:
            sig_s = sig_mask[x0:x1, y0:y1, z].T
            if sig_s.any():
                # diagonal hatching over the significant region(s) -- visible regardless of the
                # region's own fill color, unlike a thin outline
                ax.contourf(sig_s.astype(float), levels=[0.5, 1.5], hatches=["////"], colors="none")
        ax.set_xticks([]); ax.set_yticks([])
    return plt.cm.ScalarMappable(cmap=cmap, norm=norm)


PLAIN_LABEL = {"mu": "Stiffness", "dr": "Damping ratio"}


def make_all_figures(out, results, lab_full, Midx, shape):
    colors = {"healthy": "tab:blue", "mci": "tab:red"}
    bbox = _brain_bbox(lab_full)

    # ---- Fig 1 ----
    # No prose in the figure itself -- see the chat reply / your own caption for what
    # gray / the ring / etc. mean. Only short row/column labels, a colorbar, and numbers.
    n_slices = 8
    for ch in CH:
        raw = results[ch]["region_raw"]
        ctl = results[ch]["region_ctrl"]
        fig, axes = plt.subplots(2, n_slices, figsize=(1.7 * n_slices, 4.0))
        for row, (df, lbl) in enumerate([(raw, "Raw"), (ctl, "T1-controlled")]):
            statvol = region_stat_volume(df["diff_mci_minus_healthy"].values, lab_full)
            sig = region_stat_volume((df["q_welch_fdr"].values < 0.05).astype(float), lab_full) > 0.5
            vmax = np.nanpercentile(np.abs(statvol), 98) or 1e-6
            im = slice_mosaic(axes[row], lab_full, statvol, n_slices, vmax, bbox, sig_mask=sig)
            axes[row, 0].set_ylabel(lbl, fontsize=9)
        fig.suptitle(PLAIN_LABEL[ch], fontsize=11)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
        cbar.set_label("MCI − healthy", fontsize=8)
        fig.savefig(out / f"fig1_region_map_{ch}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    # ---- Fig 2 ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for col, ch in enumerate(CH):
        for row, (key, lbl) in enumerate([("region_raw", "Raw"), ("region_ctrl", "T1-controlled")]):
            df = results[ch][key].copy()
            df["absdiff"] = df["diff_mci_minus_healthy"].abs()
            top = df.sort_values("absdiff", ascending=False).head(15)
            cols = ["#d62728" if q < 0.05 else "#7f7f7f" for q in top["q_welch_fdr"]]
            ax = axes[row, col]
            ax.barh(top["region"], top["diff_mci_minus_healthy"], color=cols)
            ax.axvline(0, color="k", lw=0.8)
            ax.invert_yaxis()
            ax.set_title(f"{PLAIN_LABEL[ch]} – {lbl}", fontsize=10)
            ax.set_xlabel("MCI − healthy", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig2_top_regions_bar.png", dpi=170)
    plt.close(fig)

    # ---- Fig 3 ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, ch in zip(axes, CH):
        d = results[ch]["subject_scores"]
        raw = [d[(d.group == g)]["mean_signed_z"].values for g in ("healthy", "mci")]
        vp = ax.violinplot(raw, showmedians=True)
        for pc, g in zip(vp["bodies"], ("healthy", "mci")):
            pc.set_facecolor(colors[g]); pc.set_alpha(.6)
        ax.set_xticks([1, 2]); ax.set_xticklabels(["healthy", "mci"])
        ax.set_ylabel("z")
        ax.set_title(PLAIN_LABEL[ch])
        p = results[ch]["group_p_signed_z"]
        ax.text(0.5, 0.02, f"p = {p:.3g}", transform=ax.transAxes, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig3_whole_brain_group.png", dpi=170)
    plt.close(fig)


# ============================================================================ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--healthy_dir", required=True)
    p.add_argument("--mci_dir", required=True)
    p.add_argument("--atlas", help="SRI24-space region-label NIfTI, in its native resolution/orientation "
                                  "(e.g. the stock tzo116plus/LPBA40 volume) -- auto reoriented/resampled/cropped")
    p.add_argument("--atlas_lut", help="CSV with columns id,name, OR a raw label-list text file "
                                       "(id \"name\" R G B A, whitespace/tab-delimited) matching --atlas label values")
    p.add_argument("--atlas_axcodes", default="RAI", help="orientation your T1/MRE pipeline used (MONAI Orientationd axcodes)")
    p.add_argument("--atlas_spacing", type=float, default=1.0, help="isotropic voxel size (mm) your pipeline resampled to")
    p.add_argument("--out_dir", default="mci_eval_out")
    p.add_argument("--erode", type=int, default=2)
    p.add_argument("--min_dice", type=float, default=0.85)
    p.add_argument("--min_vox_per_region", type=int, default=MIN_VOX_PER_REGION)
    p.add_argument("--max_subjects", type=int, help="debug: cap subjects per group")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    subs = discover(a.healthy_dir, "healthy") + discover(a.mci_dir, "mci")

    # ---- DEBUG: what got loaded for one MCI subject's mu channel ----
    _mci_dbg = [s for s in subs if s["group"] == "mci"]
    if _mci_dbg:
        _s = _mci_dbg[0]
        print(f"[DEBUG] mci subject: {_s['id']}")
        print(f"[DEBUG] t1:     {_s['t1']}")
        print(f"[DEBUG] gt mu:  {_s['gt']['mu']}")
        print(f"[DEBUG] gt dr:  {_s['gt']['dr']}")
        print(f"[DEBUG] syn mu (n={len(_s['syn']['mu'])}): {_s['syn']['mu']}")
        print(f"[DEBUG] syn dr (n={len(_s['syn']['dr'])}): {_s['syn']['dr']}")
        _gt_mu_img = load(_s["gt"]["mu"])
        _syn_mu_img = load(_s["syn"]["mu"][0])
        print(f"[DEBUG] gt mu array:  mean={np.nanmean(_gt_mu_img):.3f} std={np.nanstd(_gt_mu_img):.3f} "
              f"min={np.nanmin(_gt_mu_img):.3f} max={np.nanmax(_gt_mu_img):.3f}")
        print(f"[DEBUG] syn mu[0] array: mean={np.nanmean(_syn_mu_img):.3f} std={np.nanstd(_syn_mu_img):.3f} "
              f"min={np.nanmin(_syn_mu_img):.3f} max={np.nanmax(_syn_mu_img):.3f}")
        print(f"[DEBUG] gt mu == syn mu[0] (identical array)? {np.allclose(_gt_mu_img, _syn_mu_img, equal_nan=True)}")

        # how much of the volume is actually contaminated, vs. a few stray voxels?
        for pct in (50, 95, 99, 99.9, 99.99):
            print(f"[DEBUG] gt mu[{pct} pctile] = {np.nanpercentile(_gt_mu_img, pct):.3f}")
        n_extreme = int(np.nansum(_gt_mu_img > 10000))
        n_total = int(np.isfinite(_gt_mu_img).sum())
        print(f"[DEBUG] gt mu voxels > 10000: {n_extreme} / {n_total} ({100*n_extreme/max(n_total,1):.4f}%)")

    # ---- compare against one HEALTHY subject's gt mu, same checks ----
    _h_dbg = [s for s in subs if s["group"] == "healthy"]
    if _h_dbg:
        _hs = _h_dbg[0]
        _gt_mu_h = load(_hs["gt"]["mu"])
        print(f"[DEBUG] healthy subject: {_hs['id']}")
        print(f"[DEBUG] gt mu (healthy) array: mean={np.nanmean(_gt_mu_h):.3f} std={np.nanstd(_gt_mu_h):.3f} "
              f"min={np.nanmin(_gt_mu_h):.3f} max={np.nanmax(_gt_mu_h):.3f}")
        for pct in (50, 95, 99, 99.9, 99.99):
            print(f"[DEBUG] gt mu healthy[{pct} pctile] = {np.nanpercentile(_gt_mu_h, pct):.3f}")
        n_extreme_h = int(np.nansum(_gt_mu_h > 10000))
        n_total_h = int(np.isfinite(_gt_mu_h).sum())
        print(f"[DEBUG] gt mu healthy voxels > 10000: {n_extreme_h} / {n_total_h} "
              f"({100*n_extreme_h/max(n_total_h,1):.4f}%)")
    # ---- END DEBUG ----

    if a.max_subjects:
        subs = [s for g in ("healthy", "mci") for s in [x for x in subs if x["group"] == g][:a.max_subjects]]

    if a.max_subjects:
        subs = [s for g in ("healthy", "mci") for s in [x for x in subs if x["group"] == g][:a.max_subjects]]
    subs, M, shape, qc = common_mask(subs, a.erode, a.min_dice)
    qc.to_csv(out / "subject_qc.csv", index=False)
    if M is None:
        raise SystemExit(
            f"Every subject failed registration QC (mask Dice < --min_dice={a.min_dice}) -- see the "
            f"[QC] line above for the actual min/median/max Dice, and subject_qc.csv (mask_dice, "
            f"mask_voxels columns) for per-subject detail. Two likely causes:\n"
            f"  1. --min_dice is stricter than your real registration quality warrants -- try lowering "
            f"it (e.g. --min_dice 0.5 or --min_dice 0) and see if the numbers look reasonable.\n"
            f"  2. mask_voxels is ~0 for (many) subjects -- that means t1>0 & mu_gt>0 & dr_gt>0 was "
            f"empty, which usually means a wrong/empty file got loaded (check units, check the file "
            f"actually has nonzero brain voxels) rather than a real registration problem.")
    Midx = np.flatnonzero(M.ravel())
    print(f"[info] {len(subs)} subjects retained, {len(Midx)} common voxels")
    if len(Midx) < 20000:
        raise SystemExit("Common mask is tiny -> check registration QC / lower --min_dice / --erode.")

    ids = [s["id"] for s in subs]
    grp = np.array([s["group"] for s in subs])
    is_h, is_m = grp == "healthy", grp == "mci"
    if is_h.sum() < 4 or is_m.sum() < 4:
        raise SystemExit("Need >= 4 subjects in each of healthy and mci.")

    T1, G, S = load_all(subs, Midx, shape)

    atlas_arr = preprocess_atlas(a.atlas, shape, a.atlas_axcodes, a.atlas_spacing) if a.atlas else None
    lab, names, ids_kept, lab_full, used_atlas = load_region_scheme(Midx, shape, atlas_arr, a.atlas_lut, a.min_vox_per_region)
    print(f"[regions] {len(names)} regions in use ({'SRI24 atlas' if used_atlas else 'block grid fallback'})")

    results = {}
    RT1 = region_means(T1, lab, len(names))     # T1 is channel-independent: one region-feature matrix, shared
    for ch in CH:
        RG = region_means(G[ch], lab, len(names))
        RS = region_means(S[ch], lab, len(names))
        Res = RG - RS

        region_raw = group_test_by_region(Res, names, is_h, is_m)
        Res_ctrl, slope = t1_controlled_residual(Res, RT1, is_h)
        region_ctrl = group_test_by_region(Res_ctrl, names, is_h, is_m)
        region_ctrl["t1_slope_fit_on_healthy"] = np.repeat(slope, 1)[:len(region_ctrl)]  # aligned by region order

        scores = subject_normative_scores(Res, is_h, is_m, ids)
        p_signed, _ = mwu(scores[scores.group == "mci"].mean_signed_z, scores[scores.group == "healthy"].mean_signed_z)

        region_raw.insert(0, "channel", ch)
        region_ctrl.insert(0, "channel", ch)
        region_raw.to_csv(out / f"region_residuals_raw_{ch}.csv", index=False)
        region_ctrl.to_csv(out / f"region_residuals_t1controlled_{ch}.csv", index=False)
        scores.insert(0, "channel", ch)
        scores.to_csv(out / f"subject_scores_{ch}.csv", index=False)

        results[ch] = dict(region_raw=region_raw, region_ctrl=region_ctrl, subject_scores=scores,
                           group_p_signed_z=p_signed)
        print(f"[{ch}] whole-set region test: {int((region_raw.q_welch_fdr < 0.05).sum())}/{len(names)} "
              f"regions FDR-significant raw, {int((region_ctrl.q_welch_fdr < 0.05).sum())}/{len(names)} after T1 control")

    make_all_figures(out, results, lab_full, Midx, shape)
    print(f"\nAll figures and CSVs written to {out.resolve()}")


if __name__ == "__main__":
#python3 scripts/analysis/mci_analaysis.py  --healthy_dir /lustre/scratch/bakerh/mre_synthetic_complete_dataset/test/ --mci_dir /lustre/scratch/bakerh/data/mci_mre_new/ --atlas /lustre/scratch/bakerh/tzo116plus.nii --atlas_lut /lustre/scratch/bakerh/SRI24-tzo116plus.txt 
    p = argparse.ArgumentParser(description="")
    p.add_argument("--healthy_dir", required=True)
    p.add_argument("--mci_dir", required=True)
    p.add_argument("--atlas", help="SRI24-space region-label NIfTI, in its native resolution/orientation "
                                  "(e.g. the stock tzo116plus/LPBA40 volume) -- auto reoriented/resampled/cropped")
    p.add_argument("--atlas_lut", help="CSV with columns id,name, OR a raw label-list text file "
                                       "(id \"name\" R G B A, whitespace/tab-delimited) matching --atlas label values")
    main()