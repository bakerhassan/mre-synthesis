import os
import re
import traceback

import numpy as np
import ants
import antspynet
import matplotlib
matplotlib.use("Agg")                     # headless (cluster) backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SEED = 42


# ---------------------------------------------------------------------------
# Subject selection
# ---------------------------------------------------------------------------
def _subject_number(subj_id):
    """
    CODEX_0102_01 -> 102 (None if no CODEX number is found).
    Tolerant of prefixes/case/separators: sub-CODEX_0102_01, codex-0102-01, CODEX_0102.
    """
    m = re.search(r"CODEX[_-]?(\d+)", subj_id, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def _as_ranges(subject_range):
    """None, (a, b) or [(a, b), (c, d), ...] -> list of (a, b) tuples (or None)."""
    if subject_range is None:
        return None
    if len(subject_range) == 2 and all(isinstance(v, int) for v in subject_range):
        return [tuple(subject_range)]
    return [tuple(r) for r in subject_range]


def _in_range(subj_id, subject_range):
    """True if no range is given, or the CODEX number is within ANY range (inclusive)."""
    ranges = _as_ranges(subject_range)
    if ranges is None:
        return True
    n = _subject_number(subj_id)
    return n is not None and any(a <= n <= b for a, b in ranges)


def _range_label(subject_range):
    """[(61, 98), (102, 107)] -> '0061-0098_0102-0107'."""
    return "_".join(f"{a:04d}-{b:04d}" for a, b in _as_ranges(subject_range))


# ---------------------------------------------------------------------------
# QC PDF
# ---------------------------------------------------------------------------
def _mid_sagittal(img):
    """
    Middle sagittal slice as (rows=inferior->superior, cols=posterior->anterior),
    so with origin='lower' it displays superior-up / anterior-right.
    Uses the direction matrix directly (ITK physical space is LPS:
    +x = left, +y = posterior, +z = superior), so it works for any orientation.
    """
    arr = img.numpy()
    D = np.array(img.direction)              # column j = physical direction of array axis j
    lr = int(np.argmax(np.abs(D[0, :])))
    ap = int(np.argmax(np.abs(D[1, :])))
    si = int(np.argmax(np.abs(D[2, :])))
    sl = np.take(arr, arr.shape[lr] // 2, axis=lr)
    rem = [a for a in range(3) if a != lr]
    sl = sl if rem == [ap, si] else sl.T
    if D[1, ap] > 0:                         # index increases posteriorly -> flip
        sl = sl[::-1, :]
    if D[2, si] < 0:                         # index increases inferiorly -> flip
        sl = sl[:, ::-1]
    return sl.T                              # rows = I->S, cols = P->A


def _robust_range(sl):
    vals = sl[sl > 0]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    if hi <= lo:                             # constant/degenerate image
        lo, hi = 0.0, float(vals.max())
    return lo, hi


def make_qc_pdf(output_base_dir, pdf_path, subjects_per_page=10, subject_range=None):
    """
    QC PDF: mid-sagittal slice of final t1 / mu / dr in atlas space.
    One row per subject (T1 | mu | DR), `subjects_per_page` rows per page.
    subject_range: optional CODEX number range(s), inclusive: (a, b) or [(a, b), ...].
    """
    subj_ids = sorted(
        d for d in os.listdir(output_base_dir)
        if _in_range(d, subject_range)
        and all(os.path.exists(os.path.join(output_base_dir, d, f))
                for f in ("t1.nii.gz", "mu.nii.gz", "dr.nii.gz"))
    )
    if not subj_ids:
        print("[QC] No completed subjects found; PDF not written.")
        return

    cols = [("t1.nii.gz", "T1", "gray"),
            ("mu.nii.gz", "Stiffness (mu)", "viridis"),
            ("dr.nii.gz", "Damping ratio", "magma")]

    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(subj_ids), subjects_per_page):
            page = subj_ids[start:start + subjects_per_page]
            fig, axes = plt.subplots(subjects_per_page, 3,
                                     figsize=(8.5, 11), squeeze=False)
            for r in range(subjects_per_page):
                for c in range(3):
                    axes[r, c].axis("off")
                if r >= len(page):
                    continue
                sid = page[r]
                for c, (fname, title, cmap) in enumerate(cols):
                    ax = axes[r, c]
                    try:
                        sl = _mid_sagittal(ants.image_read(
                            os.path.join(output_base_dir, sid, fname)))
                        vmin, vmax = _robust_range(sl)
                        ax.imshow(sl, cmap=cmap, vmin=vmin, vmax=vmax,
                                  origin="lower", aspect="equal",
                                  interpolation="nearest")
                    except Exception as e:
                        ax.text(0.5, 0.5, f"read error\n{e}", ha="center",
                                va="center", fontsize=5, transform=ax.transAxes)
                    if r == 0:
                        ax.set_title(title, fontsize=9)
                axes[r, 0].text(-0.05, 0.5, sid, rotation=90, ha="right",
                                va="center", fontsize=7,
                                transform=axes[r, 0].transAxes)
            fig.suptitle(f"Mid-sagittal QC  (subjects {start + 1}-"
                         f"{start + len(page)} of {len(subj_ids)})", fontsize=10)
            fig.tight_layout(rect=(0.03, 0, 1, 0.97))
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"[QC] Wrote {pdf_path} ({len(subj_ids)} subjects)")


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
def extract_brain(t1):
    """N4-correct and skull-strip in NATIVE space. Returns (t1_n4, binary_mask)."""
    t1_n4 = ants.n4_bias_field_correction(t1)

    prob = antspynet.utilities.brain_extraction(t1_n4, modality="t1")
    # brain_extraction returns a PROBABILITY map, not a mask -> threshold it
    mask = ants.threshold_image(prob, 0.5, 1.0e9, 1, 0)
    mask = ants.iMath(mask, "GetLargestComponent")
    mask = ants.iMath(mask, "FillHoles")
    return t1_n4, mask


def qc_mask(mask_atlas, mask_native, subj_id):
    """Flag likely cerebellum loss: mask touching the atlas grid edge, or small brain volume."""
    arr = mask_atlas.numpy() > 0
    edges = {
        "x-": arr[0].any(), "x+": arr[-1].any(),
        "y-": arr[:, 0].any(), "y+": arr[:, -1].any(),
        "z-": arr[:, :, 0].any(), "z+": arr[:, :, -1].any(),
    }
    touching = [k for k, v in edges.items() if v]
    vox_ml = np.prod(mask_native.spacing) / 1000.0
    vol_ml = (mask_native.numpy() > 0).sum() * vox_ml

    if touching:
        print(f"[QC WARN] {subj_id}: brain mask touches atlas grid edge {touching} "
              f"-> probable FOV clipping (check cerebellum)")
    if vol_ml < 1000:
        print(f"[QC WARN] {subj_id}: native brain mask only {vol_ml:.0f} mL "
              f"-> extraction may have dropped cerebellum/brainstem")
    print(f"[QC] {subj_id}: native brain volume {vol_ml:.0f} mL")


def estimate_mre_scale(mu, mask_native):
    """
    Ratio (true size / header size) of the MRE map, from IN-PLANE brain extents.

    The MRE slab often misses the top/bottom of the brain, so only the in-plane
    (LR, AP) extents are compared. Assumes an axial MRE (array axes 0, 1 in-plane).
    ~2.0 means the header voxel size is half the true one. Reads slightly high
    (a few %) because the inversion mask is a bit tighter than the T1 mask.
    """
    def extent_mm(img):
        idx = np.argwhere(img.numpy() > 0)
        return (idx.max(0) - idx.min(0) + 1) * np.array(img.spacing)

    mu_ext, t1_ext = extent_mm(mu), extent_mm(mask_native)
    D = np.array(mask_native.direction)
    lr = int(np.argmax(np.abs(D[0, :])))
    ap = int(np.argmax(np.abs(D[1, :])))
    t1_inplane = np.sort([t1_ext[lr], t1_ext[ap]])
    mu_inplane = np.sort(mu_ext[:2])
    return float(np.mean(t1_inplane / mu_inplane))


def rescale_spacing(img, factor=None, spacing_mm=None):
    """Copy of img with corrected voxel size in the header (voxel data untouched)."""
    out = img.clone()
    if spacing_mm is not None:
        out.set_spacing(tuple([float(spacing_mm)] * img.dimension))
    else:
        out.set_spacing(tuple(float(s) * factor for s in img.spacing))
    return out


def register_and_warp_all(t1_path, mu_path, dr_path, sri_path, output_dir,
                          mag_path=None, register_mre=True,
                          fix_mre_spacing=False, mre_spacing_mm=None):
    """
    T1 -> SRI24 (affine, brain-only), MRE -> T1 (rigid, once), then warp mu/dr
    to atlas in a single composed resampling.

    mag_path: optional MRE magnitude image (same space as mu/dr). Strongly
              preferred over mu as the registration target if available.
    register_mre: if False, skip MRE->T1 and rely on header (scanner) alignment.
                  Fine for same-session data with little motion.
    fix_mre_spacing: correct a wrong voxel size in the mu/dr(/mag) headers
                     (maps come out shrunk). Only set for subjects known to need it.
    mre_spacing_mm: true isotropic MRE voxel size (mm) if known; otherwise the
                    correction factor is estimated from the data and logged.
    """
    os.makedirs(output_dir, exist_ok=True)
    subj_id = os.path.basename(os.path.normpath(output_dir))

    t1 = ants.image_read(t1_path)
    sri = ants.image_read(sri_path)      # SRI24 T1 is skull-stripped
    mu = ants.image_read(mu_path)
    dr = ants.image_read(dr_path)

    # 1) Brain extraction in native space (full FOV, nothing clipped yet)
    print(f"[INFO] {subj_id}: N4 + brain extraction (native space)")
    t1_n4, mask_native = extract_brain(t1)
    t1_brain = t1_n4 * mask_native

    # 1b) Fix MRE voxel size (header) for subjects known to be mis-scaled
    mag = ants.image_read(mag_path) if mag_path else None
    if fix_mre_spacing:
        old = np.round(mu.spacing, 3)
        if mre_spacing_mm:
            kw, how = {"spacing_mm": mre_spacing_mm}, "given"
        else:
            scale = estimate_mre_scale(mu, mask_native)
            kw, how = {"factor": scale}, f"estimated scale {scale:.2f}"
        mu, dr = rescale_spacing(mu, **kw), rescale_spacing(dr, **kw)
        if mag is not None and mag.shape == mu.shape:   # same grid -> same fix
            mag = rescale_spacing(mag, **kw)
        print(f"[FIX] {subj_id}: MRE spacing {old} -> "
              f"{np.round(mu.spacing, 3)} mm ({how})")

    # 2) Brain-only T1 -> skull-stripped atlas
    print(f"[INFO] {subj_id}: registering T1 brain -> SRI24 (Affine)")
    reg_t1 = ants.registration(fixed=sri, moving=t1_brain,
                               type_of_transform="Affine", random_seed=SEED)

    # 3) MRE -> T1
    if register_mre:
        # ONE rigid registration shared by mu and dr (same acquisition, same space)
        mre_ref = mag if mag is not None else mu
        print(f"[INFO] {subj_id}: registering MRE "
              f"({'magnitude' if mag is not None else 'mu'}) -> T1 (Rigid)")
        reg_mre = ants.registration(fixed=t1_brain, moving=mre_ref,
                                    type_of_transform="Rigid", mask=mask_native,
                                    random_seed=SEED)
        # Compose: ANTs applies the list last-to-first (MRE->T1, then T1->atlas).
        # Single interpolation for mu/dr.
        mre_to_atlas = reg_t1["fwdtransforms"] + reg_mre["fwdtransforms"]
    else:
        # Same-session data: trust scanner coordinates (headers) for MRE<->T1
        print(f"[INFO] {subj_id}: skipping MRE->T1 registration (header alignment)")
        mre_to_atlas = reg_t1["fwdtransforms"]

    # Carry the native mask to atlas space instead of re-extracting
    mask_atlas = ants.apply_transforms(fixed=sri, moving=mask_native,
                                       transformlist=reg_t1["fwdtransforms"],
                                       interpolator="genericLabel")

    t1_atlas = ants.apply_transforms(fixed=sri, moving=t1_n4,
                                     transformlist=reg_t1["fwdtransforms"],
                                     interpolator="linear")
    mu_atlas = ants.apply_transforms(fixed=sri, moving=mu,
                                     transformlist=mre_to_atlas,
                                     interpolator="linear")
    dr_atlas = ants.apply_transforms(fixed=sri, moving=dr,
                                     transformlist=mre_to_atlas,
                                     interpolator="linear")

    ants.image_write(t1_atlas * mask_atlas, os.path.join(output_dir, "t1.nii.gz"))
    ants.image_write(mu_atlas * mask_atlas, os.path.join(output_dir, "mu.nii.gz"))
    ants.image_write(dr_atlas * mask_atlas, os.path.join(output_dir, "dr.nii.gz"))

    qc_mask(mask_atlas, mask_native, subj_id)
    print(f"[DONE] {subj_id}: outputs in {output_dir}\n")


def process_dataset(root_dir, sri_path, output_base_dir, register_mre=True,
                    subject_range=None, mre_fix_range=None, mre_spacing_mm=None):
    """
    Each subject folder must contain t1.nii, mu.nii, dr.nii (mag.nii optional).
    subject_range: optional CODEX number range(s), inclusive: (102, 107) or a list
                   [(61, 98), (102, 107)]. Only those subjects are processed. None = all.
    mre_fix_range: optional CODEX number range(s), same format, whose MRE voxel
                   size gets corrected (shrunk maps). None = no correction.
    mre_spacing_mm: true MRE voxel size for those subjects, if known.
    """
    subject_dirs = sorted(
        os.path.join(root_dir, d) for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d)) and _in_range(d, subject_range)
    )
    scope = f" (CODEX {_range_label(subject_range)})" if subject_range else ""
    print(f"[INFO] Found {len(subject_dirs)} subject folders in {root_dir}{scope}")
    if not subject_dirs:
        all_dirs = sorted(d for d in os.listdir(root_dir)
                          if os.path.isdir(os.path.join(root_dir, d)))
        nums = [n for n in (_subject_number(d) for d in all_dirs) if n is not None]
        print(f"[WARN] No folders matched. {len(all_dirs)} folders in {root_dir}, "
              f"{len(nums)} with a CODEX number"
              + (f" (range {min(nums)}-{max(nums)})" if nums else "")
              + f". Examples: {all_dirs[:5]}")

    for subj_path in subject_dirs:
        subj_id = os.path.basename(subj_path)
        t1_path = os.path.join(subj_path, "t1.nii")
        mu_path = os.path.join(subj_path, "mu.nii")
        dr_path = os.path.join(subj_path, "dr.nii")
        mag_path = os.path.join(subj_path, "mag.nii")
        output_dir = os.path.join(output_base_dir, subj_id)

        if not all(os.path.exists(p) for p in (t1_path, mu_path, dr_path)):
            print(f"[SKIP] Missing files in: {subj_id}")
            continue

        try:
            register_and_warp_all(
                t1_path, mu_path, dr_path, sri_path, output_dir,
                mag_path=mag_path if os.path.exists(mag_path) else None,
                register_mre=register_mre,
                fix_mre_spacing=(mre_fix_range is not None
                                 and _in_range(subj_id, mre_fix_range)),
                mre_spacing_mm=mre_spacing_mm,
            )
        except Exception:
            print(f"[ERROR] Failed on {subj_id}:")
            traceback.print_exc()


if __name__ == "__main__":
    # root_dir = "/work/cniel/mci_data/"
    root_dir = "/work/cniel/mre_data/CODEX_Subset"
    sri_path = "/lustre/scratch/bakerh/T1_brain.nii"   # SRI24 T1 (skull-stripped)
    # output_base_dir = "/lustre/scratch/bakerh/mci_preprocessed2"
    output_base_dir = "/lustre/scratch/bakerh/mre_preprocessed"

    # True  -> rigid MRE->T1 correction (uses mag.nii if present, else mu)
    # False -> trust scanner headers (same-session scans that already overlap)
    REGISTER_MRE = True

    # Which subjects to process. None -> all.
    # One range (102, 107) or several [(61, 98), (102, 107)], inclusive.
    SUBJECT_RANGE = [(61, 98), (102, 107)]

    # Subjects whose MRE maps come out shrunk (wrong voxel size in the header).
    # Same format. None -> no correction for anyone.
    MRE_FIX_RANGE = [(61, 98), (102, 107)]
    # True MRE voxel size (mm) for those subjects if known, e.g. 2.0.
    # None -> estimated per subject and printed as a [FIX] line.
    MRE_SPACING_MM = None

    process_dataset(root_dir, sri_path, output_base_dir,
                    register_mre=REGISTER_MRE, subject_range=SUBJECT_RANGE,
                    mre_fix_range=MRE_FIX_RANGE, mre_spacing_mm=MRE_SPACING_MM)

    # QC: mid-sagittal T1 / mu / DR, 10 subjects per page.
    # With a range, writes a separate PDF so the full-cohort one isn't overwritten.
    pdf_name = ("qc_sagittal.pdf" if SUBJECT_RANGE is None else
                f"qc_sagittal_{_range_label(SUBJECT_RANGE)}.pdf")
    make_qc_pdf(output_base_dir, os.path.join(output_base_dir, pdf_name),
                subjects_per_page=10, subject_range=SUBJECT_RANGE)