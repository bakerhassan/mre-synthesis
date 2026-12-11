import os
import re
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import ants
import antspynet
import matplotlib
matplotlib.use("Agg")                     # headless (cluster) backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


SEED = 42

# ANTsPyNet brain-extraction network per IXI modality.
# There is no PD-specific network; the T2 network is the closest contrast,
# so check PD subjects carefully in the QC PDF.
EXTRACTION_MODEL = {"T1": "t1", "T2": "t2", "PD": "t2"}


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------
def parse_name_modality(path: str):
    """IXI002-Guys-0828-T1.nii.gz -> ('IXI002-Guys-0828', 'T1')."""
    p = Path(path)
    stem = p.name[:-7] if p.name.endswith(".nii.gz") else p.stem
    m = re.match(r"^(?P<name>.+)[-_](?P<modality>[^-_]+)$", stem)
    if not m:
        return stem, None
    return m.group("name"), m.group("modality")


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
def extract_brain(img, modality):
    """N4-correct and skull-strip in NATIVE space. Returns (img_n4, binary_mask)."""
    img_n4 = ants.n4_bias_field_correction(img)
    prob = antspynet.utilities.brain_extraction(img_n4,
                                                modality=EXTRACTION_MODEL[modality])
    # brain_extraction returns a PROBABILITY map, not a mask -> threshold it
    mask = ants.threshold_image(prob, 0.5, 1.0e9, 1, 0)
    mask = ants.iMath(mask, "GetLargestComponent")
    mask = ants.iMath(mask, "FillHoles")
    return img_n4, mask


def qc_mask(mask_atlas, mask_native, subj_id):
    """Flag likely cerebellum loss: mask touching the atlas grid edge, or small brain volume."""
    arr = mask_atlas.numpy() > 0
    edges = {
        "x-": arr[0].any(), "x+": arr[-1].any(),
        "y-": arr[:, 0].any(), "y+": arr[:, -1].any(),
        "z-": arr[:, :, 0].any(), "z+": arr[:, :, -1].any(),
    }
    touching = [k for k, v in edges.items() if v]
    vol_ml = (mask_native.numpy() > 0).sum() * np.prod(mask_native.spacing) / 1000.0

    if touching:
        print(f"[QC WARN] {subj_id}: brain mask touches atlas grid edge {touching} "
              f"-> probable FOV clipping (check cerebellum)")
    if vol_ml < 1000:
        print(f"[QC WARN] {subj_id}: native brain mask only {vol_ml:.0f} mL "
              f"-> extraction may have dropped cerebellum/brainstem")
    print(f"[QC] {subj_id}: native brain volume {vol_ml:.0f} mL")


def register_and_extract(img_path, sri_path, output_dir, modality):
    """
    Skull-strip in native space, register the brain-only image to the
    skull-stripped SRI24 template (affine), carry the mask across, save
    only the final brain image in atlas space.
    """
    os.makedirs(output_dir, exist_ok=True)
    subj_id = os.path.basename(os.path.normpath(output_dir))

    img = ants.image_read(img_path)
    sri = ants.image_read(sri_path)          # SRI24 channels are skull-stripped

    # 1) Brain extraction in native space (full FOV, nothing clipped yet)
    print(f"[INFO] {subj_id}: N4 + brain extraction ({modality}, native space)")
    img_n4, mask_native = extract_brain(img, modality)

    # 2) Brain-only image -> skull-stripped atlas
    print(f"[INFO] {subj_id}: registering brain -> SRI24 (Affine)")
    reg = ants.registration(fixed=sri, moving=img_n4 * mask_native,
                            type_of_transform="Affine", random_seed=SEED)

    # 3) Carry the native mask to atlas space instead of re-extracting
    mask_atlas = ants.apply_transforms(fixed=sri, moving=mask_native,
                                       transformlist=reg["fwdtransforms"],
                                       interpolator="genericLabel")
    img_atlas = ants.apply_transforms(fixed=sri, moving=img_n4,
                                      transformlist=reg["fwdtransforms"],
                                      interpolator="linear")

    out_path = os.path.join(output_dir, f"{modality.lower()}_brain.nii.gz")
    ants.image_write(img_atlas * mask_atlas, out_path)

    qc_mask(mask_atlas, mask_native, subj_id)
    print(f"[DONE] {subj_id}: {out_path}\n")


def process_ixi_dataset(ixi_dir, sri_path, output_base_dir, modality):
    """Process every IXI image of one modality (e.g. IXI002-Guys-0828-T1.nii.gz)."""
    if modality not in EXTRACTION_MODEL:
        raise ValueError(f"modality must be one of {list(EXTRACTION_MODEL)}, got {modality!r}")

    out_abs = os.path.abspath(output_base_dir)
    paths = sorted(
        p for p in glob(os.path.join(ixi_dir, "**", f"*-{modality}.nii*"), recursive=True)
        if not os.path.abspath(p).startswith(out_abs + os.sep)   # never re-ingest outputs
    )
    print(f"[INFO] Found {len(paths)} {modality} images in {ixi_dir}")

    for path in paths:
        subject_id, _ = parse_name_modality(path)
        try:
            register_and_extract(path, sri_path,
                                 os.path.join(output_base_dir, subject_id), modality)
        except Exception:
            print(f"[ERROR] Failed on {path}:")
            traceback.print_exc()


# ---------------------------------------------------------------------------
# QC PDF
# ---------------------------------------------------------------------------
def _mid_sagittal(img):
    """
    Middle sagittal slice as (rows=inferior->superior, cols=posterior->anterior),
    so with origin='lower' it displays superior-up / anterior-right.
    Uses the direction matrix directly (ITK physical space is LPS), so it
    works for any header orientation.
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
    return sl.T


def _robust_range(sl):
    vals = sl[sl > 0]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    if hi <= lo:
        lo, hi = 0.0, float(vals.max())
    return lo, hi


def make_qc_pdf(output_base_dir, pdf_path, modality, per_page=10):
    """Mid-sagittal slice of each subject's final brain image, `per_page` per page (5x2 grid)."""
    fname = f"{modality.lower()}_brain.nii.gz"
    subj_ids = sorted(d for d in os.listdir(output_base_dir)
                      if os.path.exists(os.path.join(output_base_dir, d, fname)))
    if not subj_ids:
        print("[QC] No completed subjects found; PDF not written.")
        return

    ncols = 2
    nrows = int(np.ceil(per_page / ncols))
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(subj_ids), per_page):
            page = subj_ids[start:start + per_page]
            fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, 11), squeeze=False)
            for i, ax in enumerate(axes.flat):
                ax.axis("off")
                if i >= len(page):
                    continue
                sid = page[i]
                try:
                    sl = _mid_sagittal(ants.image_read(
                        os.path.join(output_base_dir, sid, fname)))
                    vmin, vmax = _robust_range(sl)
                    ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax,
                              origin="lower", aspect="equal", interpolation="nearest")
                except Exception as e:
                    ax.text(0.5, 0.5, f"read error\n{e}", ha="center", va="center",
                            fontsize=6, transform=ax.transAxes)
                ax.set_title(sid, fontsize=8)
            fig.suptitle(f"IXI {modality} mid-sagittal QC  (subjects {start + 1}-"
                         f"{start + len(page)} of {len(subj_ids)})", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"[QC] Wrote {pdf_path} ({len(subj_ids)} subjects)")


# === Example usage ===
if __name__ == "__main__":
    ixi_dir = "/lustre/scratch/bakerh/data"                         # IXI data root
    output_base_dir = "/lustre/scratch/bakerh/data/ixi_preprocessesed"  # results

    modality = "T1"                                                 # "T1", "T2" or "PD"
    sri_path = f"/lustre/scratch/bakerh/{modality}_brain.nii"             # SRI24 channel

    process_ixi_dataset(ixi_dir, sri_path, output_base_dir, modality)

    make_qc_pdf(output_base_dir,
                os.path.join(output_base_dir, f"qc_sagittal_{modality.lower()}.pdf"),
                modality, per_page=10)