
from typing import Dict, List
import os
import glob
import nibabel as nib
import torch
import numpy as np

def find_file(directory: str, prefix: str) -> str:
    candidates = glob.glob(os.path.join(directory, f"{prefix}*"))
    valid = [f for f in candidates if f.endswith('.nii') or f.endswith('.nii.gz')]
    if not valid:
        raise FileNotFoundError(f"Could not find valid NIfTI for '{prefix}' in {directory}")
    return valid[0]



def load_nifti_to_tensor(filepath: str, device: torch.device) -> torch.Tensor:
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    tensor = torch.from_numpy(data.T).unsqueeze(0).unsqueeze(0).to(device)
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def build_dataset_catalog(root_dir: str) -> List[Dict[str, str]]:
    """Builds a catalog of file paths to enable memory-efficient lazy loading.

    Expected layout:
        root_dir/
            0/
                subjA/
                subjB/
            1/
                subjC/
            ...
    """
    def list_subdirs(path: str) -> List[str]:
        return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))

    # Sort numerically when folder names are integers (so 10 comes after 9, not after 1)
    groups = sorted(list_subdirs(root_dir), key=lambda d: (not d.isdigit(), int(d) if d.isdigit() else d))
    catalog = []

    for group in groups:
        group_dir = os.path.join(root_dir, group)

        for subj in list_subdirs(group_dir):
            subj_dir = os.path.join(group_dir, subj)
            subj_id = f"{group}/{subj}"  # keeps IDs unique if subject names repeat across groups
            try:
                subj_data = {
                    'id': subj_id,
                    'group': group,
                    't1': find_file(subj_dir, "t1"),
                    'mu_gt': find_file(subj_dir, "mu_gt"),
                    'dr_gt': find_file(subj_dir, "dr_gt"),
                    'mu_syn': [find_file(subj_dir, f"mu{k}") for k in range(10)],
                    'dr_syn': [find_file(subj_dir, f"dr{k}") for k in range(10)]
                }
                catalog.append(subj_data)
            except FileNotFoundError as e:
                print(f"[WARNING] Skipping {subj_id}: {e}")

    return catalog