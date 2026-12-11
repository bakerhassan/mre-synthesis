import os
import glob
import time
import numpy as np
import nibabel as nib
import scipy.io
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

class MREVisualizer:
    def __init__(self, data_root: str, output_dir: str):
        self.data_root = data_root
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.cmap_dict = {
            't1': 'gray',
            'dr': plt.get_cmap("hot"),
            'dr_std': 'plasma', 
            'mu_std': 'plasma'
        }
        
        mat_path = "../../data/mre_colormaps.mat"
        if os.path.exists(mat_path):
            mat_data = scipy.io.loadmat(mat_path)
            self.cmap_dict['mu'] = mcolors.ListedColormap(mat_data["stiff_color"])
        else:
            print(f"[WARNING] {mat_path} not found. Defaulting 'mu' to 'jet'.")
            self.cmap_dict['mu'] = plt.get_cmap("jet")

    def load_nifti(self, filepath: str) -> np.ndarray:
        return nib.load(filepath).get_fdata().astype(np.float32)

    def extract_slice(self, volume: np.ndarray, plane: str) -> np.ndarray:
            """
            Extracts the middle slice of a 3D volume based on the anatomical plane.
            Assumes RAI orientation (Right-Left, Anterior-Posterior, Inferior-Superior).
            """
            x_mid, y_mid, z_mid = [dim // 2 for dim in volume.shape]
            
            if plane == 'sagittal':
                slice_2d = volume[x_mid, :, :]
                # Rotates Superior to top, fliplr puts Anterior (nose) on the right
                return np.rot90(slice_2d, 3) 
                
            elif plane == 'coronal':
                slice_2d = volume[:, y_mid, :]
                # Rotates Superior to top, Patient Right on viewer Left
                return np.rot90(slice_2d, 1)
                
            elif plane == 'axial':
                slice_2d = volume[:, :, z_mid]
                # CRITICAL FIX: Transposing the RAI slice correctly puts Anterior (nose) UP 
                # and Patient Right on the viewer's Left (Standard Radiological)
                return slice_2d.T 
                
            else:
                raise ValueError(f"Unknown plane: {plane}")
            
    def get_syn_paths(self, subj_dir: str, modality: str) -> list:
        all_files = glob.glob(os.path.join(subj_dir, "*.nii*"))
        syn_files = []
        for f in all_files:
            fname = os.path.basename(f).lower()
            if modality in fname and 'gt' not in fname and 't1' not in fname:
                syn_files.append(f)
        return sorted(syn_files)


    def plot_cohort_grid(self, subject_ids: list, modality: str, plane: str, output_name: str):
        n_cols = len(subject_ids)
        if n_cols == 0:
            return
            
        n_rows = 7
        
        # Reduced the width slightly as we are removing redundant colorbars
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3.5 * n_rows))
        
        if n_cols == 1:
            axes = axes[:, np.newaxis]
            
        fig.patch.set_facecolor('black')
        
        row_labels = ["T1 Structural", f"GT {modality.upper()}", 
                      "Synthetic 1", "Synthetic 2", "Synthetic 3", 
                      "Expected (Mean)", "Uncertainty (Std)"]
        
        num_syn = 10
        n_random = 3
        random_indices = np.random.choice(num_syn, n_random, replace=False)
        for col_idx, subj in enumerate(subject_ids):
            subj_dir = os.path.join(self.data_root, subj)
            
            t1_vol = self.load_nifti(glob.glob(os.path.join(subj_dir, "[tT]1*.nii*"))[0])
            gt_vol = self.load_nifti(glob.glob(os.path.join(subj_dir, f"*{modality}*gt*.nii*"))[0])
            
            syn_paths = self.get_syn_paths(subj_dir, modality)
            
            
            syn_random = [self.load_nifti(syn_paths[i]) for i in random_indices]
                
            syn_all = np.stack([self.load_nifti(p) for p in syn_paths], axis=0)
            syn_mean = np.mean(syn_all, axis=0)
            
            if num_syn > 1:
                syn_std = np.std(syn_all, axis=0)
            else:
                syn_std = np.zeros_like(syn_mean)
            
            volumes = [t1_vol, gt_vol, syn_random[0], syn_random[1], syn_random[2], syn_mean, syn_std]
            
            gt_slice = self.extract_slice(gt_vol, plane)
            valid_gt_mask = gt_slice > 0
            
            if np.sum(valid_gt_mask) > 0:
                vmax_anchored = np.percentile(gt_slice[valid_gt_mask], 99) 
                vmin_anchored = np.min(gt_slice[valid_gt_mask])
            else:
                vmax_anchored = 1.0
                vmin_anchored = 0.0

            for row_idx, vol in enumerate(volumes):
                ax = axes[row_idx, col_idx]
                slice_2d = self.extract_slice(vol, plane)
                
                if row_idx == 0:
                    cmap = self.cmap_dict['t1']
                elif row_idx == 6:
                    cmap = self.cmap_dict[f'{modality}_std']
                else:
                    cmap = self.cmap_dict[modality]
                    
                slice_2d = np.ma.masked_where(slice_2d == 0, slice_2d)
                
                if row_idx in [1, 2, 3, 4, 5]:  
                    im = ax.imshow(slice_2d, cmap=cmap, interpolation='nearest', 
                                   vmin=vmin_anchored, vmax=vmax_anchored)
                else:  
                    im = ax.imshow(slice_2d, cmap=cmap, interpolation='nearest')
                    
                ax.axis('off')
                
                if row_idx == 0:
                    ax.set_title(f"{subj}", color='white', fontsize=14, pad=10)
                if col_idx == 0:
                    ax.text(-0.1, 0.5, row_labels[row_idx], color='white', fontsize=14,
                            ha='right', va='center', transform=ax.transAxes, rotation=90)
                
                # ==========================================
                # CRITICAL FIX: Only render necessary colorbars
                # ==========================================
                # Row 5 (Mean) displays the colorbar for the physical parameter (applies to rows 1-5)
                # Row 6 (Std) displays the colorbar for uncertainty
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                if row_idx in [5, 6]:
                    # Make it visible and style it for Mean and Std rows
                    cbar.ax.yaxis.set_tick_params(color='white')
                    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white', fontsize=8)
                else:
                    # Hide the colorbar for rows 0-4 (keeps the spatial padding)
                    cbar.ax.set_visible(False)

        # Reduced wspace to bring columns closer together now that colorbars are removed from the middle rows
        plt.subplots_adjust(wspace=0.05, hspace=0.05)        
        base_name = f"{output_name}_{modality}_{plane}"
        
        out_pdf = os.path.join(self.output_dir, f"{base_name}.pdf")
        out_txt = os.path.join(self.output_dir, f"{base_name}_subjects.txt")
        
        plt.savefig(out_pdf, format='pdf', bbox_inches='tight', facecolor=fig.get_facecolor())
        plt.close(fig)
        
        with open(out_txt, 'w') as f:
            f.write(f"Subject tracking for: {base_name}.pdf\n")
            f.write("="*50 + "\n")
            for idx, subj in enumerate(subject_ids):
                f.write(f"Column {idx + 1}: {subj}\n")
                
        print(f"[INFO] Saved visualization: {out_pdf}")
        
    def _find_valid_subjects(self, root):
        valid_subjects = []
        for subj in os.listdir(root):
            subj_dir = os.path.join(root, subj)
            if not os.path.isdir(subj_dir):
                continue

            t1 = glob.glob(os.path.join(subj_dir, "[tT]1*.nii*"))
            mu_gt = glob.glob(os.path.join(subj_dir, "*mu*gt*.nii*"))
            dr_gt = glob.glob(os.path.join(subj_dir, "*dr*gt*.nii*"))

            if t1 and mu_gt and dr_gt:
                valid_subjects.append(subj)
        return sorted(valid_subjects)

    def execute_pipeline(self):
        import re, tempfile

        base_root = self.data_root

        # 1) Collect subjects from ALL fold folders (0, 1, ... or fold0, fold_1, ...)
        fold_dirs = sorted(
            (int(m.group(1)), d) for d in os.listdir(base_root)
            if (m := re.search(r"(\d+)$", d)) and os.path.isdir(os.path.join(base_root, d))
        )
        if not fold_dirs:
            print(f"[ERROR] No numbered fold folders found in {base_root}.")
            return

        subject_dirs = {}                      # subject_id -> full path inside its fold
        for _, fold in fold_dirs:
            subjects = self._find_valid_subjects(os.path.join(base_root, fold))
            print(f"[INFO] Fold {fold}: {len(subjects)} valid subjects")
            for subj in subjects:
                subject_dirs.setdefault(subj, os.path.join(base_root, fold, subj))  # keep first copy

        valid_subjects = sorted(subject_dirs)
        if len(valid_subjects) == 0:
            print("[ERROR] No valid subjects found containing T1, mu_gt, and dr_gt.")
            return
        print(f"[INFO] {len(valid_subjects)} subjects pooled from {len(fold_dirs)} folds.")

        # 2) Select from the pooled cohort
        n_select = min(10, len(valid_subjects))
        selected_subjects = list(np.random.choice(valid_subjects, n_select, replace=False))
        print(f"[INFO] Randomly selected {n_select} subjects: {selected_subjects}")

        # 3) Plot with plain subject IDs: a temporary folder of links
        #    subject_id -> <data_root>/<fold>/subject_id, used as data_root while plotting.
        with tempfile.TemporaryDirectory(prefix="pooled_") as pooled_root:
            for subj in selected_subjects:
                os.symlink(subject_dirs[subj], os.path.join(pooled_root, subj))
            self.data_root = pooled_root
            try:
                for mod in ['mu', 'dr']:
                    for plane in ['axial', 'sagittal', 'coronal']:
                        self.plot_cohort_grid(selected_subjects, mod, plane, output_name="Random10")
            finally:
                self.data_root = base_root


if __name__ == "__main__":
    ROOT_DATA_DIR = "/lustre/scratch/bakerh/mre_synthetic_complete_dataset/test/" 
    OUTPUT_PLOT_DIR = "./mre_visualizations"       
    
    visualizer = MREVisualizer(data_root=ROOT_DATA_DIR, output_dir=OUTPUT_PLOT_DIR)
    visualizer.execute_pipeline()