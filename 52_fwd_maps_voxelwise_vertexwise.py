import numpy as np, pandas as pd, nibabel as nib
from nilearn.image import new_img_like
import matplotlib.pyplot as plt 
from nilearn import datasets, plotting

ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR=ROOT+"data/processed/"
BINARY_BRAIN_MASK = DATA_DIR+"mni_cerebrum-gm-mask_1.5mm.nii.gz"
IMG_PATH_FWD_MAP_PNG=ROOT+"images/forward_maps/"

def get_lh_rh_tval_pval(measure, alpha):
    def get_hemi_vals(hemisphere):
        suffix = f"{measure}_{hemisphere}"
        tvalues = np.load(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_tvalues.npy")
        pvalues = np.load(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_pvalues.npy")
        # select significant tvalues
        print("nb of significant tvalues :",np.sum(tvalues>0))
        # replace zeros with NaN (better for plotting)
        tvalues[tvalues==0]=np.nan
        return tvalues, pvalues
    t_lh, p_lh = get_hemi_vals("lh")
    t_rh, p_rh = get_hemi_vals("rh")
    return t_lh, p_lh, t_rh, p_rh

def plot_voxelwise_tvalues(tvalues, save_fig=False):

    mask_img = nib.load(BINARY_BRAIN_MASK)

    new_img = new_img_like(mask_img , tvalues)
    fig = plt.figure(figsize=(20, 10))
    threshold = np.abs(tvalues[tvalues != 0]).min()

    display = plotting.plot_glass_brain(
        new_img,
        display_mode="ortho",
        colorbar=True,
        cmap=plt.cm.coolwarm,
        plot_abs=False ,
        alpha = 0.6 ,
        threshold=threshold,
        title="forward map voxelwise VBM",
        figure = fig)

    cbar = display._cbar  # Access the colorbar object
    cbar.ax.tick_params(labelsize=20)  # Set the font size for the color bar labels
    plotting.show()

    if save_fig:
        output_png = IMG_PATH_FWD_MAP_PNG + f"VBM_voxelwise_by_fold_21_03_2026_10percent_threshold.png"
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {output_png}")
    plt.close()


def plot_vbm_voxelwise():
    df = pd.read_csv(ROOT+"reports/forward_maps_2026/VBM_voxelwise_haufe_covariances_by_fold_summary.csv")
    print(df)

    df_valid = df.dropna(subset=['pvalue', 'tvalue'])
    print(f"Original df size: {len(df)}")
    print(f"After removing NaNs: {len(df_valid)}")

    # top 10% based on lowest p-values
    n_top = int(len(df_valid) * 0.10)
    df_top10 = df_valid.nsmallest(n_top, 'pvalue')

    print(f"Number of top 10% features: {len(df_top10)}")
    print(f"P-value range in top 10%: {df_top10['pvalue'].min():.2e} to {df_top10['pvalue'].max():.2e}")

    # Create 3D map with only top 10% voxels (rest are zeros)
    top10_map_3d = np.zeros((121, 145, 121))

    # Put t-values in their original positions
    for idx, row in df_top10.iterrows():
        # idx is the original dataframe index, which corresponds to flattened position
        # Convert to 3D coordinates
        z, y, x = np.unravel_index(idx, (121, 145, 121))
        top10_map_3d[z, y, x] = row['tvalue']

    print("top10_map_3d", np.shape(top10_map_3d), type(top10_map_3d))

    plot_voxelwise_tvalues(top10_map_3d, save_fig=True)


for measure in ["thickness"]:#, "curv", "sulc"]:
    for hemi in ["lh", "rh"]:
        path = ROOT + f"reports/forward_maps_2026/SBM_vertexwise_haufe_covariances_by_fold_summary_{measure}_{hemi}.csv"
        df = pd.read_csv(path)
        print(df)

        df_valid = df.dropna(subset=['pvalue', 'tvalue'])
        print(f"Original df size: {len(df)}")
        print(f"After removing NaNs: {len(df_valid)}")

        # Get top 10% based on lowest p-values
        n_top = int(len(df_valid) * 0.10)
        df_top10 = df_valid.nsmallest(n_top, 'pvalue')

        print(f"Number of top 10% features: {len(df_top10)}")
        print(f"P-value range in top 10%: {df_top10['pvalue'].min():.2e} to {df_top10['pvalue'].max():.2e}")

        # Create FULL vertex array with zeros, then populate top 10%
        n_vertices = len(df)  # Should be 163842 for fsaverage or 10242 for fsaverage5
        tvalues_full = np.zeros(n_vertices)
        
        # Put top 10% t-values in their original positions
        for idx, row in df_top10.iterrows():
            tvalues_full[idx] = row['tvalue']

        # Determine colormap
        if np.all(tvalues_full[tvalues_full != 0] <= 0):
            cmap = 'Blues_r'
        else:
            cmap = 'coolwarm'

        name_hemi = {"lh": "Left", "rh": "Right"}
        
        # Fetch fsaverage
        fsaverage = datasets.fetch_surf_fsaverage('fsaverage7')
        
        # Select correct hemisphere surfaces
        if hemi == 'lh':
            surf_mesh = fsaverage.infl_left
            sulc_map = fsaverage.sulc_left
            view_hemi = 'left'
        else:
            surf_mesh = fsaverage.infl_right
            sulc_map = fsaverage.sulc_right
            view_hemi = 'right'

        print(f"T-values shape: {tvalues_full.shape}")
        
        # Plot
        fig, axes = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, 
                                 figsize=(12, 5), constrained_layout=True)
        
        plotting.plot_surf_stat_map(
            surf_mesh,
            stat_map=tvalues_full,
            hemi=view_hemi,
            view='lateral',
            bg_map=sulc_map,
            colorbar=True,
            title=f"{name_hemi[hemi]} hemisphere vertex-wise lateral {measure}",
            axes=axes[0],
            cmap=cmap,
            threshold=0.01  # Threshold to hide zeros
        )
        
        plotting.plot_surf_stat_map(
            surf_mesh,
            stat_map=tvalues_full,
            hemi=view_hemi,
            view='medial',
            bg_map=sulc_map,
            colorbar=False,
            title=f"{name_hemi[hemi]} hemisphere vertex-wise medial {measure}",
            axes=axes[1],
            cmap=cmap,
            threshold=0.01
        )

        plt.subplots_adjust(wspace=0.1, left=0.05, right=0.95)
        suffix_img = f"10_percent_{measure}_{hemi}"
        path_img = IMG_PATH_FWD_MAP_PNG + f"SBM_vertexwise_by_fold_{suffix_img}.png"
        plt.savefig(path_img, dpi=300)
        print(f"Image saved to {path_img}")
        plt.close()


