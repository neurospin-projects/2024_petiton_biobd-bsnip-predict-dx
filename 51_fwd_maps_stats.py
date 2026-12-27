
# basics
import pandas as pd, numpy as np
import sys, re, os, json
import xml.etree.ElementTree as ET
# stats
import scipy.stats as stats
# plotting
import matplotlib.pyplot as plt
from nilearn import plotting
from matplotlib.colors import LinearSegmentedColormap
import nibabel as nib
from nilearn import datasets
from nilearn.image import new_img_like
from tqdm import tqdm
import nibabel.freesurfer.io as fsio

from fwd_maps_utils import get_fwd_map_sbm_vertexwise_L2LR, compute_covariance, get_fwd_map_vbm_voxelwise, reshape_cov_sbm_vertex_by_fold, \
get_destrieux_lh_rn_names_and_labels, get_sbm_roi, get_destrieux_ico5_names_and_labels, get_labels_indices_correspondencies_neuromorphometrics
from utils import save_pkl, read_pkl, get_predict_sites_list, remove_zeros

# inputs
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
FEAT_IMPTCE_FOLDER = ROOT+"models/feature_importance/"
COVARIANCES_VBM_ROI_BY_FOLD=ROOT+'reports/covariances_fwd_model_VBM_roi_by_fold.pkl'
COVARIANCES_SBM_ROI_BY_FOLD=ROOT+'reports/covariances_fwd_model_SBM_roi_by_fold.pkl'
VOL_FILE_VBM = "/drf/local/spm12/tpm/labels_Neuromorphometrics.nii"
DATA_DIR=ROOT+"data/processed/"
ATLAS_DF = pd.read_csv(DATA_DIR+"lobes_Neuromorphometrics_with_dfROI_correspondencies.csv", sep=';')
PATH_SBM_DESTRIEUX="/drf/local/freesurfer-7.1.1/subjects/fsaverage_sym/label/"
COVARIANCES_VBM_VOXELWISE_BY_FOLD = ROOT+'reports/covariances_fwd_model_VBM_voxelwise_by_fold.npy'
COV_SBM_VERTEXWISE_LH_BY_FOLD = ROOT+"reports/covariances_fwd_model_SBM_vertexwise_reshaped_lh_L2LR_by_fold.npy"
COV_SBM_VERTEXWISE_RH_BY_FOLD = ROOT+"reports/covariances_fwd_model_SBM_vertexwise_reshaped_rh_L2LR_by_fold.npy"
ROI_VBM_FILE = DATA_DIR+"VBM_ROI_allfolds_280725.csv"

BINARY_BRAIN_MASK = DATA_DIR+"mni_cerebrum-gm-mask_1.5mm.nii.gz"
VBM_ROI_STATS = FEAT_IMPTCE_FOLDER+"VBM_ROI_haufe_covariances_by_fold_11_03_26_summary.csv"
SBM_ROI_STATS = FEAT_IMPTCE_FOLDER+"SBM_ROI_haufe_covariances_by_fold_11_03_26_summary.csv"

# outputs
IMG_PATH_FWD_MAP_PNG=ROOT+"images/forward_maps/"
REPORTS_PATH_FWD_MAP=ROOT+"reports/forward_maps_2026/"

"""
descriptions of functions in this file : 

MEANS OF COVARIANCES BY ROI:
    get_ROI_Destrieux_from_vertexwise_cov_by_fold and get_ROI_Neuromorphometrics_from_voxelwiseVBM_cov_by_fold:
        saves mean covariances within each ROI for vertexwise SBM and voxelwise VBM forward maps, respectively.

PLOTS:
    plot_glassbrain_VBM_ROI : plots glassbrain for VBM ROIs in dictionary format : {roi: value, ...}
    create_SBM_plot_from_dict_roi_cov : plots freesurfer SBM ROIs in dictionary format: { roi: value, ...}
    plots_vbm_roi_10percent: plots the tvalues of 10% of all ROIs with the lowest pvalues for VBM ROIs
    plot_sbm_roi_10percent : same thing for SBM ROIs
    plot_voxelwise_tvalues : plots 10% of all VBM voxels' tvalues with lowest pvalues
    plot_vertexwise_tvalues : same thing for SBM verticex
    ROI_plot_from_vertex_mean_over_ROI_statistics : plots Destrieux SBM ROI of tvalues computed from within-ROI means of vertices

COMPUTE STATISTICS:
    save_vertexwise_summary_stats :saves summary statistics for SBM vertexwise data: computes p and t values for each vertex for thickness, curvature, and sulcation measures
    save_voxelwise_summary_stats : same thing for VBM voxels
    get_stats: computes statistics for VBM voxels or SBM vertices
"""


def plot_glassbrain_VBM_ROI(dict_plot=None, title="", save_fig=False, bonferroni=False, alpha=None, threshold=None): 
    """
        Aim : plot glassbrain ROI from dict_plot = {roi: value, ...}
    """    

    for k,v in dict_plot.items():
        print(k, "  ",round(v,4))

    matching_rows = ATLAS_DF[ATLAS_DF["ROIabbr"].isin(list(dict_plot.keys()))]
    roi_names = matching_rows["ROIname"].tolist()
    print("roi_names ", roi_names)

    ref_im = nib.load(VOL_FILE_VBM)
    ref_arr = ref_im.get_fdata()
    # labels = sorted(set(np.unique(ref_arr).astype(int))- {0}) # 136 labels --> 'Left Inf Lat Vent', 
    # 'Right vessel', 'Left vessel' missing in data
    texture_arr = np.zeros(ref_arr.shape, dtype=float)
            
    for name_abb, val in dict_plot.items():
        # each baseid is the number associated to the ROI in the nifti image
        baseids = ATLAS_DF[(ATLAS_DF['ROIabbr'] == name_abb)]["ROIbaseid"].values

        name = ATLAS_DF[(ATLAS_DF['ROIabbr'] == name_abb)]["ROIname"].values
        name = name[0]

        int_list = list(map(int, re.findall(r'\d+', baseids[0])))
        if "Left" in name: 
            baseid = int_list[1] if len(int_list)==2 else int_list[0]
        else : 
            baseid = int_list[0]
        n_voxels = np.sum(ref_arr == baseid)
        if name_abb.endswith("_CSF_Vol"): texture_arr[ref_arr == baseid] = -val
        if name_abb.endswith("_GM_Vol"): texture_arr[ref_arr == baseid] = val
        # print(f"{name_abb:30s} {name:45s}  voxels={n_voxels:8d}")

    print("nb unique vals :",len(np.unique(texture_arr)), " \n",np.unique(texture_arr))
    print(np.shape(texture_arr))
    non_nan_vals = texture_arr[~np.isnan(texture_arr)]
    vmin = np.min(non_nan_vals)
    vmax = np.max(non_nan_vals)
    threshold_val=threshold if threshold else 0

    cmap = plt.cm.coolwarm
    # vmin = np.min(texture_arr)
    # vmax = np.max(texture_arr)
    print("vmin vmax texture arr", vmin,"     ",vmax)
    texture_im = nib.Nifti1Image(texture_arr, ref_im.affine)

    if vmin==0:
        # if all values are positive, the color map should be a gradient from white (0) to red (max value)
        red_from_coolwarm = plt.cm.coolwarm(vmax)
        cmap = LinearSegmentedColormap.from_list("white_to_red", ["white", red_from_coolwarm])
    
    plotting.plot_glass_brain(
        texture_im,
        display_mode="ortho",
        colorbar=True,
        cmap=cmap,
        plot_abs=False ,
        alpha = 0.6 ,
        threshold=threshold_val,
        title=title)
    plotting.show() 
    if save_fig and alpha is not None: plt.savefig(IMG_PATH_FWD_MAP_PNG+f"VBM_ROIwise_by_fold_{alpha}.png", dpi=300) if not bonferroni else plt.savefig(IMG_PATH_FWD_MAP_PNG+f"VBM_ROIwise_by_fold_bonferroni_corr_{alpha}.png", dpi=300)
    if save_fig and threshold is not None: plt.savefig(IMG_PATH_FWD_MAP_PNG+f"VBM_ROIwise_by_fold_10percent_lowest_pvalues.png", dpi=300)
    plt.close()


def create_SBM_plot_from_dict_roi_cov(dict_cov, save_fig=True, measure=None):
    """
    creates SBM ROI surface plots for ROI wise covariances 
    """
    assert measure is not None, "need measure type to plot ('thickness' or 'area')!!"
    lh_names, rh_names , lh_labels, rh_labels = get_destrieux_lh_rn_names_and_labels()
    lh_names = [r for r in lh_names if "Medial_wall" not in r and "Unknown" not in r]
    rh_names = [r for r in rh_names if "Medial_wall" not in r and "Unknown" not in r]
    dict_cov= {k.replace("_"+measure,""):v for k,v in dict_cov.items()}


    dict_keys = set(list(dict_cov.keys()))
    expected_keys = set(lh_names + rh_names)    
    assert dict_keys.issubset(expected_keys), f"Unexpected ROI names in dict: {dict_keys - expected_keys}"
    
    # Left hemisphere
    cov_lh_roi = np.full_like(lh_labels, np.nan, dtype=float)
    for idx, roi_name in enumerate(lh_names):
        if roi_name in dict_cov:
            cov_lh_roi[lh_labels == idx] = dict_cov[roi_name]

    # Right hemisphere
    cov_rh_roi = np.full_like(rh_labels, np.nan, dtype=float)
    for idx, roi_name in enumerate(rh_names):
        if roi_name in dict_cov:
            cov_rh_roi[rh_labels == idx] = dict_cov[roi_name]

    fsaverage = datasets.fetch_surf_fsaverage('fsaverage7')

    cmap_rh='Blues_r' if  np.all(cov_rh_roi[np.isfinite(cov_rh_roi)] <= 0) else "coolwarm"
    cmap_lh='Blues_r' if  np.all(cov_lh_roi[np.isfinite(cov_lh_roi)] <= 0) else "coolwarm"

    # Left hemisphere
    fig_lh, axes = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, figsize=(12, 5), constrained_layout=True)

    plotting.plot_surf_stat_map(
        fsaverage.infl_left,
        stat_map=cov_lh_roi,
        hemi='left',
        view='lateral',
        bg_map=fsaverage.sulc_left,
        colorbar=True,
        title="Left hemisphere ROI-wise lateral",
        axes=axes[0],
        cmap=cmap_lh
    )
    plotting.plot_surf_stat_map(
        fsaverage.infl_left,
        stat_map=cov_lh_roi,
        hemi='left',
        view='medial',
        bg_map=fsaverage.sulc_left,
        colorbar=False,
        title="Left hemisphere ROI-wise lateral",
        axes=axes[1],
        cmap=cmap_lh
    )
    plt.subplots_adjust(wspace=0.1, left=0.05, right=0.95)
    plotting.show()

    if save_fig: plt.savefig(IMG_PATH_FWD_MAP_PNG+f"lh_{measure}_ROIwise_by_fold_10percent_lowest_pvalues.png", dpi=300)
    plt.close()

    # Right hemisphere
    fig_rh, axes = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, figsize=(12, 5), constrained_layout=True)
    # plot lateral (outside) view
    plotting.plot_surf_stat_map(
        fsaverage.infl_right,
        stat_map=cov_rh_roi,
        hemi='right',
        view='lateral',
        bg_map=fsaverage.sulc_right,
        colorbar=True,
        title="Right hemisphere ROI-wise lateral",
        axes=axes[0],
        cmap=cmap_rh,
    )
    
    # plot medial (inside) view
    plotting.plot_surf_stat_map(
        fsaverage.infl_right,
        stat_map=cov_rh_roi,
        hemi='right',
        view='medial',
        bg_map=fsaverage.sulc_right,
        colorbar=False,
        title="Right hemisphere ROI-wise medial",
        axes=axes[1],
        cmap=cmap_rh
    )
    plt.subplots_adjust(wspace=0.1, left=0.05, right=0.95)
    plotting.show()

    if save_fig: plt.savefig(IMG_PATH_FWD_MAP_PNG+f"rh_{measure}_ROIwise_by_fold_10percent_lowest_pvalues.png", dpi=300)
    plt.close()


def get_top_10(df):
    n_top = int(len(df) * 0.10)
    df_top10 = df.nsmallest(n_top, 'pvalue')
    return df_top10

def plots_vbm_roi_10percent(save_fig=False):
    """plots tvalues of top 10% ROIs with lowest pvalues for VBM ROI"""

    df = pd.read_csv(VBM_ROI_STATS)
    df_top10 = get_top_10(df)
    print("print top 10% of ROI with smallest pvalues:\n",df_top10)

    dict_vbm_plot = dict(zip(df_top10['ROI'], df_top10['tvalue']))

    print(f"Total ROIs: {len(df)}")
    print(f"Selected ROIs (10%): {len(dict_vbm_plot)}")
    plot_glassbrain_VBM_ROI(dict_plot=dict_vbm_plot, 
                                title="VBM ROI - Significant regions", save_fig=save_fig)
        

def plot_sbm_roi_10percent(save_fig=False):
    """
    plots tvalues of top 10% ROIs with lowest pvalues for SBM ROI
    """

    for type_measure in ["thickness","area","subcortical"]:
        # SBM ROI plots: filtering p<alpha and create surface plots
        df = pd.read_csv(SBM_ROI_STATS)

        df_top10 = get_top_10(df)
        
        list_rois_measure = [r for r in df["ROI"] if r.endswith("_"+type_measure)]
        #df = df[df["ROI"].isin(list_rois_measure)]

        # select ROIs of measure type (area, CT, subcortical volume)
        df_top10_measure = df_top10[df_top10["ROI"].isin(list_rois_measure)]

        # Create the dictionary
        dict_sbm_plot = dict(zip(df_top10_measure['ROI'], df_top10_measure['tvalue']))

        print(f"Total ROIs: {len(df)}")
        print(f"Selected ROIs (10%): {len(dict_sbm_plot)}")

        if type_measure=="subcortical": print(dict_sbm_plot)

        if len(dict_sbm_plot) > 0 and type_measure!="subcortical":
            create_SBM_plot_from_dict_roi_cov(dict_cov=dict_sbm_plot, save_fig=save_fig, measure=type_measure)


def get_stats(cov, n_folds=12, n_tests=None, feature_name="vertex"):
    """
    cov: array of shape (n_folds, n_features) - covariances computed per fold
    X_test_folds: list of length n_folds, each element is X_test for that fold
    scores_test_folds: list of length n_folds, each element is scores_test for that fold
    feature_name : "vertex" or "voxel"
    """
    
    covariances_flat = cov.reshape(n_folds, -1)
    n_features = covariances_flat.shape[1]

    if feature_name=="voxel":
        mask_img = nib.load(BINARY_BRAIN_MASK)
        brain_mask = mask_img.get_fdata().astype(bool)
        brain_mask_flat = brain_mask.flatten()
        assert len(brain_mask_flat) == n_features, "Mask size mismatch"

        # select covariances inside brain mask
        cov_in_brain = covariances_flat[:, brain_mask_flat]
        n_tests = np.sum(brain_mask_flat)

        # stats only for voxels in brain mask
        mean_brain = np.mean(cov_in_brain, axis=0)
        std_brain = np.std(cov_in_brain, ddof=1, axis=0)
        zscore_brain = mean_brain / std_brain
        tvalue_brain, pvalue_brain = stats.ttest_1samp(cov_in_brain, 0, axis=0)
        ci_brain = stats.t.interval(0.95, n_folds-1, loc=mean_brain, 
                                     scale=std_brain/np.sqrt(n_folds))
                    
        # full arrays with NaN/1 outside brain
        mean = np.full(n_features, np.nan, dtype=np.float64)
        std = np.full(n_features, np.nan, dtype=np.float64)
        zscore = np.full(n_features, np.nan, dtype=np.float64)
        tvalue = np.full(n_features, 0.0, dtype=np.float64)  # t = 0.0 outside mask
        pvalue = np.full(n_features, 1.0, dtype=np.float64)  # p = 1.0 outside mask
        ci_lower = np.full(n_features, np.nan, dtype=np.float64)
        ci_upper = np.full(n_features, np.nan, dtype=np.float64)
                
        mean[brain_mask_flat] = mean_brain
        std[brain_mask_flat] = std_brain
        zscore[brain_mask_flat] = zscore_brain
        tvalue[brain_mask_flat] = tvalue_brain
        pvalue[brain_mask_flat] = pvalue_brain
        ci_lower[brain_mask_flat] = ci_brain[0]
        ci_upper[brain_mask_flat] = ci_brain[1]

        
    else:
        n_tests = covariances_flat.shape[1]
        # computing observed statistics =======================================
        mean = np.mean(covariances_flat, axis=0)
        std = np.std(covariances_flat, ddof=1, axis=0)
        zscore = mean / std  # has inf/nan where std=0
        tvalue, pvalue = stats.ttest_1samp(covariances_flat, 0, axis=0)
        ci = stats.t.interval(0.95, n_folds-1, loc=mean, scale=std/np.sqrt(n_folds))

        ci_lower, ci_upper = ci[0], ci[1]
        

    # creating results dataframe
    summary_df = pd.DataFrame({
        feature_name: [f'{feature_name}_{i+1}' for i in range(n_features)],
        'mean': mean,
        'std': std,
        'zscore': zscore,
        'tvalue': tvalue,
        'pvalue': pvalue,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    })

    # Bonferroni correction
    summary_df['pvalue_bonferroni'] = summary_df['pvalue'] * n_tests
    summary_df['pvalue_bonferroni'] = summary_df['pvalue_bonferroni'].clip(upper=1.0)

    return summary_df, pvalue, tvalue


def save_voxelwise_summary_stats(save_summary_statistics=False):
    cov = np.load(COVARIANCES_VBM_VOXELWISE_BY_FOLD)
    n_folds = cov.shape[0] # should be 12
    shape_3d = cov.shape[1:]  # (121, 145, 121)
    n_total_voxels = np.prod(shape_3d)
    
    print("number of folds : ",n_folds)
    print("shape image ",shape_3d)
    print(f"Loaded covariances shape: {cov.shape}")

    # loading binary brain mask
    mask_img = nib.load(BINARY_BRAIN_MASK)
    brain_mask = mask_img.get_fdata().astype(bool)
    n_tests = brain_mask.sum()

    # computing statistics
    summary_df, _ , _  = get_stats(cov, n_folds, n_tests, feature_name="voxel")

    if save_summary_statistics:
        output_csv = REPORTS_PATH_FWD_MAP + "VBM_voxelwise_haufe_covariances_by_fold_summary.csv"
        summary_df.to_csv(output_csv, index=False)
        print(f"\nSaved summary statistics to {output_csv}")

    # Print summary
    summary_df_sorted = summary_df.sort_values(by="pvalue")
    print(summary_df_sorted)
    print(f"\nTotal voxels: {len(summary_df_sorted)}")
    print(f"Significant voxels (p < 0.05): {np.sum(summary_df_sorted['pvalue'] < 0.05)}")
    print(f"Bonferroni-corrected significant (p < 0.05): {np.sum(summary_df_sorted['pvalue_bonferroni'] < 0.05)}")

def plot_voxelwise_tvalues(save_fig=False, only_brain_mask=True):
    """
    only_brain_mask (bool): True if you want 10% of pvalues of voxels within brain mask
    """

    df = pd.read_csv(REPORTS_PATH_FWD_MAP+"VBM_voxelwise_haufe_covariances_by_fold_summary.csv")
    df_sorted = df.sort_values(by="pvalue")
    print(df_sorted)

    mask_img = nib.load(BINARY_BRAIN_MASK)
    brain_mask = mask_img.get_fdata().astype(bool)

    if only_brain_mask:
        # Get top 10% within brain only
        brain_mask_flat = brain_mask.flatten()
        df_in_brain = df[brain_mask_flat]
        df_top10 = get_top_10(df_in_brain)
        top10_indices = df_top10.index.values
        top10_mask = df.index.isin(top10_indices)
    else:
        # Get top 10% of all voxels
        df_top10 = get_top_10(df)
        top10_indices = df_top10.index.values
        top10_mask = df.index.isin(top10_indices)

    print(f"Top 10% voxels selected: {len(df_top10)}")
    print(df_top10)

    pvals = df["pvalue"].values
    tvals = df["tvalue"].values
    
    # Select top 10%
    pvals = np.where(top10_mask, pvals, 1)
    tvals = np.where(top10_mask, tvals, 0)
    
    # Reshape
    pvals = pvals.reshape((121, 145, 121))
    tvals = tvals.reshape((121, 145, 121))

    # Apply brain mask (zeros outside brain) - do this AFTER selecting top 10%
    # This is just for visualization - don't want to show outside brain
    pvals_masked = np.where(brain_mask, pvals, 1)
    tvals_masked = np.where(brain_mask, tvals, 0)
    
    # Remove NaNs
    pvals_masked = np.where(np.isnan(pvals_masked), 1, pvals_masked)
    tvals_masked = np.where(np.isnan(tvals_masked), 0, tvals_masked)
    
    print(f"Non-zero t-values: {np.sum(tvals_masked != 0)}")
    
    if only_brain_mask:
        brain_mask_flat = brain_mask.flatten()
        print("sum boolean brain mask ",np.sum(brain_mask_flat))
        expected = int(np.sum(brain_mask_flat) * 0.10)
        print(f"Expected (10% of brain): ~{expected}")
        
    else:
        expected = int(len(df) * 0.10)
        brain_mask_flat = brain_mask.flatten()
        top10_in_brain = np.sum(brain_mask_flat[top10_indices])
        print(f"Expected (10% of all): {expected}")
        print(f"Of those, inside brain: {top10_in_brain}")

    new_img = new_img_like(mask_img , tvals_masked)
    fig = plt.figure(figsize=(20, 10))

    display = plotting.plot_glass_brain(
        new_img,
        display_mode="ortho",
        colorbar=True,
        cmap=plt.cm.coolwarm,
        plot_abs=False ,
        alpha = 0.6 ,
        threshold=0,
        title="forward map voxelwise VBM",
        figure = fig)

    cbar = display._cbar  # Access the colorbar object
    cbar.ax.tick_params(labelsize=20)  # Set the font size for the color bar labels
    plotting.show() 

    if save_fig:
        output_png = IMG_PATH_FWD_MAP_PNG + f"VBM_voxelwise_by_fold_10percent.png"
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {output_png}")
    plt.close()


def get_ROI_Neuromorphometrics_from_voxelwiseVBM_cov_by_fold(save_dataframe_summary=True):
    """
    Saves the mean covariances within each Neuromorphometrics ROI

    Get the ROIs of importance in the Neuromorphometrics atlas  
        for haufe coefficients (covariances) estimated from forward maps computed from voxel-wise VBM images in a 
        LOSO-CV binary classification framework (with 12 folds/sites). 
    
    """
    cov_arr = np.load(COVARIANCES_VBM_VOXELWISE_BY_FOLD)
    print("cov_arr[0] ",cov_arr.shape[0], type(cov_arr[0]))
    
    sites_list = get_predict_sites_list()
    print("sites/folds :", sites_list)
    all_fold_data = []

    for i in range(cov_arr.shape[0]):        
        
        cov_fold = cov_arr[i]
        # print(f"fold{i+1} covariances arr shape ", cov_fold.shape)

        ref_im = nib.load(VOL_FILE_VBM)
        ref_arr = ref_im.get_fdata()
        labels = sorted(set(np.unique(ref_arr).astype(int)) - {0})  # 136 labels --> 'Left Inf Lat Vent', 'Right vessel', 'Left vessel' missing in data

        _, index_to_labels_roi = get_labels_indices_correspondencies_neuromorphometrics()

        ref_arr = np.array(ref_arr)

        ref_arr = ref_arr.flatten()
        cov_fold = cov_fold.flatten()

        max_abs_val = -np.inf
        roi_with_max_abs = None

        for roi in labels: # integer labels of atlas nifti file (one int label encodes one roi)
            indices_roi = np.where(ref_arr == roi)
            cov_for_this_roi = cov_fold[indices_roi]

            total_voxels_in_roi = len(cov_for_this_roi)

            # remove values equal to 0
            nonzero_mask = cov_for_this_roi != 0
            cov_for_this_roi = cov_for_this_roi[nonzero_mask]

            if len(cov_for_this_roi)>0:
                count_positive = np.sum(cov_for_this_roi > 0)
                count_negative = np.sum(cov_for_this_roi < 0)
                # "sign" prend la valeur du signe majoritaire des covariances dans la ROI
                sign = "+" if count_positive > count_negative else ("-" if count_positive < count_negative else "=")
                mean_of_abs_cov_for_this_roi = np.mean(np.abs(cov_for_this_roi))
                max_abs_for_this_roi = np.max(np.abs(cov_for_this_roi))
                nb_nonzero = np.sum(nonzero_mask)
            else:
                mean_of_abs_cov_for_this_roi = 0
                max_abs_for_this_roi = 0
                sign = "="

            if total_voxels_in_roi > 0:
                pct_nonzero = (nb_nonzero / total_voxels_in_roi) * 100
            else:
                pct_nonzero = 0.0

            if nb_nonzero!=total_voxels_in_roi: print("\n\n!!! nb_nonzero!=total_voxels_in_roi in ",roi_name, pct_nonzero,"\n\n")

            if roi in index_to_labels_roi:
                roi_name = index_to_labels_roi[roi]
            else:
                roi_name = f"Unknown_ROI_{roi}"  # Fallback for unmapped ROIs
            
            # get name of ROI with maximum absolute value (only for printed part below)
            if max_abs_for_this_roi > max_abs_val:
                max_abs_val = max_abs_for_this_roi
                roi_with_max_abs = roi_name

            # storing fold's ROI data
            all_fold_data.append({
                'ROI': roi_name,
                'haufe_coefficients': mean_of_abs_cov_for_this_roi,
                'site': sites_list[i],
                'sign': sign
                # 'percentage_nonzero_voxels': pct_nonzero # they're all 100%, no need to save
            })

            # print(f"{roi_name}: mean={mean_of_abs_cov_for_this_roi:.4f}, sign={sign}, n_voxels={nb_nonzero}")

            # print("\nROI with maximum absolute value:", roi_with_max_abs)
            # print("Maximum absolute value:", max_abs_val)   
            # def top_n_keys_with_highest_values(d, n=10):
            #     # Sort the dictionary by values in descending order and get the top n keys
            #     sorted_keys = sorted(d, key=d.get, reverse=True)[:n]
            #     return sorted_keys
            # def top_n_keys_with_lowest_values(d, n=10):
            #     # Sort the dictionary by values in descending order and get the top n keys
            #     sorted_keys = sorted(d, key=d.get)[:n]
            #     return sorted_keys
            # print("\n\ntop 20 absolute tvalues in rois: \n",top_n_keys_with_highest_values(res_dict_cov, 20),"\n\n\n")
            # print("top highest (positive) 10 values signed found in rois : \n", top_n_keys_with_highest_values(res_dict_cov, 10),
            #     "\ntop lowest (negative) 10 values signed found in rois: \n",top_n_keys_with_lowest_values(res_dict_cov,10))
            # print(res_dict_cov)
            # print("\n\n",roi_signs)

    df_summary = pd.DataFrame(all_fold_data)
    print(df_summary)

    if save_dataframe_summary:
        base_name = f"VBM_voxelwise_by_fold_covariances_voxels_to_ROI"
        df_summary.to_csv(os.path.join(REPORTS_PATH_FWD_MAP, f"{base_name}.csv"), index=False)
        df_summary.to_excel(os.path.join(REPORTS_PATH_FWD_MAP, f"{base_name}.xlsx"), index=False)
        print("\nSaved summary to:",os.path.join(REPORTS_PATH_FWD_MAP, f"{base_name}"))

    return df_summary

def get_ROI_Destrieux_from_vertexwise_cov_by_fold(save_dataframe_summary=False):
    """
    Saves the mean covariances within each Destrieux ROI

    Get the ROIs of importance in the Destrieux atlas for covariances computed 
    from vertex-wise SBM images in a LOSO-CV binary classification framework (with 12 folds/sites).
    """
    cov_lh_all_folds = np.load(COV_SBM_VERTEXWISE_LH_BY_FOLD)
    cov_rh_all_folds = np.load(COV_SBM_VERTEXWISE_RH_BY_FOLD)
    list_sites = get_predict_sites_list()
    all_fold_data = []

    for fold_idx, site in enumerate(list_sites):
        cov_lh = cov_lh_all_folds[fold_idx]
        cov_rh = cov_rh_all_folds[fold_idx]
        print(np.shape(cov_lh))

        # assert np.shape(cov_lh)==(163842, 3) # ico 7
        # assert np.shape(cov_rh)==(163842, 3) # ico 7
        assert np.shape(cov_lh)== (10242, 3) # ico 5
        assert np.shape(cov_rh)== (10242, 3) # ico 5
        metrics=["thickness", "curv", "sulc"]

        ###============= get the ROI means from vertexwise covariances ==================###
        lh_names, rh_names ,lh_labels, rh_labels = get_destrieux_ico5_names_and_labels() #get_destrieux_lh_rn_names_and_labels()
        # checking that they're the same roi as in sbm roi list
        all_rois = lh_names+rh_names
        all_rois=[r for r in all_rois if "Unknown" not in r]
        dfroi, list_rois = get_sbm_roi()
        list_rois = [r.replace("_area", "") for r in list_rois if r.endswith("_area")] # get roi names without endstring for measure type
        # ['lh_Medial_wall', 'rh_Medial_wall'] are in all_rois but not in list_rois
        all_rois = [r for r in all_rois if "Medial_wall" not in r]
        assert set(all_rois)==set(list_rois) # make sure we have the same cortical roi names as in the SBM ROI dataframe (Destrieux atlas)

        for metric_idx, metric in enumerate(metrics):
            # loop through metrics

            # Left hemisphere
            for idx, roi_name in enumerate(lh_names):
                roi_vertices = (lh_labels == idx)
                total_vertices = roi_vertices.sum()

                if total_vertices > 0:
                    vals = cov_lh[:,metric_idx][roi_vertices]
                    # remove zeros
                    nonzero_mask = vals!=0
                    vals_nonzero = vals[nonzero_mask]

                    if len(vals_nonzero)>0:
                        # signed mean rule: sign determined by majority of positive vs negative values
                        count_pos = np.sum(vals_nonzero > 0)
                        count_neg = np.sum(vals_nonzero < 0)
                        sign = "+" if count_pos > count_neg else ("-" if count_pos < count_neg else "=")
                        mean_abs_cov = np.mean(np.abs(vals_nonzero))
                        nb_nonzero = np.sum(nonzero_mask)
                    else:
                        mean_abs_cov = 0
                        nb_nonzero = 0
                        sign = "="

                    pct_nonzero = (nb_nonzero / total_vertices) * 100 if total_vertices > 0 else 0.0

                    # print ROIs that contain vertices with covariances equal to zero
                    if nb_nonzero!=total_vertices: 
                        print(f"\n!!! {roi_base_name} contains vertices with covariances equal to zero : nb_nonzero ({nb_nonzero}) != total_vertices ({total_vertices}) in {roi_name} percentage {pct_nonzero}\n")

                    roi_base_name = roi_name.replace(f"_{metric}", "")

                    all_fold_data.append({
                            'ROI': roi_base_name,
                            'haufe_coefficients': mean_abs_cov,
                            'site': site,
                            'sign': sign,
                            'measure': metric,
                            'percentage_nonzero_vertices': pct_nonzero
                        })
                
            # Right hemisphere
            for idx, roi_name in enumerate(rh_names):
                roi_vertices = (rh_labels == idx)
                total_vertices = roi_vertices.sum()

                if total_vertices > 0:
                    vals = cov_rh[:,metric_idx][roi_vertices]
                    # remove zeros
                    nonzero_mask = vals!=0
                    vals_nonzero = vals[nonzero_mask]

                    if len(vals_nonzero)>0:
                        # signed mean rule: sign determined by majority of positive vs negative values
                        count_pos = np.sum(vals_nonzero > 0)
                        count_neg = np.sum(vals_nonzero < 0)
                        sign = "+" if count_pos > count_neg else ("-" if count_pos < count_neg else "=")
                        mean_abs_cov = np.mean(np.abs(vals_nonzero))
                        nb_nonzero = np.sum(nonzero_mask)
                    else:
                        mean_abs_cov = 0
                        nb_nonzero = 0
                        sign = "="

                    pct_nonzero = (nb_nonzero / total_vertices) * 100 if total_vertices > 0 else 0.0
                    if nb_nonzero!=total_vertices: print(f"\n!!! nb_nonzero ({nb_nonzero}) != total_vertices ({total_vertices}) in {roi_name} percentage {pct_nonzero}\n")

                    # removing measure suffix
                    roi_base_name = roi_name.replace(f"_{metric}", "")

                    all_fold_data.append({
                            'ROI': roi_base_name,
                            'haufe_coefficients': mean_abs_cov,
                            'site': site,
                            'sign': sign,
                            'measure': metric,
                            'percentage_nonzero_vertices': pct_nonzero
                        })

    # create dataframe from all folds
    df_summary = pd.DataFrame(all_fold_data)
    
    if save_dataframe_summary:
        df_summary.to_csv(os.path.join(REPORTS_PATH_FWD_MAP, 
                                   "SBM_vertexwise_by_fold_summary_by_ROI_all_folds_ico5.csv"), index=False)
        df_summary.to_excel(os.path.join(REPORTS_PATH_FWD_MAP, 
                                   "SBM_vertexwise_by_fold_summary_by_ROI_all_folds_ico5.xlsx"), index=False)
        print(f"\nSaved summary to: {REPORTS_PATH_FWD_MAP}SBM_vertexwise_by_fold_summary_by_ROI_all_folds_ico5")
    
    print(f"\nDataFrame shape: {df_summary.shape}")
    print(df_summary)
    
    return df_summary

def save_vertexwise_summary_stats(save_summary_statistics=False, save_tvalues_array=False, save_pvalues_array=False):
    """saves summary statistics for vertexwise data: computes p and t values for each vertex for thickness, curvature, and sulcation measures"""
    lh_cov_vertex = np.load(COV_SBM_VERTEXWISE_LH_BY_FOLD)
    rh_cov_vertex = np.load(COV_SBM_VERTEXWISE_RH_BY_FOLD)
    dict_covs = {"lh":lh_cov_vertex, "rh":rh_cov_vertex}

    for hemisphere in ["lh","rh"]:
        print("hemisphere :",hemisphere)
        print(np.shape(dict_covs[hemisphere]), np.shape(dict_covs[hemisphere]))
        n_folds = dict_covs[hemisphere].shape[0] # should be 12

        assert n_folds==12, "wrong number of folds!"

        SBM_vertexwise_measures = ["thickness", "curv", "sulc"]

        for i in range(3):
            print(i, "  ",SBM_vertexwise_measures[i])
            summary_df , pvalues, tvalues = get_stats(dict_covs[hemisphere][:,:,i], n_folds)
            alpha = 1e-5 # just for printing, otherwise not used in this function
            print(f"number of significant pvalues<{alpha} ",np.sum(pvalues<alpha))
            suffix = f"{SBM_vertexwise_measures[i]}_{hemisphere}"

            if save_summary_statistics:
                output_csv = REPORTS_PATH_FWD_MAP + f"SBM_vertexwise_haufe_covariances_by_fold_summary_{suffix}.csv"
                summary_df.to_csv(output_csv, index=False)
                print(f"\nSaved summary statistics to {output_csv}")

            if save_tvalues_array: 
                np.save(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_tvalues.npy", tvalues)
            if save_pvalues_array:
                np.save(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_pvalues.npy", pvalues)
            
            # Print summary
            summary_df_sorted = summary_df.sort_values(by="pvalue")
            print(summary_df_sorted)
            print(f"\nTotal vertices: {len(summary_df_sorted)}")


def get_lh_rh_tval_pval(measure):
    def get_hemi_vals(hemisphere):
        suffix = f"{measure}_{hemisphere}"
        tvalues = np.load(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_tvalues.npy")
        pvalues = np.load(REPORTS_PATH_FWD_MAP+f"SBM_vertexwise_by_fold_{suffix}_array_pvalues.npy")
        # select significant tvalues
        n_features = len(pvalues)
        n_top10percent = int(n_features * 0.10)
        
        # Get indices of top n_top lowest p-values
        top_indices = np.argsort(pvalues)[:n_top10percent]
        
        # Create mask for top features
        top_mask = np.zeros(n_features, dtype=bool)
        top_mask[top_indices] = True
        
        # Select t-values for top features
        tvalues = np.where(top_mask, tvalues, 0)
        
        print(f"Top 10% vertices ({n_top10percent}): "
                f"p-value range [{pvalues[top_indices].min():.2e}, {pvalues[top_indices].max():.2e}]")
    
        print("nb of significant tvalues :",np.sum(tvalues>0))
        # replace zeros with NaN (better for plotting)
        tvalues[tvalues == 0] = np.nan
        return tvalues, pvalues
    
    t_lh, p_lh = get_hemi_vals("lh")
    t_rh, p_rh = get_hemi_vals("rh")
    return t_lh, p_lh, t_rh, p_rh

def stat_summary(x):
    """ fonction du script d'Edouard """
    """_summary_

    Parameters
    ----------
    x : _type_
        _description_

    Returns
    -------
    _type_
        _description_
    Example
    -------
    >>> import numpy as np
    >>> import scipy.stats as stats
    stat_summary([1, 2, 3, 4, 5])
    stat_summary(np.arange(0, 10).reshape(5, 2))
    {'mean': 3.0, 'std': 1.5811388300841898, 'zscore': 1.8973665961010275, 'tvalue': 3.1622776601683795, 'pvalue': 0.012701
    """
    n = len(x)
    mean = np.mean(x, axis=0)
    std = np.std(x, ddof=1, axis=0)
    zscore = (mean - 0) / std# if std != 0 else np.nan
    tvalue, pvalue = stats.ttest_1samp(x, 0)
    ci = stats.t.interval(0.95, n-1, loc=mean, scale=std/np.sqrt(n))# if n > 1 else (np.nan, np.nan)
    return {
        'mean': mean,
        'std': std,
        'zscore': zscore,
        'tvalue': tvalue,
        'pvalue': pvalue,
        'ci_lower': ci[0],
        'ci_upper': ci[1]
    }

def roi_stat_summary(df, value_col='test_ROCAUC', roi_col='ROI'):
    """ fonction du script d'Edouard """
    summary = []
    for roi, group in df.groupby(roi_col):
        stats_dict = stat_summary(group[value_col])
        stats_dict[roi_col] = roi
        summary.append(stats_dict)
    summary_df = pd.DataFrame(summary)
    summary_df = summary_df.sort_values('pvalue')
    # Move roi_col to be the first column
    cols = [roi_col] + [col for col in summary_df.columns if col != roi_col]
    summary_df = summary_df[cols]
    # Bonferroni correction for multiple comparisons
    n_tests = len(summary_df)
    summary_df['pvalue_bonferroni'] = summary_df['pvalue'] * n_tests
    summary_df['pvalue_bonferroni'] = summary_df['pvalue_bonferroni'].clip(upper=1.0)
    return summary_df

def plot_vertexwise_tvalues(save_fig=False):
    for measure in ["thickness","area","sulcation"]:

        tvalues_lh, pvalues_lh, tvalues_rh, pvalues_rh = get_lh_rh_tval_pval(measure)

        fsaverage = datasets.fetch_surf_fsaverage('fsaverage7')
        if np.all(tvalues_lh[np.isfinite(tvalues_lh)] <= 0) and np.all(tvalues_rh[np.isfinite(tvalues_rh)] <= 0):
            cmap='Blues_r'
        else: 
            cmap='coolwarm'

        print(tvalues_lh.shape , tvalues_rh.shape) # (163842,) (163842,)

        fig_lh, axes = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, figsize=(12, 5), constrained_layout=True)
        plotting.plot_surf_stat_map(
            fsaverage.infl_left,
            stat_map=tvalues_lh,
            hemi='left',
            view='lateral',
            bg_map=fsaverage.sulc_left,
            colorbar=True,
            title=f"Left hemisphere vertex-wise lateral {measure}",
            axes=axes[0],
            cmap=cmap,
            threshold=1e-10
        )
        plotting.plot_surf_stat_map(
            fsaverage.infl_left,
            stat_map=tvalues_lh,
            hemi='left',
            view='medial',
            bg_map=fsaverage.sulc_left,
            colorbar=False,
            title=f"Left hemisphere vertex-wise medial {measure}",
            axes=axes[1],
            cmap=cmap,
            threshold=1e-10
        )

        plt.subplots_adjust(wspace=0.1, left=0.05, right=0.95)
        suffix_img = f"{measure}_lh_10percent"
        path_img_lh = IMG_PATH_FWD_MAP_PNG + f"SBM_vertexwise_by_fold_{suffix_img}.png"
        # plotting.show()

        if save_fig:
            plt.savefig(path_img_lh, dpi=300)  
            print("image saved to ",path_img_lh)
        plt.close()

        fig_rh, axes = plt.subplots(1, 2, subplot_kw={'projection': '3d'}, figsize=(12, 5), constrained_layout=True)
        # Plot right hemisphere thickness
        plotting.plot_surf_stat_map(
            fsaverage.infl_right,
            stat_map=tvalues_rh,
            hemi='right',
            view='lateral',
            bg_map=fsaverage.sulc_right,
            colorbar=True,
            axes=axes[0],
            title=f"Right hemisphere vertex-wise lateral {measure}",
            cmap=cmap,
            threshold=1e-10
        )
        plotting.plot_surf_stat_map(
            fsaverage.infl_right,
            stat_map=tvalues_rh,
            hemi='right',
            view='medial',
            bg_map=fsaverage.sulc_right,
            colorbar=False,
            title=f"Right hemisphere vertex-wise medial {measure}",
            axes=axes[1],
            cmap=cmap,
            threshold=1e-10
        )

        plt.subplots_adjust(wspace=0.1, left=0.05, right=0.95)
        suffix_img = f"{measure}_rh_10percent"
        path_img_rh = IMG_PATH_FWD_MAP_PNG + f"SBM_vertexwise_by_fold_{suffix_img}.png"

        if save_fig: 
            plt.savefig(path_img_rh, dpi=300)  
            # plotting.show()
            print("image saved to ",path_img_rh)
        plt.close()
        
def ROI_plot_from_vertex_mean_over_ROI_statistics():
    SBM_vertexwise_to_ROI_summary = pd.read_csv(ROOT+"models/feature_importance/SBM_vertexwise_by_fold_summary_by_ROI_all_folds_summary.csv")
    print(SBM_vertexwise_to_ROI_summary)
    df_vertex_sign = pd.read_csv(ROOT+"reports/forward_maps_2026/SBM_vertexwise_by_fold_summary_by_ROI_all_folds.csv")
    df_vertex_sign=df_vertex_sign[df_vertex_sign["measure"]=="thickness"]
    
    df_vertex_sign['sign'] = df_vertex_sign['sign'].str.strip()
    # counts
    counts = df_vertex_sign.groupby('ROI')['sign'].value_counts().unstack(fill_value=0)

    # Rename for clarity
    counts = counts.rename(columns={'+': 'count_+', '-': 'count_-'})

    # Majority with tie --> "-"
    counts['majority_sign'] = counts.apply(
        lambda row: '-' if row['count_+'] == row['count_-'] else (
            '+' if row['count_+'] > row['count_-'] else '-' ), axis=1)

    # Reset index to get ROI as column
    result = counts.reset_index()

    signs_dict = dict(zip(result["ROI"], result["majority_sign"]))
    df_top10 = get_top_10(SBM_vertexwise_to_ROI_summary)

    for k, v in signs_dict.items():
        if v == "-":
            df_top10.loc[df_top10["ROI"] == k, "tvalue"] *= -1

    print(df_top10)    
    dict_sbm_plot = dict(zip(df_top10['ROI'], df_top10['tvalue']))

    print(f"Total ROIs: {len(SBM_vertexwise_to_ROI_summary)}")
    print(f"Selected ROIs (10%): {len(dict_sbm_plot)}")

    if len(dict_sbm_plot) > 0 :
        print("warning: if you choose to save fig, change name to prevent over-writing plots previously saved for ROI")
        create_SBM_plot_from_dict_roi_cov(dict_cov=dict_sbm_plot, save_fig=False, measure="thickness")

def main():
    # plots_vbm_roi_10percent() # plots VBM_ROIwise_by_fold_10percent_lowest_pvalues.png
    # plot_sbm_roi_10percent() # plots thickness_SBM_ROI_10percent.png (plots left and right hemispheres one after the other)
    # save_voxelwise_summary_stats(True) # save summary df of statistics computed voxel-wise
    # plot_voxelwise_tvalues(only_brain_mask=True)
    # plot_vertexwise_tvalues(save_fig=True)
    ROI_plot_from_vertex_mean_over_ROI_statistics()
    



if __name__=="__main__":
    main()

