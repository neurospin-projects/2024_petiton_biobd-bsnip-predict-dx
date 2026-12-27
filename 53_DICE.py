import pandas as pd
import numpy as np
import sys, re, os, json
import nibabel as nib
from nilearn import surface
from nibabel.freesurfer import io as fsio
from collections import Counter
from nilearn import plotting
from nilearn import datasets

import matplotlib.pyplot as plt
# inputs
IMAGE_VOXELWISE_VBM_FWDMAP_PATH = "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/reports/forward_maps_VBM_voxelwise.nii"
COVARIANCES_SBM_VERTEXWISE_MNI_VOL = "/neurospin/tmp/nsap/passeplat/forwardmaps/group/forwardmap.thickness.fsaverage7.MNI.1.5.nii.gz"
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR=ROOT+"data/processed/"
BINARY_BRAIN_MASK = DATA_DIR+"mni_cerebrum-gm-mask_1.5mm.nii.gz"
SURFACE_LH = "/drf/local/freesurfer/subjects/fsaverage/surf/lh.white"
SURFACE_RH = "/drf/local/freesurfer/subjects/fsaverage/surf/rh.white"
LEFT_HEMI_SBM_PATH = "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/reports/covariances_fwd_model_SBM_vertexwise_reshaped_lh_L2LR.npy"
RIGHT_HEMI_SBM_PATH = "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/reports/covariances_fwd_model_SBM_vertexwise_reshaped_rh_L2LR.npy"
DESTRIEUX_LH = "/drf/local/freesurfer/subjects/fsaverage/label/lh.aparc.a2009s.annot"
DESTRIEUX_RH = "/drf/local/freesurfer/subjects/fsaverage/label/rh.aparc.a2009s.annot"

# outputs
OVERLAP_PATH = ROOT+"reports/forwardmaps_images/overlap.png"



cov_VBM = nib.load(IMAGE_VOXELWISE_VBM_FWDMAP_PATH)
cov_VBM_data = cov_VBM.get_fdata()

print("map VBM MNI volume forward map to vertices...")
# Map volume to left hemisphere vertices
lh_data = surface.vol_to_surf(cov_VBM, SURFACE_LH, interpolation='linear')
# Map volume to right hemisphere vertices
rh_data = surface.vol_to_surf(cov_VBM, SURFACE_RH, interpolation='linear')
concatenated_arr_vbm = np.concatenate([lh_data, rh_data])

print("VBM Left hemisphere shape:", lh_data.shape)   # 163842
print("VBM Right hemisphere shape:", rh_data.shape)  # 163842

# forward maps vertex wise SBM

left_hemi_sbm = np.load(LEFT_HEMI_SBM_PATH)
left_hemi_sbm = np.squeeze(left_hemi_sbm)
left_hemi_sbm = left_hemi_sbm[:,0]

right_hemi_sbm = np.load(RIGHT_HEMI_SBM_PATH)
right_hemi_sbm = np.squeeze(right_hemi_sbm)
right_hemi_sbm = right_hemi_sbm[:,0]
print("SBM Left hemisphere shape:", left_hemi_sbm.shape)   # 163842
print("SBM Right hemisphere shape:", right_hemi_sbm.shape)  # 163842

concatenated_arr_sbm = np.concatenate([left_hemi_sbm, right_hemi_sbm])

threshold = 0.90
thr_vbm = np.quantile(np.abs(concatenated_arr_vbm), threshold)
thr_sbm = np.quantile(np.abs(concatenated_arr_sbm), threshold)
print(str(threshold*100),"th percentile vbm ", thr_vbm)
print(str(threshold*100),"th percentile sbm", thr_sbm)

# apply threshold
vbm_thr = np.abs(concatenated_arr_vbm) >= thr_vbm
sbm_thr = np.abs(concatenated_arr_sbm) >= thr_sbm

# binarize to compute DICE
vbm_bin = vbm_thr.astype(int)
sbm_bin = sbm_thr.astype(int)

print("Unique values in VBM binarized vertices:", np.unique(vbm_bin))
print("Unique values in SBM binarized vertices:", np.unique(sbm_bin))

intersection_bin = vbm_bin * sbm_bin
intersection_sum = np.sum(intersection_bin)
size_sum = np.sum(vbm_bin) + np.sum(sbm_bin)

dice = 2.0 * intersection_sum / size_sum if size_sum > 0 else 0.0

print("DICE similarity:", dice)
"""
Avec un threshold de 95e percentile, on a 

DICE similarity: 0.07158986878242295 (7%)

au 90e percentile on a :
DICE similarity: 0.11639049101284751 (12%)

au 85e on a :
DICE similarity: 0.1598071328301426 (16%)
"""

intersection_indices = np.where(intersection_bin)[0]  # indices of overlapping vertices
n_vertices_lh = lh_data.shape[0]  # 163842
print("n_vertices_lh ",n_vertices_lh,"== 163842")

# overlapping vertices
lh_overlap = intersection_indices[intersection_indices < n_vertices_lh]
rh_overlap = intersection_indices[intersection_indices >= n_vertices_lh] - n_vertices_lh

# Load annotation
labels_lh, ctab_lh, names_lh = fsio.read_annot(DESTRIEUX_LH)
labels_rh, ctab_rh, names_rh = fsio.read_annot(DESTRIEUX_RH)

lh_regions = [names_lh[labels_lh[v]] for v in lh_overlap]
rh_regions = [names_rh[labels_rh[v]] for v in rh_overlap]


# number of overlapping vertices per region
lh_counts = Counter(lh_regions)
rh_counts = Counter(rh_regions)

# total number of vertices per ROI (for percentage)
unique_labels_lh = np.unique(labels_lh)
roi_sizes_lh = {names_lh[label]: np.sum(labels_lh == label) for label in unique_labels_lh}

unique_labels_rh = np.unique(labels_rh)
roi_sizes_rh = {names_rh[label]: np.sum(labels_rh == label) for label in unique_labels_rh}

# creating vertex-wise percentage arrays to fill with overlap btw vbm and sbm (in %)
vertex_percent_lh = np.zeros(labels_lh.shape[0])
vertex_percent_rh = np.zeros(labels_rh.shape[0])

# converting names of annotations to string
names_lh_str = [n.decode() if isinstance(n, bytes) else n for n in names_lh]
names_rh_str = [n.decode() if isinstance(n, bytes) else n for n in names_rh]

# computing percentage overlap per ROI
print("Left hemisphere overlap (% of ROI vertices):")
for region, count in lh_counts.items():
    region_str = region.decode().strip() if isinstance(region, bytes) else str(region).strip()
    matches = np.where(np.array(names_lh_str) == region_str)[0]
    if len(matches) == 0:
        print("No match for LH region:", region_str)
        continue
    idx = matches[0]
    pct = (count / roi_sizes_lh[region]) * 100
    vertex_percent_lh[labels_lh == idx] = pct

print("\nRight hemisphere overlap (% of ROI vertices):")
for region, count in rh_counts.items():
    region_str = region.decode().strip() if isinstance(region, bytes) else str(region).strip()
    matches = np.where(np.array(names_rh_str) == region_str)[0]
    if len(matches) == 0:
        print("No match for RH region:", region_str)
        continue
    idx = matches[0]
    pct = (count / roi_sizes_rh[region]) * 100
    vertex_percent_rh[labels_rh == idx] = pct


fig, axes = plt.subplots(2, 2, subplot_kw={'projection':'3d'}, figsize=(16,12), constrained_layout=True)
fsaverage = datasets.fetch_surf_fsaverage('fsaverage7')
vmax = max(np.nanmax(vertex_percent_lh), np.nanmax(vertex_percent_rh))
threshold = 5  # percent

# set all values under 5 (when the overlap is less than 5% of the ROI) to NaN in order to have
# the background displayed and not dark blue, to highlight the ROIs with higher overlaps
vertex_percent_lh_thr = vertex_percent_lh.copy()
vertex_percent_lh_thr[vertex_percent_lh_thr < threshold] = np.nan

vertex_percent_rh_thr = vertex_percent_rh.copy()
vertex_percent_rh_thr[vertex_percent_rh_thr < threshold] = np.nan

# Left hemisphere lateral
plotting.plot_surf_stat_map(
    fsaverage.infl_left,
    stat_map=vertex_percent_lh_thr,
    hemi='left',
    view='lateral',
    bg_map=fsaverage.sulc_left,
    cmap='viridis',
    colorbar=True,
    vmin=0,
    axes=axes[0,0]
)

# Left hemisphere medial
plotting.plot_surf_stat_map(
    fsaverage.infl_left,
    stat_map=vertex_percent_lh_thr,
    hemi='left',
    view='medial',
    bg_map=fsaverage.sulc_left,
    colorbar=True,
    cmap='viridis',
    vmin=0,
    axes=axes[1,0]
)

# Right hemisphere lateral
plotting.plot_surf_stat_map(
    fsaverage.infl_right,
    stat_map=vertex_percent_rh_thr,
    hemi='right',
    view='lateral',
    bg_map=fsaverage.sulc_right,
    cmap='viridis',
    colorbar=True,
    vmin=0,
    axes=axes[0,1]
)

# Right hemisphere medial
plotting.plot_surf_stat_map(
    fsaverage.infl_right,
    stat_map=vertex_percent_rh_thr,
    hemi='right',
    view='medial',
    bg_map=fsaverage.sulc_right,
    colorbar=True,
    cmap='viridis',
    vmin=0,
    axes=axes[1,1]
)

plt.savefig(OVERLAP_PATH, dpi=300)
plt.close(fig)


"""
at threshold = 0.90:


Left hemisphere:

Highest overlaps were in superior frontal gyrus (S_front_sup: 27%), 
orbital lateral sulcus (S_orbital_lateral: 9%), occipital and pre/postcentral sulci (~4–5%), 
 and several other frontal, temporal, and insular regions (1–5%).

Right hemisphere:

Highest overlaps in superior temporal transverse sulcus (S_temporal_transverse: 12%), 
superior occipital/occipital sulci (S_oc_sup_and_transversal: 11%), 
and superior frontal sulcus (S_front_sup: 10%), 
with smaller overlaps in parietal, frontal, and insular regions


details:
Left hemisphere overlap (% of ROI vertices):
b'S_front_sup': 27.19%
b'G_and_S_cingul-Ant': 1.70%
b'G_pariet_inf-Supramar': 1.56%
b'G_front_middle': 2.38%
b'S_precentral-sup-part': 3.25%
b'S_orbital_med-olfact': 3.65%
b'S_circular_insula_ant': 0.67%
b'S_oc_sup_and_transversal': 4.18%
b'G_temp_sup-Lateral': 0.11%
b'G_temporal_middle': 2.94%
b'S_oc_middle_and_Lunatus': 5.36%
b'S_postcentral': 4.03%
b'G_temp_sup-G_T_transv': 0.42%
b'S_circular_insula_sup': 1.78%
b'S_temporal_sup': 2.59%
b'S_front_inf': 4.55%
b'Lat_Fis-post': 2.48%
b'S_orbital_lateral': 9.27%
b'G_front_sup': 1.06%
b'G_front_inf-Triangul': 1.09%
b'S_intrapariet_and_P_trans': 1.22%
b'S_oc-temp_lat': 0.45%
b'S_front_middle': 4.51%
b'S_parieto_occipital': 2.12%
b'S_precentral-inf-part': 3.24%
b'G_cingul-Post-dorsal': 0.46%
b'G_and_S_occipital_inf': 0.31%
b'G_and_S_frontomargin': 1.50%
b'S_collat_transv_ant': 1.22%
b'G_parietal_sup': 0.07%
b'G_oc-temp_med-Lingual': 0.40%
b'G_and_S_cingul-Mid-Ant': 0.61%
b'G_orbital': 0.36%
b'S_temporal_inf': 1.53%
b'G_and_S_transv_frontopol': 1.44%
b'G_rectus': 0.33%
b'G_front_inf-Opercular': 0.83%
b'S_central': 0.08%
b'S_temporal_transverse': 1.77%
b'G_temporal_inf': 0.12%
b'S_orbital-H_Shaped': 0.09%
b'G_Ins_lg_and_S_cent_ins': 0.26%
b'S_circular_insula_inf': 0.04%
b'G_insular_short': 0.11%
b'G_postcentral': 0.03%
b'S_oc-temp_med_and_Lingual': 0.04%

Right hemisphere overlap (% of ROI vertices):
b'S_front_sup': 10.68%
b'S_intrapariet_and_P_trans': 5.80%
b'S_postcentral': 4.61%
b'G_parietal_sup': 0.66%
b'G_and_S_occipital_inf': 0.29%
b'G_and_S_cingul-Mid-Post': 0.72%
b'S_precentral-inf-part': 3.11%
b'S_oc_sup_and_transversal': 11.40%
b'G_occipital_sup': 1.95%
b'S_temporal_transverse': 12.35%
b'S_temporal_sup': 0.04%
b'S_front_middle': 1.80%
b'G_front_sup': 0.41%
b'G_front_inf-Opercular': 2.10%
b'G_oc-temp_lat-fusifor': 0.57%
b'G_temporal_middle': 0.10%
b'S_parieto_occipital': 0.37%
b'S_front_inf': 0.93%
b'G_pariet_inf-Supramar': 0.05%
b'G_and_S_transv_frontopol': 0.12%
b'G_and_S_frontomargin': 1.55%
b'G_precuneus': 0.36%
b'G_and_S_cingul-Ant': 1.16%
b'S_subparietal': 1.38%
b'G_cingul-Post-dorsal': 1.08%
b'S_oc-temp_med_and_Lingual': 1.59%
b'G_front_middle': 0.81%
b'S_circular_insula_ant': 0.43%
b'S_circular_insula_sup': 0.04%
b'Pole_temporal': 0.06%
b'G_Ins_lg_and_S_cent_ins': 0.64%
b'S_central': 0.13%
b'S_interm_prim-Jensen': 0.25%
b'G_oc-temp_med-Lingual': 0.04%
b'G_precentral': 0.05%
b'G_postcentral': 0.03%
b'S_oc-temp_lat': 0.11%
b'S_precentral-sup-part': 0.05%
b'G_temporal_inf': 0.04%
b'Pole_occipital': 0.18%
b'G_and_S_paracentral': 0.09%
b'G_insular_short': 0.14%

"""

#################################################
"""
mask_img = nib.load(BINARY_BRAIN_MASK)
mask = mask_img.get_fdata().astype(bool)

cov_VBM = nib.load(IMAGE_VOXELWISE_VBM_FWDMAP_PATH)
cov_VBM_data = cov_VBM.get_fdata()

cov_SBM = nib.load(COVARIANCES_SBM_VERTEXWISE_MNI_VOL)
cov_SBM_data = cov_SBM.get_fdata()
threshold = 0.80

VBM_masked = cov_VBM_data[mask]
SBM_masked = cov_SBM_data[mask]

VBM_masked_bin = (VBM_masked != 0).astype(int)
SBM_masked_bin = (SBM_masked != 0).astype(int)

intersection = np.sum(VBM_masked_bin * SBM_masked_bin)
size_sum = np.sum(VBM_masked_bin) + np.sum(SBM_masked_bin)

dice_support = 2.0 * intersection / size_sum if size_sum > 0 else 0.0
print("DICE without thresholding: (support overlap, nonzero voxels):", dice_support)

print("VBM: Nonzero proportion without mask:", np.mean(cov_VBM_data != 0))
print("Masked voxel count:", np.sum(mask))
print("Total voxel count:", cov_VBM_data.size)
print("SBM: Nonzero proportion without mask:", np.mean(cov_SBM_data != 0))
print("Masked voxel count:", np.sum(mask))
print("Total voxel count:", cov_SBM_data.size)

thr_vbm = np.quantile(np.abs(VBM_masked), threshold)
thr_sbm = np.quantile(np.abs(SBM_masked), threshold)
print("95th percentile ", thr_vbm)
print("95th percentile ", thr_sbm)


assert cov_VBM_data.shape == cov_SBM_data.shape,"Error: the two images don't have the same shape!"
assert np.allclose(cov_VBM.affine, cov_SBM.affine), "Error: image affines are not identical"
assert np.allclose(cov_VBM.affine, mask_img.affine), "Mask affine differs!"

print("VBM count >= thr_vbm:", np.sum(cov_VBM_data >= thr_vbm))
print("SBM count >= thr_sbm:", np.sum(cov_SBM_data >= thr_sbm))

# apply threshold
vbm_thr = np.abs(cov_VBM_data) >= thr_vbm
sbm_thr = np.abs(cov_SBM_data) >= thr_sbm

# binarize to compute DICE
vbm_bin = vbm_thr.astype(int)
sbm_bin = sbm_thr.astype(int)

print("Unique values in VBM binarized image:", np.unique(vbm_bin))
print("Unique values in SBM binarized image:", np.unique(sbm_bin))

intersection = np.sum(vbm_bin * sbm_bin)
size_sum = np.sum(vbm_bin) + np.sum(sbm_bin)

dice = 2.0 * intersection / size_sum if size_sum > 0 else 0.0

print("DICE similarity:", dice)
"""