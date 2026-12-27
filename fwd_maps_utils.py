import pandas as pd
import numpy as np
import sys, re, os, json
import xml.etree.ElementTree as ET
from sklearn.preprocessing import StandardScaler

# VBM voxelwise data
from torchvision.transforms.transforms import Compose
from deep_learning_vbm.transforms import Crop, Padding, Normalize
from deep_learning_vbm.BD_dataset import BipolarDataset

import nibabel.freesurfer.io as fsio

# sbm data
from deep_learning_sbm.data_transforms import create_transforms_for_biobdbsnip
from deep_learning_sbm.datasets_biobdbsnip import ClassificationDataset
from surfify.utils import icosahedron, interpolate_data

sys.path.append('/neurospin/signatures/temp_sara/')
from pylearn_mulm.mulm.residualizer import Residualizer


from utils import read_pkl, save_pkl, get_reshaped_4D, remove_zeros, get_predict_sites_list

VBMLOOKUP_FILE = "/drf/local/spm12/tpm/labels_Neuromorphometrics.xml"
VOL_FILE_VBM = "/drf/local/spm12/tpm/labels_Neuromorphometrics.nii"
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR=ROOT+"data/processed/"
BINARY_BRAIN_MASK = DATA_DIR+"mni_cerebrum-gm-mask_1.5mm.nii.gz"
ROI_VBM_FILE = DATA_DIR+"VBM_ROI_allfolds_280725.csv"
ROI_SBM_FILE_DESTRIEUX = DATA_DIR+"SBM_ROI_Destrieux_allfolds_280725.csv"
ATLAS_DF = pd.read_csv(DATA_DIR+"lobes_Neuromorphometrics_with_dfROI_correspondencies.csv", sep=';')
BIOBDBSNIP_OG_DATA_DIR = "/neurospin/signatures/psysbox_analyses/202104_biobd-bsnip_cat12vbm_predict-dx/"
LEARNING_CRV_TL_DIR = ROOT+"models/VBM_TL/TL_learningcurve/"
PATH_DICT_5DE_TL_SBM=ROOT+"reports/means_TL_5DE_ypred_train_and_test_N8.pkl"
SPLITS_DICT_SBM_VERTEXWISE="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/dict_splits_test_all_trainset_sizes_N763.pkl"
MODALITIES_SBM_VERTEXWISE = ["surface-lh_data", "surface-rh_data"]
DATA_DIR_SBM_VERTEXWISE= "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/data/processed/"
ALL_SUB_ROIS_SBM = ['Left-Thalamus', 'Left-Caudate', 'Left-Putamen', 'Left-Pallidum', \
                             'Left-Hippocampus', 'Left-Amygdala', 'Left-Accumbens-area', 'Right-Thalamus',\
                                  'Right-Caudate', 'Right-Putamen', 'Right-Pallidum', 'Right-Hippocampus', \
                                    'Right-Amygdala', 'Right-Accumbens-area', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent',
                              '3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'Left-VentralDC', 'Left-vessel',
                               'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-VentralDC',
                                 'Right-vessel', 'Right-choroid-plexus', '5th-Ventricle', 'Optic-Chiasm', 'CC_Posterior', 'CC_Mid_Posterior', 
                                 'CC_Central', 'CC_Mid_Anterior', 'CC_Anterior']

PATH_SBM_DESTRIEUX="/drf/local/freesurfer-7.1.1/subjects/fsaverage_sym/label/"


def get_vbm_rois():
    dfroi = pd.read_csv(ROI_VBM_FILE)
    dfroi = remove_zeros(dfroi) # remove rois with values equal to zeros across all participants
    list_rois = [r for r in dfroi.columns if r.endswith("_CSF_Vol") or r.endswith("_GM_Vol")]
    assert len(list_rois)==280, "there should be 280 rois"
    return dfroi, list_rois

def get_labels_indices_correspondencies_neuromorphometrics():
    labels_to_index_roi = {}
    index_to_labels_roi = {}

    _ , list_rois = get_vbm_rois()

    # Extract ROI base IDs and create mappings using ATLAS_DF
    for name_abbrv in list_rois:
        baseids = ATLAS_DF[(ATLAS_DF['ROIabbr'] == name_abbrv)]["ROIbaseid"].values
        name = ATLAS_DF[(ATLAS_DF['ROIabbr'] == name_abbrv)]["ROIname"].values
        roi_name = name[0]
        int_list = list(map(int, re.findall(r'\d+', baseids[0])))
        if "Left" in roi_name: 
            if len(int_list)==2: baseid = int_list[1]
            else : baseid = int_list[0]
        else : 
            baseid = int_list[0]

        # create mappings
        labels_to_index_roi[roi_name] = baseid
        index_to_labels_roi[baseid] = roi_name
    return labels_to_index_roi, index_to_labels_roi

def get_sbm_vertex_wise_data_SML(site="Baltimore"):
    """ get X_test for chosen site as fed to SBM vertex-wise SML classifiers """
    data_dict = {}
    metadata = pd.read_csv(DATA_DIR_SBM_VERTEXWISE + "metadata.tsv", sep="\t")
    for mod in MODALITIES_SBM_VERTEXWISE:
        data_path = os.path.join(DATA_DIR_SBM_VERTEXWISE, f"{mod}.npy")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        # print(f"Loading {data_path}...")
        all_data = np.load(data_path)  # Shape: (n_subjects, n_vertices, n_metrics) =  (763, 163842, 3)
        data_dict[mod] = all_data
        # print(f"Loaded {mod}: {all_data.shape}")

    # apply transforms to data, otherwise the nb of parameters is too huge
    data = {}
    from deep_learning_sbm.data_transforms import create_initial_transforms

    initial_transform = create_initial_transforms()
    for mod, d in data_dict.items():
        # print(f"Applying initial transform to {mod}: {d.shape} -> ", end="") # shape now is (763, 3, 10242)
        # Apply initial transform to full data, then subset
        transformed_data = initial_transform(d)  # (n_subjects, n_metrics, n_vertices_downsampled)
        data[mod] = transformed_data  
        # print(f"{data[mod].shape}")

    # concatenate left and right hemispheres (763, 3, 20484)
    big_array_lh_rh=np.concatenate([data[MODALITIES_SBM_VERTEXWISE[0]], data[MODALITIES_SBM_VERTEXWISE[1]]], axis=2)
    n_subjects, n_metrics, n_vertices_downsampled = np.shape(big_array_lh_rh)
    data_arr = big_array_lh_rh.reshape(n_subjects, n_metrics*n_vertices_downsampled)
    assert data_arr.shape == (763, 61452)

    split_data = read_pkl(SPLITS_DICT_SBM_VERTEXWISE)
    split_key = site + "_8"
    indices_tr, indices_te = split_data[split_key]["train"], split_data[split_key]["test"]

    X_train = data_arr[indices_tr]
    X_test = data_arr[indices_te]

    # prepare residualizer for residualization on age, sex, and site 
    formula_res, formula_full = "site + age + sex", "site + age + sex + dx"
    assert len(metadata)==len(indices_tr)+len(indices_te)
    residualizer = Residualizer(data=metadata, formula_res=formula_res, formula_full=formula_full)
    Zres = residualizer.get_design_mat(metadata)

    Zres_tr = Zres[indices_tr]
    Zres_te = Zres[indices_te]
                     
    # fit residualizer
    residualizer.fit(X_train, Zres_tr)
    X_train = residualizer.transform(X_train, Zres_tr)
    X_test = residualizer.transform(X_test, Zres_te)

    # fit scaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test

def get_fwd_map_sbm_vertexwise_L2LR(by_fold=False):
    """ to compute fwd map with scores from L2LR SBM vertex-wise model"""
    from classification_scores_for_combined_model_fetchers import get_sbm_vertexwise_scores_machine_learning

    all_scores_tests, all_Xim_tests = [], []
    all_scores_trains, all_Xim_trains = [], []
    for site in get_predict_sites_list():
        scores_tr, scores_te, _, _, _, _, _ = get_sbm_vertexwise_scores_machine_learning(site, 8, model="L2LR")
        all_scores_tests.append(scores_te) 
        all_scores_trains.append(scores_tr)
        Xtr, Xte = get_sbm_vertex_wise_data_SML(site)
        all_Xim_tests.append(Xte)
        all_Xim_trains.append(Xtr)

    if by_fold:
        for i, site in enumerate(get_predict_sites_list()):
            print(len(all_scores_tests), len(all_Xim_tests))
            print(np.shape(all_scores_tests[0]), np.shape(all_Xim_tests[0]))

            all_scores_tests[i] = all_scores_tests[i].reshape(all_scores_tests[i].shape[0], -1).squeeze() # (n_fold, 3 * 20484)
            all_scores_trains[i] = all_scores_trains[i].reshape(all_scores_trains[i].shape[0], -1) # (n_fold, 3 * 20484)
            print(np.shape(all_scores_tests[i]), np.shape(all_Xim_tests[i]))
    else:
        all_scores_tests=np.concatenate(all_scores_tests,axis=0)
        print(np.shape(all_scores_tests), type(all_scores_tests))
        all_Xim_tests=np.concatenate(all_Xim_tests, axis=0)
        print("all_Xim_tests", np.shape(all_Xim_tests), type(all_Xim_tests))
        # Flatten from (763, 3, 20484) --> (763, 3 * 20484) where 3 is for the 3 metrics ["thickness", "curv", "sulc"]
        all_Xim_tests = all_Xim_tests.reshape(all_Xim_tests.shape[0], -1) # (763, 3 * 20484)

    if not by_fold:
        assert np.shape(all_scores_tests) == (763,)
        assert np.shape(all_Xim_tests) == (763, 3 * 20484)
    return all_Xim_trains, all_scores_trains, all_Xim_tests, all_scores_tests


def get_scores_voxelwise_VBM(dl_tl_5de_tr, dl_tl_5de_te, site):
    """
    get classification scores for a specific site for 5-DE TL and VBM voxelwise features
    """
    maskvbm_tr = (
        (dl_tl_5de_tr["site"] == site) &
        (dl_tl_5de_tr["train_idx"] == 8) &
        (dl_tl_5de_tr["combination"] == 1)
    )
    maskvbm_te = (
        (dl_tl_5de_te["site"] == site) &
        (dl_tl_5de_te["train_idx"] == 8) &
        (dl_tl_5de_te["combination"] == 1)
    )
    dl_tl_5de_tr_one_combination = dl_tl_5de_tr[maskvbm_tr].copy()
    dl_tl_5de_te_one_combination = dl_tl_5de_te[maskvbm_te].copy()
    ypred_voxelwise_vbm_tr = dl_tl_5de_tr_one_combination["mean_ypred"].values
    ypred_voxelwise_vbm_te = dl_tl_5de_te_one_combination["mean_ypred"].values
    ypred_voxelwise_vbm_tr = ypred_voxelwise_vbm_tr[0]
    ypred_voxelwise_vbm_te = ypred_voxelwise_vbm_te[0]
    return ypred_voxelwise_vbm_tr, ypred_voxelwise_vbm_te

def apply_transforms(dataset, type_feature="vbm"):
    """
    applies transforms that were applied to VBM voxelwise images before being fed to the classifier
    """
    assert type_feature in ["vbm","sbm"]

    all_transformed_images = []
    for i in range(len(dataset)):
        sample, target, idx = dataset[i]  # This applies transforms
        if type_feature=="sbm":
            lh_data, rh_data = sample["surface-lh_data"], sample["surface-rh_data"]
            lh_data, rh_data = np.array(lh_data), np.array(rh_data)
            sample = np.concatenate((lh_data, rh_data),axis=1)
        all_transformed_images.append(sample)
    all_transformed_images = np.array(all_transformed_images)
    return all_transformed_images

def get_vbm_wholebrain(site):
    input_transforms = Compose([Crop((1, 121, 128, 121)), Padding([1, 128, 128, 128], mode='constant'),  Normalize()])

    dataset_train = BipolarDataset(site=site, preproc="vbm", split="train", transforms=input_transforms, datasize_idx=8, N763=False)
    dataset_test = BipolarDataset(site=site,preproc="vbm", split="test",transforms=input_transforms, datasize_idx=8, N763=False) 
    
    dataset_train = apply_transforms(dataset_train)
    dataset_test = apply_transforms(dataset_test)
    print("dataset_train ",np.shape(dataset_train), type(dataset_train))
    print("dataset_test ",np.shape(dataset_test), type(dataset_test))
    return dataset_train, dataset_test


def interpolate_data_multimod(data, by=1, up_indices=None):
    n_samples, n_vertices, n_features = data.shape
    upsampled = []

    for f in range(n_features):
        print(f"{f+1} / {n_features}")
        data_f = data[:, :, f:f+1]  # keep 3D (n_samples, n_vertices, 1)
        up_f = interpolate_data(data_f, by=by, up_indices=up_indices)
        upsampled.append(up_f)

    # stack features back
    upsampled = np.concatenate(upsampled, axis=2)  # shape: (n_samples, n_new_vertices, n_features)
    return upsampled


def reverse_initial_transform(x, ico_order=5):
    """
    reverse initial transform applied to SBM vertex-wise data with create_initial_transforms()
    x (numpy array): shape (n_samples, n_features, n_vertices_downsampled)
        downsampled + axis-swapped data.

    returns
        upsampled_data (numpy array): shape (n_samples, n_vertices_full, n_features)
            reconstructed data at order 7.
    """
    print("reverse shape ", x.shape, type(x))
    # undo swapaxes (back to (n_samples, n_vertices, n_features))
    x = np.swapaxes(x, 1, 2)
    print("swapaxes undone ",np.shape(x))

    # get ico vertices
    # from_verts, _ = icosahedron(ico_order)
    # to_verts, _ = icosahedron(7)
    # print("from_verts ", np.shape(from_verts),"  ", np.shape(to_verts)) #(10242, 3)    (163842, 3)
    # n_samples, n_vertices, n_features = x.shape
    # print("n_samples, n_vertices, n_features  ",n_samples, n_vertices, n_features ) #1 10242 3

    upsampled = interpolate_data_multimod(x, by=7 - ico_order)

    return upsampled

def get_sbm_roi():
    """
    retrieve the df of SBM ROIs and the corresponding list of ROI names
    """
    dfroi = pd.read_csv(ROI_SBM_FILE_DESTRIEUX)
    list_rois = list(dfroi.columns)
    list_rois = [r for r in list_rois if r.endswith("_area") or r.endswith("_thickness") or r in ALL_SUB_ROIS_SBM]
    assert len(list_rois) == 296 + 34
    return dfroi, list_rois

def get_destrieux_lh_rn_names_and_labels():
    # Left and right annotation files
    lh_annot_file = PATH_SBM_DESTRIEUX+"lh.aparc.a2009s.annot"
    rh_annot_file = PATH_SBM_DESTRIEUX+"rh.aparc.a2009s.annot"

    # Read annotation files
    lh_labels, _, lh_names = fsio.read_annot(lh_annot_file)
    rh_labels, _, rh_names = fsio.read_annot(rh_annot_file)
    # lh_labels / rh_labels: arrays of shape (163842,), label index for each vertex (163842 = nb of vertices)
    # lh_ctab: color table (mapping index --> RGBA + integer ID)
    # lh_names: list of ROI names

    lh_names = [roi.decode("utf-8") for roi in lh_names]
    rh_names = [roi.decode("utf-8") for roi in rh_names]
    assert lh_names==rh_names # the two lists are supposed to be the same 
    # adding substrings to differentiate the two hemispheres
    lh_names=["lh_"+roi for roi in lh_names]
    rh_names=["rh_"+roi for roi in rh_names]
    return lh_names, rh_names, lh_labels, rh_labels


def get_destrieux_ico5_names_and_labels():
    """
    Get Destrieux atlas annotations resampled to ico5 resolution.
    ico5 has 10,242 vertices per hemisphere (vs 163,842 for fsaverage)
    """
    from nilearn import datasets

    # Annotation files for fsaverage
    fsaverage = datasets.fetch_surf_fsaverage(mesh='fsaverage5')
    destrieux = datasets.fetch_atlas_surf_destrieux()
    
    lh_labels = destrieux['map_left']  # shape (10242,)
    rh_labels = destrieux['map_right']  # shape (10242,)
    
    labels_info = destrieux['labels']  # list of label names
    
    if isinstance(labels_info[0], bytes):
        labels_info = [label.decode('utf-8') for label in labels_info]
    
    # Create hemisphere-specific names
    lh_names = ["lh_" + roi for roi in labels_info]
    rh_names = ["rh_" + roi for roi in labels_info]
    
    print(f"Left hemisphere labels shape: {lh_labels.shape}")
    print(f"Right hemisphere labels shape: {rh_labels.shape}")
    print(f"Number of ROIs: {len(labels_info)}")
    
    return lh_names, rh_names, lh_labels, rh_labels
    
def reshape_cov_sbm_vertex_by_fold(covariances, upsample_to_ico7=True):
    covariances = covariances.reshape(-1, 3, 20484)
    # print("cov shape and type", type(covariances),np.shape(covariances))

    # undo concatenation of Right and Left hemispheres
    cov_lh = covariances[:, :, :int(20484/2)] # shape (12, 3, 10242)
    cov_rh = covariances[:, :, int(20484/2):] # shape (12, 3, 10242)

    cov_lh_fold_all, cov_rh_fold_all = [] , []
    for fold, cov in enumerate(cov_lh):
        # adding sample dimension back
        cov_lh_fold = cov[np.newaxis, :, :] # shape (1, 3, 10242)
        # print(cov_lh_fold.shape)
        # apply reverse transforms to get covariances in the space of features before transformations 
        if upsample_to_ico7: cov_lh_fold = reverse_initial_transform(cov_lh_fold) 
        else: cov_lh_fold = np.swapaxes(cov_lh_fold, 1, 2)
        cov_lh_fold_all.append(cov_lh_fold)

    for fold, cov in enumerate(cov_rh):
        # adding sample dimension back
        cov_rh_fold = cov[np.newaxis, :, :] # shape (1, 3, 10242)
        # print(cov_rh_fold.shape)
        # apply reverse transforms to get covariances in the space of features before transformations 
        if upsample_to_ico7: cov_rh_fold = reverse_initial_transform(cov_rh_fold) 
        else: cov_rh_fold = np.swapaxes(cov_rh_fold, 1, 2)
        # print(cov_rh_fold.shape)
        cov_rh_fold_all.append(cov_rh_fold)

    # print("cov left hemi shape and type", type(cov_lh_fold_all), np.shape(cov_lh_fold_all))
    # print("cov right hemi shape and type", type(cov_rh_fold_all), np.shape(cov_rh_fold_all))
    return cov_lh_fold_all, cov_rh_fold_all

def get_fwd_map_vbm_voxelwise(dl_tl_5de_tr, dl_tl_5de_te, by_fold=False):
    dl_tl_5de_tr = read_pkl(LEARNING_CRV_TL_DIR+"mean_ypred_252_combinations_df_TL_densenet_Train_set.pkl")
    dl_tl_5de_te = read_pkl(LEARNING_CRV_TL_DIR+"mean_ypred_252_combinations_df_TL_densenet_Test_set.pkl")
            
    all_Xim_tests, all_scores_tests = [], []
    all_Xim_trains, all_scores_trains = [], []

    ##loop on sites
    for site in get_predict_sites_list():
        # get prediction scores
        y_pred_tr, y_pred_te = get_scores_voxelwise_VBM(dl_tl_5de_tr, dl_tl_5de_te, site)
        print("y_pred_te ",np.shape(y_pred_te))
        dataset_train, dataset_test = get_vbm_wholebrain(site)
        dataset_test = dataset_test.squeeze()
        dataset_train = dataset_train.squeeze()
        print("dataset test squeeze ",dataset_test.shape)
        dataset_test = dataset_test.reshape(dataset_test.shape[0], -1) 
        dataset_train = dataset_train.reshape(dataset_train.shape[0], -1)

        print("dataset test squeeze ",dataset_test.shape)
        all_Xim_tests.append(dataset_test.squeeze())
        all_Xim_trains.append(dataset_train.squeeze())
        all_scores_tests.append(y_pred_te)
        all_scores_trains.append(y_pred_tr)
    
    if not by_fold:
        # concatenate scores and input brain measures for all LOSO CV test sites
        all_Xim_tests = np.concatenate(all_Xim_tests,axis=0)
        all_scores_tests = np.concatenate(all_scores_tests,axis=0)
        all_Xim_trains = np.concatenate(all_Xim_trains,axis=0)
        all_scores_trains = np.concatenate(all_scores_trains,axis=0)
    return all_Xim_trains, all_scores_trains , all_Xim_tests, all_scores_tests

def compute_covariance(Xtest_, scores_test, verbose=False):
    # Number of samples (n) and features (m)
    n, m = Xtest_.shape
    if verbose: print("n,m",n,m)
    
    # Mean of the scores_test
    mean_scores = np.mean(scores_test)
    
    # Mean of each feature in Xtest
    mean_Xtest = np.mean(Xtest_, axis=0)
    if verbose: print("mean of each column/voxel of Xtest : ",np.shape(mean_Xtest))
    
    # Center the features and scores
    X_centered = Xtest_ - mean_Xtest
    scores_centered = scores_test - mean_scores

    if verbose: print("X_centered",np.shape(X_centered), type(X_centered))

    if verbose: print("np.shape X_centered.T",np.shape(X_centered.T), type(X_centered.T))
    if verbose: print("scores_centered",np.shape(scores_centered), type(scores_centered))
    
    # Compute covariance between each feature and scores_test
    covariance = (X_centered.T@scores_centered) / (n-1) # n-1 pour prendre en compte les degrés de liberté de l'échantillon vs. la pop totale
    return covariance