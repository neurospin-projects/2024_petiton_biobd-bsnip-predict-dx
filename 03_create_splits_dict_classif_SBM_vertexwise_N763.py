"""
Builds the LOSO-CV train/test split dictionaries (one per test site and training set size) from the
participant ids stored in the ROI classification results of 02_classif_rois.py, so that the SBM
vertex-wise and SBM ROI analyses use exactly the same participants in each fold.

Paper:     no table of its own; needed by 02 (SBM ROI), 07, 20, 30 and 50
Inputs:    metadata.tsv (data_preparation/create_npyfiles_BIOBDBSNIP_SBM_DL_freesurfer.py), SBM ROI csv (00), SBM ROI results (02)
Outputs:   dict_splits_test_all_trainset_sizes_N763.pkl (indices), participant_ids_test_all_trainset_sizes_N763_SBM_vertexwise.pkl (ids),
           dict_splits_test_all_trainset_sizes_N763_SBMROI_df.pkl (indices in the SBM ROI df)
Run after: 00, 02, data_preparation/create_npyfiles_BIOBDBSNIP_SBM_DL_freesurfer.py

WARNING: running this script overwrites the split files above if they already exist.
All later analyses depend on these splits, so only rerun it if you mean to rebuild them.
"""

import os
import warnings
import pandas as pd
from utils import read_pkl, save_pkl

ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR = ROOT+"data/processed/"
META_DATA = DATA_DIR+"metadata.tsv"

SITES = ["Baltimore", "Boston", "Dallas", "Detroit", "Hartford", "mannheim", "creteil",
         "udine", "galway", "pittsburgh", "grenoble", "geneve"]
SIZES = [75, 150, 200, 300, 400, 450, 500, 600, 700]

# outputs
SPLITS_SBM_VERTEXWISE_INDICES = ROOT+"dict_splits_test_all_trainset_sizes_N763.pkl"
SPLITS_SBM_VERTEXWISE_IDS = DATA_DIR+"participant_ids_test_all_trainset_sizes_N763_SBM_vertexwise.pkl"
SPLITS_SBM_ROI_INDICES = ROOT+"dict_splits_test_all_trainset_sizes_N763_SBMROI_df.pkl"


def save_with_overwrite_warning(obj, path):
    if os.path.exists(path):
        warnings.warn(f"overwriting existing split file: {path}")
    save_pkl(obj, path)


def create_dict_splits_classif_SBM_vertexwiseN763(save=False):
    results={}
    results_ids={}

    metadata = pd.read_csv(META_DATA, sep="\t")
    print(metadata)
    # lookup dictionary: participant_id --> index
    id_to_index = {pid: i for i, pid in metadata["participant_id"].items()}

    for idx, size in enumerate(SIZES):
        print("idx ",idx," size ",size)
        path = ROOT+"results_classif/classifSBM/L2LR_N"+str(size)+"_Destrieux_SBM_ROI_N763.pkl"
        dat = read_pkl(path)

        for site in SITES:
            # Get indices preserving order of each list
            indices_list1 = [id_to_index[pid] for pid in dat[site]["participant_ids_tr"] if pid in id_to_index]
            indices_list2 = [id_to_index[pid] for pid in dat[site]["participant_ids_te"] if pid in id_to_index]
            results[site+"_"+str(idx)]={"train":indices_list1, "test":indices_list2}
            results_ids[site+"_"+str(idx)]=[list(dat[site]["participant_ids_tr"]), list(dat[site]["participant_ids_te"])]

    if save:
        save_with_overwrite_warning(results, SPLITS_SBM_VERTEXWISE_INDICES)
        save_with_overwrite_warning(results_ids, SPLITS_SBM_VERTEXWISE_IDS)


def save_folds_dict_ROI():
    results={}
    dfroi = pd.read_csv(DATA_DIR+"SBM_ROI_Destrieux_allfolds_280725.csv")
    print(dfroi)
    # lookup dictionary: participant_id --> index
    id_to_index = {pid: i for i, pid in dfroi["participant_id"].items()}

    for idx, size in enumerate(SIZES):
        print("idx ",idx," size ",size)
        path = ROOT+f"results_classif/meta_model/EN_N{idx}_Destrieux_SBM_ROI_N763.pkl"
        dat = read_pkl(path)

        for site in SITES:
            # Get indices preserving order of each list
            indices_list1 = [id_to_index[pid] for pid in dat[site]["participant_ids_tr"] if pid in id_to_index]
            indices_list2 = [id_to_index[pid] for pid in dat[site]["participant_ids_te"] if pid in id_to_index]
            results[site+"_"+str(idx)]={"train":indices_list1, "test":indices_list2}

    print(results.keys())
    save_with_overwrite_warning(results, SPLITS_SBM_ROI_INDICES)


def main():
    create_dict_splits_classif_SBM_vertexwiseN763(save=True)
    save_folds_dict_ROI()


if __name__ == "__main__":
    main()
