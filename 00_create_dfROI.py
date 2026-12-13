"""
Creates the ROI dataframes (VBM and SBM) for the BIOBD-BSNIP participants, with each participant's
brain measures, age, sex, site, diagnosis and learning-curve training set membership, and saves them as csv files.

VBM-ROI: Neuromorphometrics atlas only
SBM-ROI: Destrieux or Desikan atlases
"""

import os, numpy as np, pandas as pd

from utils import get_participants, get_predict_sites_list, \
        get_LOSO_CV_splits_N861, get_LOSO_CV_splits_N763

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ROOT = "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR = os.path.join(ROOT, "data", "processed")
DATE_TAG = "280725"  # suffix for output files (ddmmyy)

# brain measures are scaled so that TIV = TARGET_TIV for all participants
TARGET_TIV = 1500.0

# training set sizes used to plot learning curves (the last one is the maximum training set size)
LRN_CURV_TRAIN_SIZES = [100, 175, 250, 350, 400, 500, 600, 700, 800]
N_TRAIN_MAX = LRN_CURV_TRAIN_SIZES[-1]

# inputs
VBM_ROI_INPUT = os.path.join(DATA_DIR, "VBMROI_Neuromorphometrics.csv")
def sbm_roi_input(atlas):
    return os.path.join(DATA_DIR, f"SBMROI_{atlas}_CT_SA_subcortical_N763.csv")

# outputs
ROI_VBM_FILE = os.path.join(DATA_DIR, f"VBM_ROI_allfolds_{DATE_TAG}.csv")
# keys: (atlas, scale_TIV)
ROI_SBM_FILES = {
    ("Destrieux", False): os.path.join(DATA_DIR, f"SBM_ROI_Destrieux_allfolds_{DATE_TAG}.csv"),
    ("Desikan", False): os.path.join(DATA_DIR, f"SBM_ROI_Desikan_allfolds_{DATE_TAG}.csv"),
    # ROIs for which brain measures are scaled so that TIV=TARGET_TIV (brain measures relative to total brain volume)
    ("Destrieux", True): os.path.join(DATA_DIR, f"SBM_ROI_Destrieux_allfolds_TIV_scaled_{DATE_TAG}.csv"),
    ("Desikan", True): os.path.join(DATA_DIR, f"SBM_ROI_Desikan_allfolds_TIV_scaled_{DATE_TAG}.csv"),
}
# ---------------------------------------------------------------------------


def create_df_VBM_roi():
    """
    creates a pandas dataframe with all VBM rois
    with columns :
        - participant_id
        - session
        - TIV
        - CSF_Vol
        - GM_Vol
        - WM_Vol
        - columns for the roi values
        - SBMandVBM: True if the participant has both SBM and VBM preprocessings
            (763 participants), False otherwise (the df has all 861 VBM participants)
        - lrn_curv_x{i}_{site} for i = 0, ..., 7 and each LOSO test site: True if the participant is in the
            training set of size LRN_CURV_TRAIN_SIZES[i] when testing on that site (to plot learning curves)
        - lrn_curv_x8: True if the participant is in a training set of maximum size (N_TRAIN_MAX) for any test site
        - site
        - age
        - sex
        - dx
    """
    if os.path.exists(ROI_VBM_FILE):
        dfroi = pd.read_csv(ROI_VBM_FILE)
        print(dfroi)
        
        return

    splitsN763 = get_LOSO_CV_splits_N763()
    splitsN861 = get_LOSO_CV_splits_N861()

    # function to get the lists of participant_ids of subjects for each train test size
    # to plot learning curves
    def get_list_subjects_learning_curve_tr(n, site=None):
        assert n in LRN_CURV_TRAIN_SIZES,"wrong training dataset size!"
        if n!=N_TRAIN_MAX: assert site is not None, " when n is not Nmax, the testing site needs to be specified"
        if n == N_TRAIN_MAX: subjects_tr_n = [p for fold_site in get_predict_sites_list() for p in splitsN861[fold_site + "-"+str(n)][0]]
        else: subjects_tr_n = [p for p in splitsN861[site + "-"+str(n)][0]]
        subjects_tr_n = list(set(subjects_tr_n))
        return subjects_tr_n

    # read participants dataframe
    participants = get_participants()
    # get list of participants for the scenario in which we use all participants available (N=861)
    # (in any LOSO CV fold, train + test = all participants, so we take the Baltimore fold at max training size)
    participants_all_N861 = list(splitsN861["Baltimore-800"][0])+list(splitsN861["Baltimore-800"][1])
    # same thing for participants with both SBM and VBM (N=763)
    participants_all_N763 = list(splitsN763["Baltimore-700"][0])+list(splitsN763["Baltimore-700"][1])
    msk = list(participants[participants['participant_id'].isin(participants_all_N861)].index)
    participants_VBM = participants.iloc[msk]
    participants_VBM = participants_VBM.reset_index(drop=True)

    # dataframe of all ROIs for all participants (N=861)
    VBMdf = pd.read_csv(VBM_ROI_INPUT)
    # reorder VBMdf to have rows in the same order as participants_VBM
    new_dfVBM = VBMdf.set_index('participant_id').reindex(participants_VBM["participant_id"].values).reset_index()
    # adding column of booleans indicating which participants have both preprocessings
    new_dfVBM["SBMandVBM"] = new_dfVBM["participant_id"].isin(participants_all_N763)
    # adding age, sex, site, and diagnosis to df
    new_dfVBM = pd.merge(new_dfVBM, participants_VBM[["participant_id","age","sex","site","dx"]], on ="participant_id")

    # adding column of booleans indicating which participants to have in each learning curve train set
    # (to plot performance at different training set sizes)
    # NB: these learning-curve training sets come from the N=861 splits (splitsN861), and are also used
    # for the SBM df (N=763), which takes these columns from this VBM df
    cpt = 0
    for n in LRN_CURV_TRAIN_SIZES:
        if n!=N_TRAIN_MAX:
            # need to specify site because the training set for different LOSO CV sites will not contain the same tr participants
            # (even when accounting for different test sites) --> for stratification issues
            for site in get_predict_sites_list():
                new_dfVBM["lrn_curv_x"+str(cpt)+"_"+site] = new_dfVBM["participant_id"].isin(get_list_subjects_learning_curve_tr(n,site))
        else: new_dfVBM["lrn_curv_x"+str(cpt)] = new_dfVBM["participant_id"].isin(get_list_subjects_learning_curve_tr(n))
        cpt+=1

    # verifications
    assert np.isclose(new_dfVBM["TIV"], TARGET_TIV).all()
    assert new_dfVBM["participant_id"].is_unique, "all participant_ids aren't unique in the df"

    new_dfVBM["sex"] = new_dfVBM["sex"].replace({1: "female", 0: "male"})
    print(new_dfVBM) # print new dataframe

    new_dfVBM.to_csv(ROI_VBM_FILE, index=False)
    print("saved new df for VBM ROI to ", ROI_VBM_FILE)


def create_df_SBM_roi(atlas="Destrieux", scale_TIV=False):
    """
    creates a pandas dataframe with all SBM rois
    with columns :
        - participant_id
        - session
        - TIV
        - columns for the roi values
        - lrn_curv_x{i}_{site} for i = 0, ..., 7 and lrn_curv_x8: learning-curve training sets,
            copied from the VBM df (see create_df_VBM_roi)
        - site
        - age
        - sex
        - dx
    only participants with both SBM and VBM are kept (N=763); site, age, sex, dx and the
    learning-curve columns are taken from the VBM df so both dfs describe the same participants
    """
    assert atlas in ["Destrieux","Desikan"]
    filepath = ROI_SBM_FILES[(atlas, scale_TIV)]

    if os.path.exists(filepath):
        dfroi = pd.read_csv(filepath)
        print(dfroi)
        return

    if not os.path.exists(ROI_VBM_FILE):
        print("need to create VBM ROI file first...")
        create_df_VBM_roi()
        print("... VBM ROI file created. ")

    dfroiVBM = pd.read_csv(ROI_VBM_FILE)
    dfroiVBM = dfroiVBM[dfroiVBM["SBMandVBM"]]

    # dataframe of all ROIs for all participants (N=763)
    SBMdf = pd.read_csv(sbm_roi_input(atlas))
    SBMdf["participant_id"] = SBMdf["participant_id"].str.replace("sub-", "", regex=False)

    list_sites = get_predict_sites_list()
    n_sizes = len(LRN_CURV_TRAIN_SIZES)
    list_lrn_curv_splits = ["lrn_curv_x"+str(i)+"_"+site for i in range(n_sizes-1) for site in list_sites]
    list_lrn_curv_splits = list_lrn_curv_splits+["lrn_curv_x"+str(n_sizes-1)]

    elements_to_add = ["participant_id","session","age","sex","site","dx"]+list_lrn_curv_splits
    # age, sex, site, dx and learning-curve columns are taken from the VBM df (not from the SBM file)
    # so that the SBM and VBM dataframes describe exactly the same participants
    merge_keys = ["participant_id", "session"]
    SBMdf = SBMdf.drop(columns=[c for c in elements_to_add if c not in merge_keys and c in SBMdf.columns])
    # explicit merge keys; validate checks each (participant_id, session) appears once on each side
    SBMdf = pd.merge(SBMdf, dfroiVBM[elements_to_add], on=merge_keys, how="inner", validate="one_to_one")
    all_rois = [r for r in list(SBMdf.columns) if r!="TIV" and r not in elements_to_add]
    
    if scale_TIV:
        scaling_factor = TARGET_TIV / SBMdf["TIV"]
        SBMdf[all_rois+["TIV"]] = SBMdf[all_rois+["TIV"]].mul(scaling_factor, axis=0)

    # verifications
    if scale_TIV: assert np.isclose(SBMdf["TIV"], TARGET_TIV).all()
    assert SBMdf["participant_id"].is_unique, "all participant_ids aren't unique in the df"

    SBMdf["sex"] = SBMdf["sex"].replace({1: "female", 0: "male"})
    print(SBMdf) # print new dataframe

    SBMdf.to_csv(filepath, index=False)
    print("saved new df for SBM ROI to ", filepath)


def main():
    create_df_SBM_roi(atlas="Desikan", scale_TIV=True)
    create_df_SBM_roi(atlas="Destrieux", scale_TIV=True)
    create_df_VBM_roi()

if __name__ == "__main__":
    main()
