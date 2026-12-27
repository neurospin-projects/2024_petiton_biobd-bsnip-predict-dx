"""
ROI-based classification of BD vs HC (VBM: Neuromorphometrics; SBM: Destrieux or Desikan,
with 0, 14 or 34 subcortical ROIs), with 5 classifiers (SVM-RBF, EN, L2LR, MLP, XGBoost),
LOSO-CV and 9 training set sizes. Features are residualized on site, age and sex, then standardized.

Paper:     Tables S2 to S9, Fig. 1 A1-A2; VBM ROI SVM and SBM ROI EN scores feed the combiner (30)
Inputs:    VBM/SBM ROI csv files (00_create_dfROI.py), dict_splits_test_all_trainset_sizes_N763_SBMROI_df.pkl
Outputs:   results_classif/classifVBM/, classifSBM/, meta_model/ (.pkl result dicts)
Run after: 00_create_dfROI.py, 01_stats_univ.py (for the conservative runs)
"""

import pandas as pd, numpy as np
import sys

sys.path.append('/neurospin/signatures/temp_sara/')
from pylearn_mulm.mulm.residualizer import Residualizer

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


from utils import get_classifier, get_scores_pipeline, get_predict_sites_list, read_pkl, save_pkl, \
    remove_zeros


# inputs
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR=ROOT+"data/processed/"
ROI_VBM_FILE = DATA_DIR+"VBM_ROI_allfolds_280725.csv"
ROI_SBM_FILE_Destrieux = DATA_DIR+"SBM_ROI_Destrieux_allfolds_280725.csv"
ROI_SBM_FILE_Desikan = DATA_DIR+"SBM_ROI_Desikan_allfolds_280725.csv"
ROI_SBM_FILE_Destrieux_TIV_scaled = DATA_DIR+"SBM_ROI_Destrieux_allfolds_TIV_scaled_280725.csv"
ROI_SBM_FILE_Desikan_TIVscaled = DATA_DIR+"SBM_ROI_Desikan_allfolds_TIV_scaled_280725.csv"
seven_subcortical_roi_sbm = ['Left-Thalamus', 'Left-Caudate', 'Left-Putamen', 'Left-Pallidum', \
                             'Left-Hippocampus', 'Left-Amygdala', 'Left-Accumbens-area', 'Right-Thalamus',\
                                  'Right-Caudate', 'Right-Putamen', 'Right-Pallidum', 'Right-Hippocampus', \
                                    'Right-Amygdala', 'Right-Accumbens-area']

all_subcortical_rois_sbm = seven_subcortical_roi_sbm + ['Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent',
                              '3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'Left-VentralDC', 'Left-vessel',
                               'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-VentralDC',
                                 'Right-vessel', 'Right-choroid-plexus', '5th-Ventricle', 'Optic-Chiasm', 'CC_Posterior', 'CC_Mid_Posterior', 
                                 'CC_Central', 'CC_Mid_Anterior', 'CC_Anterior']

DICT_SPLITS_SBMROI=ROOT+"dict_splits_test_all_trainset_sizes_N763_SBMROI_df.pkl"

# outputs
RESULTSFOLDER=ROOT+"results_classif/"
RESULTSFOLDER_SBM=RESULTSFOLDER+"classifSBM/"
RESULTSFOLDER_VBM=RESULTSFOLDER+"classifVBM/"
# results without the ROIs with a positive diagnosis effect (conservative GM reduction-only dataset, Table S5)
RESULTSFOLDER_NO_POSITIVE_DX = RESULTSFOLDER+"classif_without_roi_positive_tvals_from_stats_univ/"

# ROIs with a positive diagnosis effect (uncorrected p < 0.05), from 01_stats_univ.py
POSITIVE_DX_ROIS_VBM = ['lPal_GM_Vol','rPal_GM_Vol', 'lPal_CSF_Vol', 'rPal_CSF_Vol', 'lPut_GM_Vol','rPut_GM_Vol', 'lPut_CSF_Vol', 'rPut_CSF_Vol']
POSITIVE_DX_ROIS_SBM = ['lh_S_intrapariet_and_P_trans_area', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent', '3rd-Ventricle', '4th-Ventricle',
                        'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-choroid-plexus']

def classify(dfroi, list_rois, datasize_idx, classif_name="svm", formula_res = "site + age + sex", dataidx=None, sbm=False):
    """
        datasize_idx(int): 0 to 8 included, corresponds to the training dataset size index.
                            index 0 corresponds to roughly 100 subjects per train set, index 1 to about 175 subjects, ...
                            and index 8 corresponds to training with a Leave-One-Site-Out CV scheme using all available data
        classif_name (str): classifier name

        formula_res (str): residualization scheme
    """

    assert formula_res in [None, "site + age + sex","age+sex"]
    assert classif_name in ["svm","EN","MLP","xgboost","L2LR"],"wrong classifier name"

    sites = get_predict_sites_list()
    
    results_dict = {}     

  
    for site in sites:
        # Test set = all from test site
        if sbm:
            splits_sbm = read_pkl(DICT_SPLITS_SBMROI)
            splits_tr= np.array(splits_sbm[site+"_"+str(datasize_idx)]["train"])
            splits_te=  np.array(splits_sbm[site+"_"+str(datasize_idx)]["test"])
            train_df = dfroi.iloc[splits_tr]
            test_df = dfroi.iloc[splits_te]
            
        else: 
            # Training set = subset defined by datasize_idx for this test site
            if datasize_idx != 8: colname = f"lrn_curv_x{datasize_idx}_{site}"
            else : colname = f"lrn_curv_x{datasize_idx}"
            test_df = dfroi[dfroi["site"] == site].copy()
            train_df = dfroi[dfroi[colname]].copy()
            train_df = train_df[train_df["site"] != site]

        # combined df for residualization
        combined_df = pd.concat([train_df, test_df], axis=0)

        # Features and labels
        X_train = train_df[list_rois].values
        y_train = train_df["dx"].values
        X_test = test_df[list_rois].values
        y_test = test_df["dx"].values
        participants_train = train_df["participant_id"].values
        participants_test = test_df["participant_id"].values


        if formula_res:
            residualizer = Residualizer(data=combined_df[["age","sex","site","dx"]], formula_res=formula_res, formula_full=formula_res+" + dx")
            Zres = residualizer.get_design_mat(combined_df[["age","sex","site","dx"]])
            Zres_tr=Zres[:len(X_train)]
            Zres_te=Zres[len(X_train):]
            residualizer.fit(X_train, Zres_tr)
            X_train = residualizer.transform(X_train, Zres_tr)
            X_test = residualizer.transform(X_test, Zres_te)

        # Pipeline
        pipe = make_pipeline(
            StandardScaler(),
            get_classifier(classif_name)
        )

        # Fit on train, predict on test
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # get classification scores for current classifier
        score_test = get_scores_pipeline(pipe, X_test)
        score_train = get_scores_pipeline(pipe, X_train)

        roc_auc = roc_auc_score(y_test, score_test)
        bacc = balanced_accuracy_score(y_test, y_pred)


        results_dict[site] = {"roc_auc": roc_auc, "balanced-accuracy":bacc,"score test": score_test,"score train": score_train, \
                                    "participant_ids_te":participants_test, "participant_ids_tr":participants_train,\
                                        "y_train": y_train, "y_test":y_test}
        
        if dataidx and datasize_idx==8 :
            if classif_name=="svm" or classif_name=="EN":
                results_dict[site]["probas_test"]= pipe.predict_proba(X_test)[:, 1] #probas of class 1
                results_dict[site]["probas_train"]= pipe.predict_proba(X_train)[:, 1] #probas of class 1



    print("AUC per site:", [results_dict[site]["roc_auc"] for site in sites])
    results_dict["mean over all sites"] = {"roc_auc": np.mean([results_dict[site]["roc_auc"] for site in sites]),\
                                            "balanced-accuracy":np.mean([results_dict[site]["balanced-accuracy"] for site in sites])}
    print("Mean AUC: ", np.mean([results_dict[site]["roc_auc"] for site in sites]))

    return results_dict

def run_loso_cv_roi(datasize_idx, VBM=False, SBM=False, classif_name="svm", formula_res = "site + age + sex",\
                    atlas="Destrieux", all_subcortical_rois=False, seven_subcortical_rois=False, TIVscaled=False, save=False, dataidx=False,
                    remove_positive_dx_rois=False):
    """
        datasize_idx(int): 0 to 8 included, corresponds to the training dataset size index.
                            index 0 corresponds to roughly 100 subjects per train set, index 1 to about 175 subjects, ...
                            and index 8 corresponds to training with a Leave-One-Site-Out CV scheme using all available data
        classif_name (str): classifier name

        formula_res (str): residualization scheme
        TIVscaled (bool): applicable to SBM roi only (whether the ROI are scaled with regards to TIV),
                            all VBM roi are scaled with TIV (so that TIV=1500.0)
        save (bool) : save results file or not
        dataidx (bool) : when saving, save the dataidx instead of the approximate data size
        remove_positive_dx_rois (bool) : remove the ROIs with a positive diagnosis effect (conservative GM
                            reduction-only dataset, Table S5); results are saved in RESULTSFOLDER_NO_POSITIVE_DX
    
    all analyses use the N=763 participants with both VBM and SBM preprocessings
    
    subcortical_rois are optional for SBM roi
    ROIs being scaled by TIV is optional for SBM roi
    atlas = "Destrieux" or "Desikan" for SBM roi (always Neuromorphometrics for VBM roi)
    """
    assert atlas in ["Destrieux","Desikan","Neuromorphometrics"], "wrong atlas name"
    assert VBM or SBM,"it is required to choose between VBM or SBM roi"
    assert not (VBM and SBM),"it is required to choose between VBM or SBM roi"

    if VBM :
        dfroi = pd.read_csv(ROI_VBM_FILE)
        dfroi = remove_zeros(dfroi) # remove rois with values equal to zeros across all participants
        list_rois_ = [r for r in dfroi.columns if r.endswith("_CSF_Vol") or r.endswith("_GM_Vol")]
        assert len(list_rois_)==280, "there should be 280 rois"

        if remove_positive_dx_rois: list_rois_ = [r for r in list_rois_ if r not in POSITIVE_DX_ROIS_VBM]

        dfroi = dfroi[dfroi["SBMandVBM"]] # select participants with both preprocessings
        str_dataset_size = "N763"
        results_dict = classify(dfroi, list_rois_, datasize_idx, classif_name=classif_name, formula_res = formula_res, dataidx=dataidx)

        datasizes = [75, 150, 200, 300, 400, 450, 500, 600, 700]
        if remove_positive_dx_rois:
            results_file = RESULTSFOLDER_NO_POSITIVE_DX+"VBM_ROI/"+str(classif_name)+"scores_tr_te_N763_train_size_N"+str(datasize_idx)+"_vbmroi_no_Pallidums_no_Putamens.pkl"
        elif dataidx: 
            # assert classif_name=="svm","for the meta-model, we only want SVM RBF for VBM ROI features"
            folder = ROOT+"results_classif/meta_model/"
            results_file = folder+str(classif_name)+"_scores_tr_te_"+str_dataset_size+"_train_size_N"+str(datasize_idx)+"_vbmroi.pkl"
        else : results_file = RESULTSFOLDER_VBM+str(classif_name)+"_N"+str(datasizes[datasize_idx])+"_Neuromorphometrics_VBM_ROI_"+str_dataset_size+".pkl"

        print(results_file)

    if SBM: 
        assert atlas!="Neuromorphometrics","VBM atlas, not for SBM roi"
        if not TIVscaled:
                filepath = ROI_SBM_FILE_Destrieux if atlas=="Destrieux" else ROI_SBM_FILE_Desikan
        else: 
            filepath = ROI_SBM_FILE_Destrieux_TIV_scaled if atlas=="Destrieux" else ROI_SBM_FILE_Desikan_TIVscaled
        
        dfroi = pd.read_csv(filepath)
        list_cols = list(dfroi.columns)


        if not all_subcortical_rois:
            # case in which we have no subcortical rois at all
            if not seven_subcortical_rois: dfroi = dfroi[[r for r in list_cols if r not in all_subcortical_rois_sbm]]
            # case in which we have 7 subcortical rois per hemisphere (replication of Nunes et al)
            else: 
                subcortical_rois_not_in_list_of_seven = [r for r in all_subcortical_rois_sbm if r not in seven_subcortical_roi_sbm]
                dfroi = dfroi[[r for r in list_cols if r not in subcortical_rois_not_in_list_of_seven]]
            list_cols = list(dfroi.columns)

        list_lrn_curv_splits = ["lrn_curv_x"+str(i)+"_"+site for i in range(8) for site in get_predict_sites_list()]
        list_lrn_curv_splits = list_lrn_curv_splits+["lrn_curv_x8"]
        other_elements = ["participant_id","session","age","sex","site","TIV","dx"] +list_lrn_curv_splits
        list_rois_ = [r for r in list_cols if r not in other_elements]
        
        added_sub=0

        if all_subcortical_rois: added_sub = 34
        if seven_subcortical_rois: added_sub = 14 
        if atlas=="Destrieux": assert len(list_rois_) == 296 + added_sub # 74 for each ROI type (area and cortical thickness) for both hemispheres
        if atlas=="Desikan": assert len(list_rois_) == 136 + added_sub # 34 for each ROI type (area and cortical thickness) for both hemispheres
            
        if remove_positive_dx_rois:
            assert atlas=="Destrieux" and all_subcortical_rois, "the conservative dataset uses Destrieux with the 34 subcortical ROIs"
            list_rois_ = [r for r in list_rois_ if r not in POSITIVE_DX_ROIS_SBM]

        results_dict = classify(dfroi, list_rois_, datasize_idx, classif_name=classif_name, formula_res = formula_res, dataidx=dataidx, sbm=True)
        if not (all_subcortical_rois or seven_subcortical_rois): 
            strsub = "_no_subcortical"
            folder = "no_subcortical/"
        else: 
            if seven_subcortical_rois: 
                strsub = "_7subROI"
                folder = "with7subcorticalROI/"
            else : 
                strsub = ""
                folder = ""
        if remove_positive_dx_rois:
            results_file = RESULTSFOLDER_NO_POSITIVE_DX+"SBM_ROI/"+str(classif_name)+"_N"+str(datasize_idx)+"_"+atlas+"_SBM_ROI_N763.pkl"
        elif dataidx: 
            assert classif_name=="EN","for the meta-model, we only want EN for SBM ROI features"
            folder=ROOT+"results_classif/"#/meta_model/"
            results_file = folder+str(classif_name)+"_N"+str(datasize_idx)+"_"+atlas+"_SBM_ROI"+strsub+"_N763.pkl"
        else:
            datasizes = [75, 150, 200, 300, 400, 450, 500, 600, 700]
            results_file = RESULTSFOLDER_SBM+folder+str(classif_name)+"_N"+str(datasizes[datasize_idx])+"_"+atlas+"_SBM_ROI"+strsub+"_N763.pkl"

    if save:
        print("\nsaving classification results ...")
        save_pkl(results_dict, results_file)


def main():
    classifiers = ["svm","L2LR","EN","xgboost","MLP"]

    # SBM ROI (Destrieux + 34 subcortical ROIs), EN, all training set sizes: scores used by the combiner (30)
    for idx in range(9):
        run_loso_cv_roi(idx, VBM=False, SBM=True, classif_name="EN", formula_res = "site + age + sex",\
                        atlas="Destrieux", save=True, dataidx=True, all_subcortical_rois=True)

    # VBM ROI, all classifiers, all training set sizes
    for classif_name_ in classifiers:
        for idx in range(9):
            run_loso_cv_roi(idx, VBM=True, SBM=False, classif_name=classif_name_, formula_res = "site + age + sex",\
                            atlas="Neuromorphometrics", save=True, dataidx=True)

    # conservative GM reduction-only dataset (Table S5): VBM and SBM ROI without ROIs with a positive diagnosis effect
    for classif_name_ in classifiers:
        for idx in range(9):
            run_loso_cv_roi(idx, VBM=True, SBM=False, classif_name=classif_name_, formula_res = "site + age + sex",\
                            atlas="Neuromorphometrics", save=True, remove_positive_dx_rois=True)
            run_loso_cv_roi(idx, VBM=False, SBM=True, classif_name=classif_name_, formula_res = "site + age + sex",\
                            atlas="Destrieux", save=True, all_subcortical_rois=True, remove_positive_dx_rois=True)

    """
    Nmax=763 for SVM-RBF and VBM ROI
    MEAN (%) : roc_auc  73.41 balanced-accuracy  68.71
    STD (%) : roc_auc  8.06 balanced-accuracy  7.14

    Nmax=763 for EN and SBM ROI
    AUC per site (in order of get_predict_sites_list()): 
    order : "Baltimore", "Boston", "Dallas", "Detroit", "Hartford", "mannheim", "creteil", 
    "udine", "galway", "pittsburgh", "grenoble", "geneve"
    [0.7275541795665634, 0.7339506172839506, 0.7161654135338346, 0.7042857142857143,
      0.6618357487922706, 0.6736842105263159, 0.7058823529411765, 0.7129629629629629, 0.8571428571428571, 
      0.6335403726708074, 0.5352564102564102, 0.709478021978022]
    Mean AUC: 0.6976
    """

if __name__ == "__main__":
    main()