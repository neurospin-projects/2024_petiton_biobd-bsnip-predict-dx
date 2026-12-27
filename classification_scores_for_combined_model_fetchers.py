import numpy as np, pandas as pd
from utils import read_pkl, get_predict_sites_list, get_scores_pipeline, save_pkl
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

# inputs
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR = ROOT+"data/processed/"
SPLITS_DICT_N763_PARTICIPANT_IDS_VBM_VOXELWISE = DATA_DIR+"participant_ids_tr_te_all_lrncurv_splits_DL_N763.pkl"
SPLITS_DICT_N763_PARTICIPANT_IDS_SBM_VERTEXWISE = DATA_DIR+"participant_ids_test_all_trainset_sizes_N763_SBM_vertexwise.pkl"
PATHS_VBM_763_VOXELWISE_TL=[ROOT+f"N763_classif_VBM_TL_run{i}" for i in range(1,11)]
PATHS_VBM_763_VOXELWISE_RIDL=[ROOT+f"N763_classif_VBM_RIDL_run{i}" for i in range(1,11)]
# outputs
RESULTS_DIR_COMBINED_MODEL=ROOT+"reports/combined_model/"

def get_mask(df, site, n, comb_idx):
    mask = (
        (df["site"] == site) &
        (df["train_idx"] == n) &
        (df["comb_idx"] == comb_idx)
    )
    return mask

def reorder_vbm_roi_to_match_sbm_roi_order(vbm, train_set_size_idx):
    pathsbm = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbm = read_pkl(pathsbm)

    for site in get_predict_sites_list():
        sbm_ids_te = sbm[site]["participant_ids_te"]
        vbm_ids_te = vbm[site]["participant_ids_te"]
        vbm_scores_te = vbm[site]["score test"]
        vbm_yte = vbm[site]["y_test"]

        sbm_ids_tr = sbm[site]["participant_ids_tr"]
        vbm_ids_tr = vbm[site]["participant_ids_tr"]
        vbm_scores_tr = vbm[site]["score train"]
        vbm_ytr = vbm[site]["y_train"]

        # Create mapping from VBM IDs to their indices
        id_to_idx_te = {pid: idx for idx, pid in enumerate(vbm_ids_te)}
        id_to_idx_tr = {pid: idx for idx, pid in enumerate(vbm_ids_tr)}

        # Reorder VBM arrays according to SBM order
        reorder_indices_te = [id_to_idx_te[pid] for pid in sbm_ids_te]
        vbm[site]["participant_ids_te"] = vbm_ids_te[reorder_indices_te]
        vbm[site]["score test"] = vbm_scores_te[reorder_indices_te]
        vbm[site]["y_test"] = vbm_yte[reorder_indices_te]

        reorder_indices_tr = [id_to_idx_tr[pid] for pid in sbm_ids_tr]
        vbm[site]["participant_ids_tr"] = vbm_ids_tr[reorder_indices_tr]
        vbm[site]["score train"] = vbm_scores_tr[reorder_indices_tr]
        vbm[site]["y_train"] = vbm_ytr[reorder_indices_tr]

    return vbm

def reorder_sbm_vertexwise_ML_to_match_sbm_roi_order(sbm_vertexwise, train_set_size_idx, site):
    pathsbmROI = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbmROI = read_pkl(pathsbmROI)

    sbm_ids_te = sbmROI[site]["participant_ids_te"]
    sbm_vertexwise_ids_te = sbm_vertexwise[site]["participant_ids_te"]
    sbm_vertexwise_scores_te = sbm_vertexwise[site]["score_test"]

    sbm_ids_tr = sbmROI[site]["participant_ids_tr"]
    sbm_vertexwise_ids_tr = sbm_vertexwise[site]["participant_ids_tr"]
    sbm_vertexwise_scores_tr = sbm_vertexwise[site]["score_train"]

    # Create mapping from VBM IDs to their indices
    id_to_idx_te = {pid: idx for idx, pid in enumerate(sbm_vertexwise_ids_te)}
    id_to_idx_tr = {pid: idx for idx, pid in enumerate(sbm_vertexwise_ids_tr)}

    # Reorder VBM arrays according to SBM order
    reorder_indices_te = [id_to_idx_te[pid] for pid in sbm_ids_te]
    sbm_vertexwise[site]["participant_ids_te"] = sbm_vertexwise_ids_te[reorder_indices_te]
    sbm_vertexwise[site]["score_test"] = sbm_vertexwise_scores_te[reorder_indices_te]

    reorder_indices_tr = [id_to_idx_tr[pid] for pid in sbm_ids_tr]
    sbm_vertexwise[site]["participant_ids_tr"] = sbm_vertexwise_ids_tr[reorder_indices_tr]
    sbm_vertexwise[site]["score_train"] = sbm_vertexwise_scores_tr[reorder_indices_tr]

    return sbm_vertexwise

def reorder_vbm_voxelwise_to_match_sbm_roi_order(dl_tl_5de_tr, dl_tl_5de_te, train_set_size_idx, comb_idx):
    pathsbm = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbmROI = read_pkl(pathsbm)
    participant_ids_by_split = read_pkl(SPLITS_DICT_N763_PARTICIPANT_IDS_VBM_VOXELWISE)
    vbm_scores_tr_bysite, vbm_scores_te_bysite, metrics = {}, {}, {}

    for site in get_predict_sites_list():
        dl_tl_5de_tr_one_combination = dl_tl_5de_tr[get_mask(dl_tl_5de_tr, site, train_set_size_idx, comb_idx)].copy()
        dl_tl_5de_te_one_combination = dl_tl_5de_te[get_mask(dl_tl_5de_te, site, train_set_size_idx, comb_idx)].copy()
        
        vbm_scores_tr = dl_tl_5de_tr_one_combination["mean_ypred"].values[0]
        vbm_scores_te = dl_tl_5de_te_one_combination["mean_ypred"].values[0]

        sbm_ids_te = sbmROI[site]["participant_ids_te"]
        sbm_ids_tr = sbmROI[site]["participant_ids_tr"]
        vbm_ids_tr, vbm_ids_te = participant_ids_by_split[site+"-"+str(train_set_size_idx)]

        # Create mapping from VBM IDs to their indices
        id_to_idx_te = {pid: idx for idx, pid in enumerate(vbm_ids_te)}
        id_to_idx_tr = {pid: idx for idx, pid in enumerate(vbm_ids_tr)}

        # Reorder VBM arrays according to SBM order
        reorder_indices_te = [id_to_idx_te[pid] for pid in sbm_ids_te]
        vbm_scores_te_bysite[site] = vbm_scores_te[reorder_indices_te]

        reorder_indices_tr = [id_to_idx_tr[pid] for pid in sbm_ids_tr]
        vbm_scores_tr_bysite[site] = vbm_scores_tr[reorder_indices_tr]

        metrics[site] = (dl_tl_5de_te_one_combination['roc_auc'].values[0], dl_tl_5de_te_one_combination['balanced_acc'].values[0])

    return vbm_scores_tr_bysite, vbm_scores_te_bysite, metrics

def reorder_sbm_vertexwise_DL_to_match_sbm_roi_order(dl_tl_5de_tr_sbm_vertexwise, dl_tl_5de_te_sbm_vertexwise, train_set_size_idx, comb_idx):
    pathsbm = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbmROI = read_pkl(pathsbm)
    participant_ids_by_split = read_pkl(SPLITS_DICT_N763_PARTICIPANT_IDS_SBM_VERTEXWISE)
    sbm_scores_vertexwise_tr_bysite, sbm_scores_vertexwise_te_bysite, metrics = {}, {}, {}

    for site in get_predict_sites_list():
        dl_tl_5de_tr_sbm_one_combination = dl_tl_5de_tr_sbm_vertexwise[get_mask(dl_tl_5de_tr_sbm_vertexwise, site, train_set_size_idx, comb_idx)].copy()
        dl_tl_5de_te_sbm_one_combination = dl_tl_5de_te_sbm_vertexwise[get_mask(dl_tl_5de_te_sbm_vertexwise, site, train_set_size_idx, comb_idx)].copy()
        
        sbm_scores_tr_vertexwise = dl_tl_5de_tr_sbm_one_combination["mean_ypred"].values[0]
        sbm_scores_te_vertexwise = dl_tl_5de_te_sbm_one_combination["mean_ypred"].values[0]
        
        sbm_ids_te_ROI = sbmROI[site]["participant_ids_te"]
        sbm_ids_tr_ROI = sbmROI[site]["participant_ids_tr"]
        sbm_ids_tr_vertexwise, sbm_ids_te_vertexwise = participant_ids_by_split[site+"_"+str(train_set_size_idx)]

        # Create mapping from VBM IDs to their indices
        id_to_idx_te = {pid: idx for idx, pid in enumerate(sbm_ids_te_vertexwise)}
        id_to_idx_tr = {pid: idx for idx, pid in enumerate(sbm_ids_tr_vertexwise)}

        # Reorder VBM arrays according to SBM order
        reorder_indices_te = [id_to_idx_te[pid] for pid in sbm_ids_te_ROI]
        sbm_scores_vertexwise_te_bysite[site] = sbm_scores_te_vertexwise[reorder_indices_te]

        reorder_indices_tr = [id_to_idx_tr[pid] for pid in sbm_ids_tr_ROI]
        sbm_scores_vertexwise_tr_bysite[site] = sbm_scores_tr_vertexwise[reorder_indices_tr]

        metrics[site] = (dl_tl_5de_te_sbm_one_combination['roc_auc'].values[0], dl_tl_5de_te_sbm_one_combination['roc_auc'].values[0])

    return sbm_scores_vertexwise_tr_bysite, sbm_scores_vertexwise_te_bysite, metrics

def get_sbm_roi_scores(site, train_set_size_idx):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM ROI, which is an elastic net
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    pathsbm = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbm = read_pkl(pathsbm)
    sbm_current_site = sbm[site]
    sbm_score_tr = sbm_current_site["score train"]
    sbm_score_te = sbm_current_site["score test"]
    sbm_y_tr = sbm_current_site["y_train"]
    sbm_y_te = sbm_current_site["y_test"]
    metrics=(sbm_current_site['roc_auc'], sbm_current_site['balanced-accuracy'])
    ids_tr = sbm_current_site["participant_ids_tr"]
    ids_te = sbm_current_site["participant_ids_te"]

    return sbm_score_tr, sbm_score_te, sbm_y_tr, sbm_y_te, ids_tr, ids_te, metrics

def get_sbm_roi_scores_and_probas(site, train_set_size_idx):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM ROI, which is an elastic net
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    pathsbm = ROOT+f"results_classif/meta_model/EN_N{train_set_size_idx}_Destrieux_SBM_ROI_N763.pkl"
    sbm = read_pkl(pathsbm)
    sbm_current_site = sbm[site]
    sbm_score_tr = sbm_current_site["score train"]
    sbm_score_te = sbm_current_site["score test"]
    sbm_y_tr = sbm_current_site["y_train"]
    sbm_y_te = sbm_current_site["y_test"]
    metrics=(sbm_current_site['roc_auc'], sbm_current_site['balanced-accuracy'])
    ids_tr = sbm_current_site["participant_ids_tr"]
    ids_te = sbm_current_site["participant_ids_te"]
    sbm_proba_tr = sbm_current_site["probas_train"]
    sbm_proba_te = sbm_current_site["probas_test"]

    return sbm_score_tr, sbm_score_te,  sbm_proba_tr, sbm_proba_te, sbm_y_tr, sbm_y_te, ids_tr, ids_te, metrics

def get_vbm_roi_scores(site, train_set_size_idx):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM ROI, which is a SVM-RBF model
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    pathvbm = ROOT+f"results_classif/meta_model/scores_tr_te_N763_train_size_N{train_set_size_idx}_vbmroi.pkl"
    vbm = read_pkl(pathvbm) # dataframe 
    vbm = reorder_vbm_roi_to_match_sbm_roi_order(vbm, train_set_size_idx)
    vbm_current_site = vbm[site]

    vbm_score_tr = vbm_current_site["score train"]
    vbm_score_te = vbm_current_site["score test"]

    metrics=(vbm_current_site['roc_auc'], vbm_current_site['balanced-accuracy'])

    return vbm_score_tr, vbm_score_te, metrics

def get_vbm_roi_scores_and_probas(site, train_set_size_idx):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM ROI, which is a SVM-RBF model
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    pathvbm = ROOT+f"results_classif/meta_model/scores_tr_te_N763_train_size_N{train_set_size_idx}_vbmroi.pkl"
    vbm = read_pkl(pathvbm)
    vbm = reorder_vbm_roi_to_match_sbm_roi_order(vbm, train_set_size_idx)
    vbm_current_site = vbm[site]

    vbm_score_tr = vbm_current_site["score train"]
    vbm_score_te = vbm_current_site["score test"]

    vbm_proba_tr = vbm_current_site["probas_train"]
    vbm_proba_te = vbm_current_site["probas_test"]

    y_tr = vbm_current_site["y_train"]
    y_te = vbm_current_site["y_test"]

    metrics=(vbm_current_site['roc_auc'], vbm_current_site['balanced-accuracy'])

    return vbm_score_tr, vbm_score_te, vbm_proba_tr, vbm_proba_te, y_tr, y_te, metrics

def get_vbm_voxelwise_scores(site, train_set_size_idx, comb_idx, mode="TL"):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
        comb_idx (int): from 0 to 251 , combination index of the 252 existing 5-DE groups out of 10 models
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for VBM voxelwise, which is a 5-DE TL model
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    # dataframes for train and test sets predictions
    # with 5-DE results for all combinations, test sites, and train dataset size
    dl_tl_5de_tr = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"train_{mode}_VBM_763.pkl") 
    dl_tl_5de_te = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"test_{mode}_VBM_763.pkl") 

    
    ypred_voxelwise_vbm_tr, ypred_voxelwise_vbm_te, metrics = \
        reorder_vbm_voxelwise_to_match_sbm_roi_order(dl_tl_5de_tr, dl_tl_5de_te, train_set_size_idx, comb_idx)

    return ypred_voxelwise_vbm_tr[site], ypred_voxelwise_vbm_te[site], metrics[site]

def get_sbm_vertexwise_scores_machine_learning(site, train_set_size_idx, model="svm"):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM vertexwise, which is a SVM-RBF model
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    list_sizes_sbm=[75, 150, 200, 300, 400, 450, 500, 600, 700]
    sbm_vertexwise = read_pkl(ROOT+f"results_classif/classifSBM/{model}_N{list_sizes_sbm[train_set_size_idx]}_SBM_vertexwise_N763.pkl")
    
    sbm_vertexwise_new = reorder_sbm_vertexwise_ML_to_match_sbm_roi_order(sbm_vertexwise, train_set_size_idx, site)
    
    ypred_vertexwise_sbm_tr = sbm_vertexwise_new[site]["score_train"]
    ypred_vertexwise_sbm_te = sbm_vertexwise_new[site]["score_test"]
    y_tr = sbm_vertexwise_new[site]["y_train"]
    y_te = sbm_vertexwise_new[site]["y_test"]

    sbm_proba_tr = sbm_vertexwise_new[site]["probas_train"]
    sbm_proba_te = sbm_vertexwise_new[site]["probas_test"]
    metrics = (sbm_vertexwise_new[site]['roc_auc'], sbm_vertexwise_new[site]['balanced-accuracy'])

    return ypred_vertexwise_sbm_tr, ypred_vertexwise_sbm_te, sbm_proba_tr, sbm_proba_te, y_tr, y_te, metrics

def get_sbm_vertexwise_scores_deep_learning(site, train_set_size_idx, comb_idx, mode="TL"):
    """
    params ---
        site (str): LOSO test set site
        train_set_size_idx (int): from 0 to 8 included
        comb_idx (int): from 0 to 251 , combination index of the 252 existing 5-DE groups out of 10 models
    returns ---
        two arrays of training set scores and testing set scores
            from the decision function of the classifier used for SBM vertexwise, which is a 5-DE TL model
        two arrays of training set and testing set labels
        also returns a tuple containing the corresponding ROC-AUC and Balanced-Accuracy values.
    """
    dl_tl_5de_tr_sbm=read_pkl(RESULTS_DIR_COMBINED_MODEL+f"train_{mode}_5DE_SBM_763.pkl")
    dl_tl_5de_te_sbm=read_pkl(RESULTS_DIR_COMBINED_MODEL+f"test_{mode}_5DE_SBM_763.pkl")

    ypred_vertexwise_sbm_tr, ypred_vertexwise_sbm_te, metrics = \
        reorder_sbm_vertexwise_DL_to_match_sbm_roi_order(dl_tl_5de_tr_sbm, dl_tl_5de_te_sbm, train_set_size_idx, comb_idx)

    return ypred_vertexwise_sbm_tr[site], ypred_vertexwise_sbm_te[site], metrics[site]




def get_VBM_voxelwise_763(site_output, train_idx_output, train=False, test=True, verbose=False,  mode="TL"):
    """
    saves pandas dataframe with keys train_idx (0 to 8), site, comb_idx, roc_auc, and mean_ypred
    additionnaly returns the mean ROC-AUC values across all sites and combinations for each train set size
    """
    assert train or test and not (train and test),"train or test has to be True, but both cannot be True"
    assert mode in ["TL","RIDL"]
    
    list_sites=get_predict_sites_list()
    final_results={tr_idx:{s:{"preds": [], "ytrue": [], "roc_auc": [], "balanced_accuracy": []} for s in list_sites} \
        for tr_idx in range(9)}
    path = PATHS_VBM_763_VOXELWISE_TL if mode=="TL" else PATHS_VBM_763_VOXELWISE_RIDL

    # get predictions from 10 runs
    for run, path_current_run in enumerate(path):
        if verbose : print("Run", run, "path:", path_current_run)
        for train_idx in range(9):
            for site in list_sites:
                if test : res = read_pkl(path_current_run + f"/n_{train_idx}/Test_{site}_densenet121_vbm_bipolar_epoch199.pkl")
                if train : res = read_pkl(path_current_run + f"/n_{train_idx}/Train_densenet121_vbm_bipolar_epoch_199_site_{site}.pkl")
                y_pred = np.array(res["y_pred"])
                y_true = np.array(res["y_true"])
                roc_auc = np.array(res["metrics"]["roc_auc on test set"])
                balanced_acc = np.array(res["metrics"]["balanced_accuracy on test set"])
                final_results[train_idx][site]["preds"].append(y_pred)
                final_results[train_idx][site]["ytrue"].append(y_true)
                final_results[train_idx][site]["roc_auc"].append(roc_auc)
                final_results[train_idx][site]["balanced_accuracy"].append(balanced_acc)

    # convert to dataframe
    rows = []
    for train_idx, sites_dict in final_results.items():
        for site, metrics_dict in sites_dict.items():
            for i in range(len(metrics_dict["roc_auc"])):  # iterate over runs
                rows.append({
                    "train_idx": train_idx,
                    "site": site,
                    "run": i,
                    "roc_auc": metrics_dict["roc_auc"][i],
                    "balanced_accuracy": metrics_dict["balanced_accuracy"][i],
                    "y_pred": metrics_dict["preds"][i],
                    "y_true": metrics_dict["ytrue"][i]
                })

    df_summary = pd.DataFrame(rows)
    if verbose: print(df_summary)

    # show mean ROC-AUC and balanced accuracy across all LOSO CV sites
    site_summary_rocauc = df_summary.groupby("train_idx")["roc_auc"].mean()
    site_summary_balanced_acc = df_summary.groupby("train_idx")["balanced_accuracy"].mean()

    if verbose: 
        print(site_summary_rocauc.reset_index())
        print(site_summary_balanced_acc.reset_index())

    """
    mean roc auc over all sites for each train set size index 
    (0 is smallest train set size, 8 is maximum train set size for N763 (~ 700 subjects for training))

    Transfer Learning (roc_auc test set)
    train_idx   roc_auc
    0          0   0.66033
    1          1  0.668642
    2          2  0.680874
    3          3  0.681534
    4          4  0.696181
    5          5  0.713518
    6          6  0.702011
    7          7  0.707643
    8          8  0.721428

    RI-DL (roc_auc test set)
       train_idx   roc_auc
    0          0  0.657364
    1          1  0.666778
    2          2  0.687891
    3          3  0.675836
    4          4  0.696594
    5          5  0.696305
    6          6  0.693267
    7          7  0.699374
    8          8  0.719891

    """
    # return summary df and tuple of (roc_auc, balanced_accuracy) mean (over 10 runs) of metrics for chosen site and train set size
    return df_summary, \
        (df_summary.loc[(df_summary["train_idx"] == train_idx_output) & (df_summary["site"] == site_output), "roc_auc"].mean(), \
            df_summary.loc[(df_summary["train_idx"] == train_idx_output) & (df_summary["site"] == site_output), "balanced_accuracy"].mean())

def get_SBM_vertexwise_763(site, train_idx, mode="TL"):
    assert mode in ["TL","RIDL"]

    file = ROOT+"reports/summary_results_sbm_vertexwise_RIDL_TL_with_in_img_normalization.pkl"
    data = read_pkl(file)
    data = data[data["mode"]==mode].copy()

    # mean over 10 runs
    roc_auc = data.loc[(data["site"] == site) & (data["trainset_size"] == train_idx),"roc_auc_te"].mean()
    balanced_accuracy = data.loc[(data["site"] == site) & (data["trainset_size"] == train_idx),"bacc_te"].mean()

    return data, (roc_auc, balanced_accuracy)


