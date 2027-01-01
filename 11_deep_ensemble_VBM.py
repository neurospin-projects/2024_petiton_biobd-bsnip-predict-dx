"""
Builds the 5-model deep ensembles (5-DE) of the VBM voxel-wise DenseNets trained in 10: for each training
set size and LOSO-CV test site, averages the predictions of each of the 252 combinations of 5 of the
10 runs, and computes their ROC-AUC and balanced accuracy. Done for transfer learning (TL) and randomly
initialized (RIDL) models, on the training and test sets.

Paper:     VBM voxel-wise DL (5-DE TL): Tables S10 to S12, Fig. 1 A1, B1-B2; scores used by the combiner (30)
Inputs:    results of 10 (N763_classif_VBM_TL_run<i>/n_<j>/, N763_classif_VBM_RIDL_run<i>/n_<j>/)
Outputs:   reports/combined_model/<train or test>_<TL or RIDL>_VBM_763.pkl
Run after: 10_fine_tuning_VBM_voxelwise.py
"""

import itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from utils import read_pkl, get_predict_sites_list, save_pkl

# inputs
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
PATHS_VBM_763_VOXELWISE_TL=[ROOT+f"N763_classif_VBM_TL_run{i}" for i in range(1,11)]
PATHS_VBM_763_VOXELWISE_RIDL=[ROOT+f"N763_classif_VBM_RIDL_run{i}" for i in range(1,11)]

# outputs
RESULTS_DIR_COMBINED_MODEL=ROOT+"reports/combined_model/"


def get_5DE_VBM_voxelwise_763(train=False, test=True, verbose=False, save=False, mode="TL"):
    """
    saves pandas dataframe with keys train_idx (0 to 8), site, comb_idx, roc_auc, and mean_ypred
    additionnaly returns the mean ROC-AUC values across all sites and combinations for each train set size
    """
    assert train or test and not (train and test),"train or test has to be True, but both cannot be True"
    assert mode in ["TL","RIDL"]
    
    list_sites=get_predict_sites_list()
    final_results_all_combinations = {tr_idx: {site: {} for site in list_sites} for tr_idx in range(9)}
    final_results={tr_idx:{s:{"preds": [], "ytrue": []} for s in list_sites} for tr_idx in range(9)}
    path = PATHS_VBM_763_VOXELWISE_TL if mode=="TL" else PATHS_VBM_763_VOXELWISE_RIDL
    # get predictions from 10 runs
    for run, path_current_run in enumerate(path):
        print("Run", run, "path:", path_current_run)
        for train_idx in range(9):
            for site in list_sites:
                if test : res = read_pkl(path_current_run + f"/n_{train_idx}/Test_{site}_densenet121_vbm_bipolar_epoch199.pkl")
                if train : res = read_pkl(path_current_run + f"/n_{train_idx}/Train_densenet121_vbm_bipolar_epoch_199_site_{site}.pkl")
                y_pred = np.array(res["y_pred"])
                y_true = np.array(res["y_true"])
                final_results[train_idx][site]["preds"].append(y_pred)
                final_results[train_idx][site]["ytrue"].append(y_true)

    # get mean predictions
    for train_idx, site_dict in final_results.items():
        for site, info in site_dict.items(): # loop through s:{"preds": [], "ytrue": []}
            preds = np.stack(info["preds"], axis=0)  # shape: (runs=10, n_samples)
            y_true = info["ytrue"][0] # y_true is the same across runs, so take the first one

            # iterate over all combinations of 5 out of 10
            assert preds.shape[0]==10,"there should be 10 runs available"
            for idx_comb, comb in enumerate(itertools.combinations(range(10), 5)):
                mean_pred = preds[list(comb)].mean(axis=0)
                roc_auc = roc_auc_score(y_true, mean_pred) # get ROC-AUC for 5DE TL 
                # convert probabilities to labels
                # NB: y_pred are the DenseNet outputs before the sigmoid (logits, see 10), so this 0.5 threshold
                # corresponds to a probability of sigmoid(0.5) = 0.62; the ROC-AUC does not depend on the threshold
                y_pred_labels = (mean_pred >= 0.5).astype(int)
                bal_acc = balanced_accuracy_score(y_true, y_pred_labels) # get Balanced-Accuracy for 5DE TL 

                final_results_all_combinations[train_idx][site][idx_comb] = {
                    "mean_ypred": mean_pred, 
                    "ytrue": y_true, 
                    "roc_auc": roc_auc,
                    "balanced_acc": bal_acc
                    }

    # convert to dataframe
    rows = []
    for train_idx, site_dict in final_results_all_combinations.items():
        for site, combos in site_dict.items():
            for comb_idx, comb_info in combos.items():
                rows.append({
                    "train_idx": train_idx,
                    "site": site,
                    "comb_idx": comb_idx,
                    "roc_auc": comb_info["roc_auc"],
                    "balanced_acc": comb_info["balanced_acc"],
                    "mean_ypred": comb_info["mean_ypred"],
                })


    df_summary = pd.DataFrame(rows)
    if verbose: print(df_summary)
    df_roc_means = df_summary.groupby("train_idx")["roc_auc"].mean().reset_index()
    if verbose: print(df_roc_means)
    """
    mean roc auc over all combinations and sites for each train set size index 
    (0 is smallest train set size, 8 is maximum train set size for N763 (~ 700 subjects for training))

    prints something like (for roc_auc test set) : 
        train_idx   roc_auc
    0          0  0.665103
    1          1  0.674698
    2          2  0.687456
        ...
    8          8  0.733329

    """

    # save dataframe is save is True
    split="train" if train else "test"
    if save: save_pkl(df_summary, RESULTS_DIR_COMBINED_MODEL+f"{split}_{mode}_VBM_763.pkl")
    return df_summary, df_roc_means


def main():
    for mode in ["TL", "RIDL"]:
        get_5DE_VBM_voxelwise_763(train=False, test=True, verbose=True, save=True, mode=mode)
        get_5DE_VBM_voxelwise_763(train=True, test=False, verbose=True, save=True, mode=mode)

if __name__ == "__main__":
    main()
