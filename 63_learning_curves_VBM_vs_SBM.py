import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.lines as mlines
import pandas as pd
import os
from tqdm import tqdm

# statistical significance of results 
from scipy.stats import ttest_1samp

from classification_scores_for_combined_model_fetchers import get_vbm_voxelwise_scores, get_SBM_vertexwise_763, \
    get_sbm_vertexwise_scores_machine_learning, get_sbm_vertexwise_scores_deep_learning, get_VBM_voxelwise_763
from utils import get_predict_sites_list, read_pkl, learning_auc, save_pkl

ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
RESULTSFOLDER=ROOT+"results_classif/"
RESULTS_CLASSIF = ROOT+"results_classif/"
RESULTS_DIR_COMBINED_MODEL=ROOT+"reports/combined_model/"

X_VALS = [75, 150, 200, 300, 400, 450, 500, 600, 700]

# output
IMG_ROCAUC = ROOT+"images/learning_curve_VBM_vs_SBM_voxel_vertex_wise_roc_auc.png"
IMG_BACC = ROOT+"images/learning_curve_VBM_vs_SBM_voxel_vertex_wise_balanced_accuracy.png"
METRICS_DICT = ROOT+"reports/VBMvsSBM_voxelvertexwise_metrics_dict_07102025.pkl"
IMG_ROCAUC_MEAN_OVER_CLASSIFIERS = ROOT+"images/learning_curve_VBM_vs_SBM_all_classifiers_roc_auc.png"


def get_list_mean_and_std(df, classifier, feature_type, atlas, metric="roc_auc", dataset="N763", verbose=False):
    """
    Compute mean and standard deviation of performance metric across LOSO-CV sites
    for each training size, along with the area under the learning curve.

    params
    -----
    df : pandas df
        df containing classifier performance results for all feature types,
        datasets, atlases, etc.
    classifier : str
        classifier name ("EN", "svm", "L2LR", "MLP", "xgboost", "densenet", "densenet with transfer").
    feature_type : str
        Feature type used for classification ("vbm_voxelwise", "VBM_ROI","SBM_ROI", etc.)
    atlas : str
        Atlas used for ROI features. Use "NA" for voxelwise.
    metric : str, default="roc_auc"
        Metric to compute; either "roc_auc" or "balanced_accuracy".
    dataset : str, default="N763"
        Dataset name ("N763" or "N861").  
        Note: SBM ROI is only available for N763.
    verbose : bool, default=False
        If True, print the mean values.

    returns
    ----
    mean_list : list of float
        Mean metric values across folds for each training size
    std_list : list of float
        Standard deviation of metric values across folds for each training size
    auc : float
        Area under the learning curve as a percentage of the ideal area
    """
    
    valid_features = [
        "vbm_voxelwise", "VBM_ROI", "SBM_ROI", 
        "SBM_ROI_no_subcortical", "SBM_ROI_7subROI",
        "zscores_VBM_ROI", "zscores_SBM_ROI"
    ]
    valid_classifiers = [
        "EN", "svm", "L2LR", "MLP", 
        "xgboost", "densenet", "densenet with transfer"
    ]
    assert feature_type in valid_features, f"Invalid feature_type: {feature_type}"
    assert classifier in valid_classifiers, f"Invalid classifier: {classifier}"
    assert dataset in ["N763", "N861"], f"Invalid dataset: {dataset}"

    trainingsizes = {
        "N763": [75, 150, 200, 300, 400, 450, 500, 600, 700],
        "N861": [100, 175, 250, 350, 400, 500, 600, 700, 800]
    }
    N_values = trainingsizes[dataset]

    df_filtered = df[
        (df["classifier"] == classifier) &
        (df["feature_type"] == feature_type) &
        (df["atlas"] == atlas) &
        (df["dataset"] == dataset)
    ]

    # ===== Group and compute mean & std =====
    grouped = df_filtered.groupby("train_size_category")[f"test_{metric}"]
    mean_list = grouped.mean().tolist()
    std_list = grouped.std().tolist()

    if verbose:
        print(f"Mean {metric} for {classifier} ({feature_type}, {atlas}, {dataset}): {mean_list}")

    # ===== Compute learning curve AUC =====
    actual_area = np.trapz(mean_list, N_values)
    ideal_area = np.trapz(np.ones_like(N_values), N_values)  # max possible (y=1)
    auc = (actual_area / ideal_area) * 100

    return mean_list, std_list, auc

def save_dict_means_over_classifiers_VBMvsSBM_ROI():
    """ saves classifier metrics for ROI features"""
    df = read_pkl(RESULTS_CLASSIF+'all_classification_results_dataframe.pkl' )
    means_over_classifiers_sbm=[]
    means_over_classifiers_vbm=[]
    for classifier in  ["EN","L2LR","svm","MLP","xgboost"]: 
        means_sbm, _, _ = get_list_mean_and_std(df, classifier, "SBM_ROI", "Destrieux", "roc_auc", dataset="N763")
        means_over_classifiers_sbm.append(means_sbm)
        assert len(means_sbm)==9
        means_vbm, _, _ = get_list_mean_and_std(df, classifier, "VBM_ROI","Neuromorphometrics", "roc_auc", dataset="N763")
        means_over_classifiers_vbm.append(means_vbm)
        assert len(means_vbm)==9

    means_over_classifiers_vbm=np.mean(np.array(means_over_classifiers_vbm),axis=0)
    stds_over_classifiers_vbm=np.std(np.array(means_over_classifiers_vbm),axis=0)

    means_over_classifiers_sbm=np.mean(np.array(means_over_classifiers_sbm),axis=0)
    stds_over_classifiers_sbm=np.std(np.array(means_over_classifiers_sbm),axis=0)

    
    print(np.shape(means_over_classifiers_sbm))
    dict_means = {"means_vbm_ROI":means_over_classifiers_vbm, "means_sbm_ROI":means_over_classifiers_sbm,\
                    "stds_vbm_ROI":stds_over_classifiers_vbm, "stds_sbm_ROI":stds_over_classifiers_sbm}
    save_pkl(dict_means,ROOT+"dict_means_over_classifiers_ROI.pkl")

def compare_learning_curves(metric="roc_auc"):
    """
    Compare VBM vs SBM learning curves (arrays of mean ROC AUCs across LOSO test sites)
    for each classifier using 1 sample t-tests across training set sizes 
    (H0: the difference between the ROC-AUCs of VBM vs SBM features for the same model is equal to 0).
    VBM - SBM --> a positive t-statistic means VBM metrics > SBM metrics

    params
    ----------
    metric : str , "roc_auc" or "bacc"
    
    returns
    -------
    results : dict {classifier_name: {"VBM_means": array, "SBM_means": array,
                           "t_stat": value, "p_val": value}}
    """
    assert metric in ["roc_auc","bacc"]
    idx = 0 if metric == "roc_auc" else 1
    
    sites = get_predict_sites_list()
    metrics_dict = read_pkl(METRICS_DICT)
    classifiers = {
        "EN": ("EN_VBM_voxelwise", "EN_SBM_vertexwise"),
        "L2LR": ("L2LR_VBM_voxelwise", "L2LR_SBM_vertexwise"),
        "SVM": ("SVM_VBM_voxelwise", "SVM_SBM_vertexwise"),
        "5DE TL": ("5DETL_VBM_voxelwise", "5DETL_SBM_vertexwise"),
        "5DE RIDL": ("5DERIDL_VBM_voxelwise", "5DERIDL_SBM_vertexwise"),
        "TL": ("TL_VBM_voxelwise", "TL_SBM_vertexwise"),
        "RI-DL": ("RIDL_VBM_voxelwise", "RIDL_SBM_vertexwise")
    }
    
    train_datasize_idx = list(range(9))
    results = {}
    
    for clf_name, (vbm_key, sbm_key) in classifiers.items():
        mean_diffs = []
        for n in train_datasize_idx:
            diffs = [
                metrics_dict[site][n][vbm_key][idx] -
                metrics_dict[site][n][sbm_key][idx]
                for site in sites
            ]

            if n == 8 and ("TL" in clf_name or "RI" in clf_name): 
                print("vbm ",clf_name," ", metric, np.mean([metrics_dict[site][n][vbm_key][idx] for site in sites]))
                print("sbm ",clf_name," ", metric, np.mean([metrics_dict[site][n][sbm_key][idx] for site in sites]))

            mean_diffs.append(np.mean(diffs))
        
        # one-sample t-test across training sizes
        t_stat, p_val = ttest_1samp(mean_diffs, 0)

        results[clf_name] = {
            "diffs": np.array(mean_diffs),
            "t_stat": t_stat,
            "p_val": p_val,
        }

    print(f"\n=== Comparison of VBM vs SBM learning curves ({metric}) ===")
    for clf, vals in results.items():
        print(f"{clf}: t = {vals['t_stat']:.10f}, p = {vals['p_val']:.10f}")
    """
    === Comparison of VBM vs SBM learning curves (roc_auc) ===
    EN: t = 5.227, p = 0.0008

    L2LR: t = 1.920, p = 0.0911
    SVM: t = 4.861, p = 0.0013

    5DE TL: t = 13.816, p = 0.0000
    5DE RIDL: t = 14.266, p = 0.0000


    === Comparison of VBM vs SBM learning curves (bacc) ===
    EN: t = 4.104, p = 0.0034

    L2LR: t = 7.651, p = 0.0001
    SVM: t = 10.197, p = 0.0000

    5DE TL: t = 2.520, p = 0.0358
    5DE RIDL: t = 4.825, p = 0.0013
    """
    return results

def compare_learning_curves_means(metric="roc_auc"):
    """
    paper's Figure 1 plot a) t stat and p val
    """
    assert metric in ["roc_auc","bacc"]

    metrics_dict_ROI = read_pkl(ROOT+"dict_means_over_classifiers_ROI.pkl")
    metrics_dict_voxel_vertex = read_pkl(ROOT+f"dict_means_over_classifiers_voxel_vertex_{metric}.pkl")

    print(type(metrics_dict_voxel_vertex["means_vbm_voxelwise"]))
    print(np.shape(metrics_dict_voxel_vertex["means_vbm_voxelwise"]))

    dif_voxel_vertex = metrics_dict_voxel_vertex["means_vbm_voxelwise"] - metrics_dict_voxel_vertex["means_sbm_vertexwise"]
    print("VBM voxel models means - SBM vertex models means ",type(dif_voxel_vertex) , np.shape(dif_voxel_vertex))
    dif_roi_vbm_sbm = metrics_dict_ROI["means_vbm_ROI"] - metrics_dict_ROI["means_sbm_ROI"]
    print(type(dif_roi_vbm_sbm) , np.shape(dif_roi_vbm_sbm))

    t_stat, p_val = ttest_1samp(dif_voxel_vertex, 0)
    print(f"VBM - SBM voxel/vertex -wise: t = {t_stat:.10f}, p = {p_val:.10f}")
    t_stat, p_val = ttest_1samp(dif_roi_vbm_sbm, 0)

    print(f"VBM - SBM ROI-wise: t = {t_stat:.10f}, p = {p_val:.10f}")
    """
    VBM - SBM voxel/vertex -wise: t = 12.1281068301, p = 0.0000019771
    VBM - SBM ROI-wise: t = 19.1945960038, p = 0.0000000563
    """

def mean_over_classifiers(d):
    n_values = range(9)
    import re
    means , stds = [], []
    for n in n_values:
        # all values corresponding to *_n{n}
        vals = [v for k, v in d.items() if re.search(fr'_n{n}$', k)]
        means.append(np.mean(vals) if vals else np.nan)
        stds.append(np.std(vals) if vals else np.nan)

    return np.array(means), np.array(stds)

def save_means_over_classifiers(metric="roc_auc", save=False):
    """
    saves mean metric at path across all classifiers for Figure 1 plot a)
    save (bool) : whether to save to a pickle file the mean metric values for VBM and SBM separately for all models

    """
    assert metric in ["roc_auc","bacc"]
    idx=0 if metric=="roc_auc" else 1
    sites= get_predict_sites_list()

    metrics_dict = read_pkl(METRICS_DICT)

    classifiers = {
        "L2LR": ("L2LR_VBM_voxelwise", "L2LR_SBM_vertexwise"),
        "EN": ("EN_VBM_voxelwise", "EN_SBM_vertexwise"),
        "MLP": ("MLP_VBM_voxelwise", "MLP_SBM_vertexwise"),
        "xgboost": ("xgboost_VBM_voxelwise", "xgboost_SBM_vertexwise"),
        "SVM-RBF": ("SVM_VBM_voxelwise", "SVM_SBM_vertexwise"),
        "TL": ("TL_VBM_voxelwise", "TL_SBM_vertexwise"),
        "RI-DL": ("RIDL_VBM_voxelwise", "RIDL_SBM_vertexwise"),
    }

    vbm_curves_all_classifiers, sbm_curves_all_classifiers = {}, {}

    for i, (clf_name, (vbm_key, sbm_key)) in enumerate(classifiers.items()):
        # VBM
        vbm_curve = []
        print(clf_name, " ", vbm_key)
        for n in range(len(X_VALS)):
            vals = [metrics_dict[site][n][vbm_key][idx] for site in sites]
            print("\n",n, "\n",round(100*np.mean(vals),2))
            vbm_curve.append(np.mean(vals))
            vbm_curves_all_classifiers[clf_name+"_n"+str(n)]=np.mean(vals)
        # SBM
        sbm_curve = []
        print(sbm_key)
        for n in range(len(X_VALS)):
            vals = [metrics_dict[site][n][sbm_key][idx] for site in sites]
            sbm_curve.append(np.mean(vals))
            sbm_curves_all_classifiers[clf_name+"_n"+str(n)]=np.mean(vals)
            print("\n",n, "\n",round(100*np.mean(vals),2))

    means_vbm, stds_vbm = mean_over_classifiers(vbm_curves_all_classifiers)
    means_sbm, stds_sbm = mean_over_classifiers(sbm_curves_all_classifiers)
    print(means_vbm)
    print(means_sbm)
    print("\n",stds_vbm)
    print(stds_sbm)
    dict_means = {"means_vbm_voxelwise":means_vbm, "means_sbm_vertexwise":means_sbm,\
                     "stds_vbm_voxelwise":stds_vbm, "stds_sbm_vertexwise":stds_sbm}
    save_pkl(dict_means, ROOT+f"dict_means_over_classifiers_voxel_vertex_{metric}.pkl")


def plot_VBM_voxelwise(metric="roc_auc"):
    """
    Figure 1 plot b)
    plot of learning curves for various ML and DL algorithms for voxelwise VBM features
    (and optionnally vertexwise SBM).
    the 5DE-TL and 5DE-RIDL models are one combination only of 5 models
    """

    assert metric in ["roc_auc","bacc"]
    idx=0 if metric=="roc_auc" else 1
    sites= get_predict_sites_list()

    metrics_dict = read_pkl(METRICS_DICT)
        
    classifiers = {
        "L2LR": ("L2LR_VBM_voxelwise", "L2LR_SBM_vertexwise"),
        "SVM-RBF": ("SVM_VBM_voxelwise", "SVM_SBM_vertexwise"),
        # "MLP": ("MLP_VBM_voxelwise", "MLP_SBM_vertexwise"),
        "TL": ("TL_VBM_voxelwise", "TL_SBM_vertexwise"),
        # "RI-DL": ("RIDL_VBM_voxelwise", "RIDL_SBM_vertexwise"),
    }

    classifiers_names = {
        "L2LR": "linear L2",
        "SVM-RBF": "SVM-RBF",
        "TL": "DL",
    }

    # 5-DE TL VBM voxel-wise scores in here
    scores = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"dict_metrics_combined_model_N763_learning_curves_combined_model_L2LR_vertexwise.pkl")


    deep_palette = sns.color_palette("deep")
    colors = {
        "L2LR": deep_palette[3],
        "EN": deep_palette[1],
        "SVM-RBF": "#009E73", #deep_palette[4],
        "TL": deep_palette[0],
        "MLP":"#8B4513",
        "xgboost" : deep_palette[2],
        "RI-DL": "#FFC0CB",
    }

    string_auc_vbm = ""
    string_auc_sbm = ""

    # figure format
    plt.figure(figsize=(9,6))

    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    vbm_curves_all_classifiers, sbm_curves_all_classifiers = {}, {}

    for i, (clf_name, (vbm_key, sbm_key)) in enumerate(classifiers.items()):
        # VBM
        vbm_curve = []
        vbm_curve_stds = []
        print(clf_name, " ", vbm_key)
        for n in range(len(X_VALS)):
            if clf_name!="TL": mean_aucs = np.mean([metrics_dict[site][n][vbm_key][idx] for site in sites]) 
            else: 
                mean_aucs = np.mean([scores[n][site]["mean_voxelwise_VBM"][0] for site in sites])
                std_aucs = np.mean([scores[n][site]["std_voxelwise_VBM"][0] for site in sites])
                vbm_curve_stds.append(std_aucs)
            print("\n",n, "\n",round(100*mean_aucs,2))
            vbm_curve.append(mean_aucs)
            vbm_curves_all_classifiers[clf_name+"_n"+str(n)]=mean_aucs
        auc_vbm = learning_auc(vbm_curve, X_VALS)
        sns.lineplot(x=X_VALS, y=vbm_curve, color=colors[clf_name],
                     linewidth=5, linestyle="solid", label=classifiers_names[clf_name])
        if clf_name=="TL":
            plt.fill_between(X_VALS, np.array(vbm_curve)-np.array(vbm_curve_stds),
                                np.array(vbm_curve)+np.array(vbm_curve_stds),
                                color=colors[clf_name], alpha=0.25)
        string_auc_vbm+=" "+clf_name+f" ({auc_vbm})," if i!=3 else " "+clf_name+f" ({auc_vbm})" 

        # Single legend entry with both AUCs
        plt.plot([], [], color=colors[clf_name], linewidth=2) #($\Delta = {auc_vbm - auc_sbm:.2f}$)")

    # legends =======================
    # Main legend (bottom)
    first_legend = plt.legend(loc='upper left', fontsize=13)
    plt.gca().add_artist(first_legend)
    # Second legend (top-left: SBM vs VBM linestyle)
    sbm_line = mlines.Line2D([], [], color='grey', linestyle='dashed', label='SBM') #AUC '+string_auc_sbm)
    vbm_line = mlines.Line2D([], [], color='grey', linestyle='solid', label='VBM') #AUC '+string_auc_vbm)
    plt.legend(handles=[vbm_line, sbm_line], loc='lower left', fontsize=13)


    plt.xlabel("training set size", fontsize=14)
    means_vbm, stds_vbm = mean_over_classifiers(vbm_curves_all_classifiers)
    means_sbm, stds_sbm = mean_over_classifiers(sbm_curves_all_classifiers)
    print(means_vbm)
    print(means_sbm)
    print("\n",stds_vbm)
    print(stds_sbm)
    dict_means = {"means_vbm_voxelwise":means_vbm, "means_sbm_vertexwise":means_sbm,\
                     "stds_vbm_voxelwise":stds_vbm, "stds_sbm_vertexwise":stds_sbm}

    if metric == "roc_auc":
        plt.ylabel("ROC-AUC on test set", fontsize=14)
        
    else:
        plt.ylabel("Balanced-Accuracy on test set", fontsize=14)

    # plt.title("VBM voxel-wise vs SBM vertex-wise classification performance", fontsize=16)
    # plt.title("VBM voxel-wise performance on test sets", fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim(bottom=0.5, top=0.78)
    plt.yticks(list(plt.yticks()[0]) + [0.78])

    if metric == "roc_auc":
        plt.savefig(IMG_ROCAUC, dpi=300, bbox_inches='tight')
        print("figure saved at ",IMG_ROCAUC)

    else:
        plt.savefig(IMG_BACC, dpi=300, bbox_inches='tight')
        print("figure saved at ",IMG_BACC)


def get_all_metrics(save=False):
    """
    saves metrics for all classifiers in a dictionnary at path METRICS_DICT
    """
    comb_idx = 1
    sites = get_predict_sites_list()

    metrics={site:{n:{} for n in range(9)} for site in sites} # contains tuples (roc_auc, balanced_accuracy)

    for site in tqdm(sites, desc="Processing sites", leave=False):
        for n in range(9):
            # ML
            # VBM voxelwise
            dataEN = read_pkl(RESULTSFOLDER+f"classifVoxelWise/ML/EN_N{n}_VBM_voxelwise_N763.pkl")
            metrics[site][n]["EN_VBM_voxelwise"] = (dataEN[site]['roc_auc'], dataEN[site]['balanced-accuracy'])

            dataL2LR = read_pkl(RESULTSFOLDER+f"classifVoxelWise/ML/L2LR_N{n}_VBM_voxelwise_N763.pkl")
            metrics[site][n]["L2LR_VBM_voxelwise"] = (dataL2LR[site]['roc_auc'], dataL2LR[site]['balanced-accuracy'])

            dataSVM = read_pkl(RESULTSFOLDER+f"classifVoxelWise/ML/svm_N{n}_VBM_voxelwise_N763.pkl")
            metrics[site][n]["SVM_VBM_voxelwise"] = (dataSVM[site]['roc_auc'], dataSVM[site]['balanced-accuracy'])

            dataMLP = read_pkl(RESULTSFOLDER+f"classifVoxelWise/ML/MLP_N{n}_VBM_voxelwise_N763.pkl")
            metrics[site][n]["MLP_VBM_voxelwise"] = (dataMLP[site]['roc_auc'], dataMLP[site]['balanced-accuracy'])

            dataxgboost = read_pkl(RESULTSFOLDER+f"classifVoxelWise/ML/xgboost_N{n}_VBM_voxelwise_N763.pkl")
            metrics[site][n]["xgboost_VBM_voxelwise"] = (dataxgboost[site]['roc_auc'], dataxgboost[site]['balanced-accuracy'])


            # SBM vertexwise    
            _, _, metrics[site][n]["SVM_SBM_vertexwise"] = get_sbm_vertexwise_scores_machine_learning(site, n, model="svm")
            _, _, metrics[site][n]["L2LR_SBM_vertexwise"]  = get_sbm_vertexwise_scores_machine_learning(site, n, model="L2LR")
            _, _, metrics[site][n]["EN_SBM_vertexwise"]  = get_sbm_vertexwise_scores_machine_learning(site, n, model="EN")
            _, _, metrics[site][n]["MLP_SBM_vertexwise"]  = get_sbm_vertexwise_scores_machine_learning(site, n, model="MLP")
            _, _, metrics[site][n]["xgboost_SBM_vertexwise"]  = get_sbm_vertexwise_scores_machine_learning(site, n, model="xgboost")

            # TL 5-DE
            _, _, metrics[site][n]["5DETL_VBM_voxelwise"] = get_vbm_voxelwise_scores(site, n, comb_idx, mode="TL")
            _, _, metrics[site][n]["5DETL_SBM_vertexwise"] = get_sbm_vertexwise_scores_deep_learning(site, n, comb_idx, mode="TL")

            # TL 
            _, metrics[site][n]["TL_VBM_voxelwise"] = get_VBM_voxelwise_763(site, n, mode="TL")
            _, metrics[site][n]["TL_SBM_vertexwise"] = get_SBM_vertexwise_763(site, n, mode="TL")

            # RIDL 5-DE
            _, _, metrics[site][n]["5DERIDL_VBM_voxelwise"] = get_vbm_voxelwise_scores(site, n, comb_idx, mode="RIDL")
            _, _, metrics[site][n]["5DERIDL_SBM_vertexwise"] = get_sbm_vertexwise_scores_deep_learning(site, n, comb_idx, mode="RIDL")

            # RIDL
            _, metrics[site][n]["RIDL_VBM_voxelwise"] = get_VBM_voxelwise_763(site, n, mode="RIDL")
            _, metrics[site][n]["RIDL_SBM_vertexwise"] = get_SBM_vertexwise_763(site, n, mode="RIDL")


    if save: save_pkl(metrics, METRICS_DICT)
    return metrics

def plot_means_VBMvsSBM_ROI_voxels(metric="roc_auc"):
    """
    paper's Figure 1 plot a) 
    """
    assert metric in ["roc_auc","bacc"]

    metrics_dict_ROI = read_pkl(ROOT+"dict_means_over_classifiers_ROI.pkl")
    metrics_dict_voxel_vertex = read_pkl(ROOT+f"dict_means_over_classifiers_voxel_vertex_{metric}.pkl")

    deep_palette = sns.color_palette("deep")
    colors = {
            "ROI": deep_palette[0],
            "voxel_vertex": deep_palette[1],
        }

 
    plt.figure(figsize=(9,6))

    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)


    # ROI
    sns.lineplot(x=X_VALS, y=metrics_dict_ROI["means_vbm_ROI"], color=colors["ROI"],
                    linewidth=5, linestyle="solid",label="ROI")
    plt.fill_between(
        X_VALS,
        np.array(metrics_dict_ROI["means_vbm_ROI"]) - np.array(metrics_dict_ROI["stds_vbm_ROI"]),
        np.array(metrics_dict_ROI["means_vbm_ROI"]) + np.array(metrics_dict_ROI["stds_vbm_ROI"]),
        color=colors["ROI"],
        alpha=0.2
    )

    sns.lineplot(x=X_VALS, y=metrics_dict_ROI["means_sbm_ROI"], color=colors["ROI"],
                    linewidth=5, linestyle="dashed")
    plt.fill_between(
        X_VALS,
        np.array(metrics_dict_ROI["means_sbm_ROI"]) - np.array(metrics_dict_ROI["stds_sbm_ROI"]),
        np.array(metrics_dict_ROI["means_sbm_ROI"]) + np.array(metrics_dict_ROI["stds_sbm_ROI"]),
        color=colors["ROI"],
        alpha=0.2
    )
    
    # voxel/vertex
    sns.lineplot(x=X_VALS, y=metrics_dict_voxel_vertex["means_vbm_voxelwise"], color=colors["voxel_vertex"],
                    linewidth=5, linestyle="solid",label="voxel/vertex")
    plt.fill_between(
        X_VALS,
        np.array(metrics_dict_voxel_vertex["means_vbm_voxelwise"]) - np.array(metrics_dict_voxel_vertex["stds_vbm_voxelwise"]),
        np.array(metrics_dict_voxel_vertex["means_vbm_voxelwise"]) + np.array(metrics_dict_voxel_vertex["stds_vbm_voxelwise"]),
        color=colors["voxel_vertex"],
        alpha=0.2
    )

    sns.lineplot(x=X_VALS, y=metrics_dict_voxel_vertex["means_sbm_vertexwise"], color=colors["voxel_vertex"],
                    linewidth=5, linestyle="dashed")
    plt.fill_between(                               
        X_VALS,
        np.array(metrics_dict_voxel_vertex["means_sbm_vertexwise"]) - np.array(metrics_dict_voxel_vertex["stds_sbm_vertexwise"]),
        np.array(metrics_dict_voxel_vertex["means_sbm_vertexwise"]) + np.array(metrics_dict_voxel_vertex["stds_sbm_vertexwise"]),
        color=colors["voxel_vertex"],
        alpha=0.2
    )

    # Main legend (bottom)
    first_legend = plt.legend(loc='lower left', fontsize=13)
    plt.gca().add_artist(first_legend)

    # Second legend (top-left: SBM vs VBM linestyle)
    sbm_line = mlines.Line2D([], [], color='grey', linestyle='dashed', label='SBM')
    vbm_line = mlines.Line2D([], [], color='grey', linestyle='solid', label='VBM')
    plt.legend(handles=[vbm_line, sbm_line], loc='upper left', fontsize=13)

    plt.xlabel("training set size", fontsize=14)
    plt.ylabel("ROC-AUC on test set", fontsize=14)
    

    # plt.title("VBM vs FreeSurfer-based features performance on test sets", fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5) # grid with dashed lines
    plt.ylim(bottom=0.5, top=0.78)
    plt.yticks(list(plt.yticks()[0]) + [0.78])

    plt.savefig(IMG_ROCAUC_MEAN_OVER_CLASSIFIERS, dpi=300, bbox_inches='tight')
    print("figure saved at ",IMG_ROCAUC_MEAN_OVER_CLASSIFIERS)
   
def plot_combiner_learning_curves(filename="learning_curves_combined_model_L2LR_vertexwise", metric="roc_auc"):
    """Figure 1, plot c) in paper"""
    scores = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"dict_metrics_combined_model_N763_{filename}.pkl")
    assert metric in ["roc_auc","bacc"],"metric must be ROC-AUC or Balanced-Accuracy"
    idx=0 if metric=="roc_auc" else 1

    """
    scores is a dict with keys 0,1,2,3,4,...,8 for training set size,
    with values that are dicts with keys Baltimore, Boston,...,geneve (test sites),
    with values that are dicts with keys :
    "mean_voxelwise_VBM" - mean over 252 5-DE TL models using VBM voxelwise features
    "std_voxelwise_VBM" - corresponding std 
    "VBM_voxelwise_comb0", "VBM_voxelwise_comb1", ..., "VBM_voxelwise_comb251" - metrics for each 5-DE TL combination
    'ROI_SBM', 'ROI_VBM', 'SBM_vertexwise' - metrics for each of these three models
    'mean_combined_model', 'std_combined_model' - 
        mean and std over 252 combined models made up of:
        one VBM ROI model, one SBM ROI model, one SBM vertex-wise model, and 252 5-DE TL models
    and the corresponding values are tuples: (ROC-AUC value, Balanced Accuracy value)
    """

    keys_mean = ["ROI_SBM", "ROI_VBM","SBM_vertexwise",
                "mean_voxelwise_VBM", "mean_vertexwise_SBM",
                "mean_combined_model"]
    keys_std  = {"mean_voxelwise_VBM": "std_voxelwise_VBM",
                "mean_vertexwise_SBM": "std_vertexwise_SBM",
                "mean_combined_model":"std_combined_model"}


    curves = {k: [] for k in keys_mean}
    stds   = {k: [] for k in keys_std}

    for train_idx in sorted(scores.keys()):
        site_dict = scores[train_idx]

        for k in keys_mean:
            if any(k in site_dict[site] for site in site_dict):
                vals = [site_dict[site][k][idx] for site in site_dict] # 0 is for roc_auc, 1 is for bacc
                curves[k].append(np.mean(vals))

        for k_mean, k_std in keys_std.items():
            if any(k_std in site_dict[site] for site in site_dict):
                vals_std = [site_dict[site][k_std][idx] for site in site_dict] # 0 is for roc_auc, 1 is for bacc
                stds[k_mean].append(np.mean(vals_std))


    aucs = {k: learning_auc(curves[k], X_VALS) for k in curves if any(k in site_dict[site] for site in site_dict)}

    # figure format
    plt.figure(figsize=(9,6))
    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    deep_palette = sns.color_palette("deep")
    colors={
        "ROI_SBM" : deep_palette[1],
        "ROI_VBM" : "#009E73" , #deep_palette[4],
        "SBM_vertexwise" : deep_palette[3],
        "mean_vertexwise_SBM" : deep_palette[2],
        "mean_combined_model":"#8B4513",
        "mean_voxelwise_VBM":deep_palette[0]
    }

    for key in ["ROI_VBM", "ROI_SBM", "SBM_vertexwise", "mean_voxelwise_VBM", "mean_combined_model"]:
        if any(key in site_dict[site] for site in site_dict):
            y = curves[key]
            auc_txt = aucs[key]

            label_map = {
                "ROI_VBM":        f"VBM ROI",# (AUC={auc_txt})",
                "ROI_SBM":        f"SBM ROI",# (AUC={auc_txt})",
                "mean_voxelwise_VBM": f"VBM voxelwise",# (AUC={auc_txt})",
                # "mean_vertexwise_SBM": f"SBM vertexwise",# (AUC={auc_txt})",
                "mean_combined_model": f"Combiner model",# (AUC={auc_txt})",
                "SBM_vertexwise": f"SBM vertexwise",# (AUC={auc_txt})",
            }

            if "VBM" in key: sns.lineplot(x=X_VALS, y=y, color=colors[key],  linewidth=5, linestyle="solid", label=label_map[key])
            if "SBM" in key: sns.lineplot(x=X_VALS, y=y, color=colors[key],  linewidth=5, linestyle="dashed", label=label_map[key])
            if "combined" in key: sns.lineplot(x=X_VALS, y=y, color=colors[key],  linewidth=5, linestyle="dotted", label=label_map[key])

            if key in keys_std:
                s = stds[key]
                plt.fill_between(X_VALS, np.array(y)-np.array(s),
                                np.array(y)+np.array(s),
                                color=colors[key], alpha=0.25)
            
    plt.xlabel("training set size", fontsize=14)
    if metric=="roc_auc": plt.ylabel("ROC-AUC on test set", fontsize=14)
    if metric=="bacc": plt.ylabel("Balanced-Accuracy on test set", fontsize=14)

    plt.legend(loc='upper right', fontsize=12)

    # sbm_line = mlines.Line2D([], [], color='grey', linestyle='dashed', linewidth=3, label='SBM') 
    # vbm_line = mlines.Line2D([], [], color='grey', linestyle='solid', linewidth=3, label='VBM')
    # vbm_line = mlines.Line2D([], [], color='grey', linestyle='dotted', linewidth=3, label='Combiner') 

    # plt.legend(handles=[vbm_line, sbm_line], loc='lower left', fontsize=13)


    # plt.title("Combiner model performance on test sets", fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim(bottom=0.5, top=0.78)
    plt.yticks([*plt.yticks()[0][:-1], 0.80])

    plt.legend(loc="upper left", fontsize=13)
    plt.tight_layout()
    plotfile = ROOT+f"images/{filename}_{metric}.png"

    plt.savefig(plotfile, dpi=300, bbox_inches="tight")
    print("plot saved at ", plotfile)
    plt.close()

def plot_learning_curve_ROI_VBMvsSBM(filename="small_plot_ROI",metric="roc_auc"):
    """ mini plot 1 """
    assert metric in ["roc_auc","bacc"],"metric must be ROC-AUC or Balanced-Accuracy"

    df = read_pkl(RESULTS_CLASSIF+'all_classification_results_dataframe.pkl' )

    deep_palette = sns.color_palette("deep")

    colors={
        "svm" : "#009E73" , #deep_palette[4],
        "MLP" : deep_palette[6], # "#8B4513",
        "L2LR" : deep_palette[3],
        "xgboost":deep_palette[0],
        "EN" : deep_palette[1]
    }

    # figure format
    plt.figure(figsize=(7,5))
    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    LW=4

    for classifier in  ["EN","L2LR","svm","MLP","xgboost"]: 
        means_vbm, _, _ = get_list_mean_and_std(df, classifier, "VBM_ROI","Neuromorphometrics", metric, dataset="N763")
        means_sbm, _, _ = get_list_mean_and_std(df, classifier, "SBM_ROI", "Destrieux", metric, dataset="N763")
        sns.lineplot(x=X_VALS, y=means_vbm, color=colors[classifier],   linestyle="solid",linewidth=LW)
        sns.lineplot(x=X_VALS, y=means_sbm, color=colors[classifier], alpha=0.7,  linestyle="dashed",linewidth=LW)
    
    vbm_line = mlines.Line2D([], [], color='grey', linestyle='solid', label='VBM',linewidth=3)
    sbm_line = mlines.Line2D([], [], color='grey', linestyle='dashed', label='SBM',linewidth=3) 

    plt.legend(handles=[vbm_line, sbm_line], loc='lower left', fontsize=13)
    plt.ylim(bottom=0.5, top=0.78)
    plt.yticks([*plt.yticks()[0][:-1], 0.80])
    plt.tight_layout()
    plotfile = ROOT+f"images/{filename}_{metric}.png"

    plt.savefig(plotfile, dpi=300, bbox_inches="tight")
    print("plot saved at ", plotfile)
    plt.close()

def plot_learning_curve_voxel_vertex_VBMvsSBM(metric="roc_auc"):
    """
    mini plot 2
    """
    assert metric in ["roc_auc","bacc"]
    idx=0 if metric=="roc_auc" else 1
    sites= get_predict_sites_list()

    metrics_dict = read_pkl(METRICS_DICT)
        
    classifiers = {
        "L2LR": ("L2LR_VBM_voxelwise", "L2LR_SBM_vertexwise"),
        "svm": ("SVM_VBM_voxelwise", "SVM_SBM_vertexwise"),
        "TL": ("TL_VBM_voxelwise", "TL_SBM_vertexwise"),

    }

    classifiers_names = {
        "L2LR": "linear L2",
        "svm": "SVM-RBF",
        "TL": "DL",

    }

    # 5-DE TL VBM voxel-wise scores in here
    scores = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"dict_metrics_combined_model_N763_learning_curves_combined_model_L2LR_vertexwise.pkl")
    
    # fetch 5-DE TL SBM vertex-wise scores
    file_sbm_deep_ensemble_transfer_summary = ROOT+"reports/file_sbm_deep_ensemble_transfer_summary.pkl"
    if not os.path.exists(file_sbm_deep_ensemble_transfer_summary):
        mean_metric_sbm_vertexwise, std_metric_sbm_vertexwise = [] , []
        for i in range(9):
            mean_over_combinations = []
            for comb_idx in range(252):
                metrics_by_combination = []
                for site in sites: 
                    tr_scores, te_scores, metrics = get_sbm_vertexwise_scores_deep_learning(site, i, comb_idx, mode="TL")
                    val = metrics[0] if metric=="roc_auc" else metrics[1]
                    metrics_by_combination.append(val)
                print(f"mean over sites for combination nb {comb_idx} is {round(100*np.mean(metrics_by_combination),2)}")
                mean_over_combinations.append(metrics_by_combination)
            print(f"mean over combinations for train set size {X_VALS[i]}: {round(100*np.mean(mean_over_combinations),2)}")
            mean_metric_sbm_vertexwise.append(np.mean(mean_over_combinations))
            # shape: (n_combinations, n_sites)
            arr = np.array(mean_over_combinations)
            print("arr ",np.shape(arr))

            mean_per_combination = arr.mean(axis=1)   # average over sites
            print("mean_per_combination ",np.shape(mean_per_combination))
            std_metric_sbm_vertexwise.append(np.std(mean_per_combination))
            
        save_pkl({"mean_metric_sbm_vertexwise":mean_metric_sbm_vertexwise,"std_metric_sbm_vertexwise":std_metric_sbm_vertexwise},
                 file_sbm_deep_ensemble_transfer_summary)
    else: 
        file_sbm_DE_transfer_summary = read_pkl(file_sbm_deep_ensemble_transfer_summary)
        mean_metric_sbm_vertexwise, std_metric_sbm_vertexwise = \
            file_sbm_DE_transfer_summary["mean_metric_sbm_vertexwise"], file_sbm_DE_transfer_summary["std_metric_sbm_vertexwise"]
       

    deep_palette = sns.color_palette("deep")

    colors={
        "svm" : "#009E73", 
        "L2LR" : deep_palette[3],
        "TL": deep_palette[0],
    }

    plt.figure(figsize=(7,5))

    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    LW=4

    vbm_curves_all_classifiers, sbm_curves_all_classifiers = {}, {}

    for i, (clf_name, (vbm_key, sbm_key)) in enumerate(classifiers.items()):
        # VBM
        vbm_curve ,sbm_curve = [], []
        vbm_curve_stds = []
        for n in range(len(X_VALS)):
            if clf_name!="TL": 
                mean_aucs = np.mean([metrics_dict[site][n][vbm_key][idx] for site in sites]) 
                mean_aucs_sbm = np.mean([metrics_dict[site][n][sbm_key][idx] for site in sites]) 
            else: 
                mean_aucs = np.mean([scores[n][site]["mean_voxelwise_VBM"][0] for site in sites])
                std_aucs = np.mean([scores[n][site]["std_voxelwise_VBM"][0] for site in sites])
                vbm_curve_stds.append(std_aucs)
            vbm_curve.append(mean_aucs)
            sbm_curve.append(mean_aucs_sbm)
            vbm_curves_all_classifiers[clf_name+"_n"+str(n)]=mean_aucs
            sbm_curves_all_classifiers[clf_name+"_n"+str(n)]=mean_aucs_sbm
        
        sns.lineplot(x=X_VALS, y=vbm_curve, color=colors[clf_name],
                     linestyle="solid", label=classifiers_names[clf_name],linewidth=LW,)
        
        if clf_name=="TL": 
            sbm_curve = mean_metric_sbm_vertexwise
            sbm_curve_stds = std_metric_sbm_vertexwise

        sns.lineplot(x=X_VALS, y=sbm_curve, color=colors[clf_name],
                     linestyle="dashed", alpha=0.7, linewidth=LW)
        
        if clf_name=="TL": # shading for 5-DE TL
            plt.fill_between(X_VALS, np.array(vbm_curve)-np.array(vbm_curve_stds),
                                np.array(vbm_curve)+np.array(vbm_curve_stds),
                                color=colors[clf_name], alpha=0.25)
            plt.fill_between(X_VALS, np.array(sbm_curve)-np.array(sbm_curve_stds),
                                np.array(sbm_curve)+np.array(sbm_curve_stds),
                                color=colors[clf_name], alpha=0.15)


        # Single legend entry with both AUCs
        plt.plot([], [], color=colors[clf_name], linewidth=3)

    # legend (top-left: SBM vs VBM linestyle)
    first_legend = plt.legend(loc='upper left', fontsize=10)
    plt.gca().add_artist(first_legend)
    sbm_line = mlines.Line2D([], [], color='grey', linestyle='dashed', label='SBM',linewidth=3)
    vbm_line = mlines.Line2D([], [], color='grey', linestyle='solid', label='VBM',linewidth=3)
    plt.legend(handles=[vbm_line, sbm_line], loc='lower left', fontsize=13)

    plt.ylim(bottom=0.5, top=0.78)
    plt.yticks(list(plt.yticks()[0]) + [0.78])

    filepath= ROOT+"images/learning_curve_voxel_vertex_mini_plot.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print("figure saved at ",filepath)

   
def bar_plot_by_sites_combiner_model( plotfile="mini_bar_plot.png", metric="roc_auc", all_sites=False):
    """
    mini plot 3
    metric : str, "roc_auc" or "bacc"
    """
    if all_sites: plotfile = "bar_plot.png"
    assert metric in ["roc_auc", "bacc"]
    idx = 0 if metric == "roc_auc" else 1
    # figure format
    plt.figure(figsize=(7,5))
    # remove top and right framing of plot
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    # metrics_dict format: metrics_dict[n][site][classifier]    .pkl
    deep_palette = sns.color_palette("deep")

    colors = {
        "ROI SBM": deep_palette[1],
        "ROI VBM": "#009E73",
        "SBM vertex-wise": deep_palette[3],
        "VBM voxel-wise": deep_palette[0],
        "Combiner model": "#8B4513",
    }

    metrics_dict = read_pkl(RESULTS_DIR_COMBINED_MODEL+"dict_metrics_combined_model_N763_learning_curves_combined_model_L2LR_vertexwise.pkl")  

    n=8 # index of training set size (8 is max)
    sites = metrics_dict[n].keys()
    data = []

    for site in sites:
        d = metrics_dict[n][site]
        combined = d["mean_combined_model"][idx]
        roi_sbm = d["ROI_SBM"][idx]
        roi_vbm = d["ROI_VBM"][idx]
        vertexwise_sbm = d["SBM_vertexwise"][idx]
        voxelwise_vbm = d["mean_voxelwise_VBM"][idx]
        data.append({
            "Site": site,
            "Combiner model": combined,
            "ROI SBM": roi_sbm,
            "ROI VBM": roi_vbm,
            "SBM vertex-wise": vertexwise_sbm,
            "VBM voxel-wise": voxelwise_vbm
        })

    df = pd.DataFrame(data)
    group_features = [
        "ROI SBM",
        "ROI VBM",
        "SBM vertex-wise",
        "VBM voxel-wise",
    ]
    df["mean_4bars"] = df[group_features].mean(axis=1)

    df_sorted = df.sort_values("mean_4bars")

    if not all_sites:
        lowest_2  = df_sorted.head(3)
        highest_2 = df_sorted.tail(3)
        print("lowest_2 ",lowest_2)
        print("highest_2 ",highest_2)

        lowest_sites  = lowest_2["Site"].tolist()
        highest_sites = highest_2["Site"].tolist()
        selected_sites = lowest_sites + highest_sites

    else: selected_sites =  get_predict_sites_list()

    # reshape data into long format for seaborn barplot
    df_melted = df.drop(columns="mean_4bars").melt(
        id_vars="Site",
        var_name="Feature type",
        value_name="ROC-AUC"
    )
    

    df_selected = df_melted[df_melted["Site"].isin(selected_sites)]
    ax = sns.barplot(
        data=df_selected,
        x="Site",
        y="ROC-AUC",
        hue="Feature type",
        palette=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    plt.legend(
        loc='upper right',  # choose location
        fontsize=12,
        ncol=2,             # number of columns
        frameon=True        # optional: show box around legend
    )

    # Set alpha for all bars except the Combiner model
    for patch, feature in zip(ax.patches, df_selected["Feature type"]):
        if feature != "Combiner model":
            patch.set_alpha(0.6)
        else:
            patch.set_alpha(1.0)  # fully opaque for Combiner

    for patch, feature in zip(ax.patches, df_selected["Feature type"]):
        if feature == "Combiner model":
            x = patch.get_x() + patch.get_width() / 2  # center of the bar
            y = patch.get_height()                      # top of the bar
            ax.text(
                x, y + 0.005,   # slightly above the bar
                "★",            # Unicode star
                ha='center', va='bottom',
                color='black',
                fontsize=14
            )
    
    if not all_sites:
        print("Lowest 2 sites:")
        print(lowest_2[["Site", "mean_4bars"]])

        print("\nHighest 2 sites:")
        print(highest_2[["Site", "mean_4bars"]])
    plt.tight_layout()
    plt.show()

    plotfile = ROOT+f"images/{filename}_{metric}.png"
    plt.savefig(plotfile, dpi=300, bbox_inches="tight")
    # print("plot saved at ", plotfile)
    # plt.close()


def main(): 
    bar_plot_by_sites_combiner_model(all_sites=True)
    # plot_learning_curve_ROI_VBMvsSBM() 
    # plot_learning_curve_voxel_vertex_VBMvsSBM() 
    # compare_learning_curves_means()
    # get_all_metrics(True)    
    # save_means_over_classifiers(save=True)
    # plot_means_VBMvsSBM_ROI_voxels()

    # plot_VBM_voxelwise()
    # plot_combiner_learning_curves()
    # compare_learning_curves()
    # compare_learning_curves("bacc")



if __name__ == '__main__':
    main()