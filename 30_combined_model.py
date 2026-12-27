import numpy as np, pandas as pd
from utils import read_pkl, get_predict_sites_list, get_scores_pipeline, save_pkl, learning_auc

# for linear model (= scikit learn imports)
from sklearn.model_selection import GridSearchCV
import sklearn.linear_model as lm
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from tqdm import tqdm

# plot
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.lines as mlines
# from learning_curves_VBM_vs_SBM import plot_learning_curves
from sklearn.metrics import cohen_kappa_score

from scipy.stats import ttest_1samp
import itertools

from classification_scores_for_combined_model_fetchers import get_sbm_roi_scores, get_vbm_roi_scores, get_vbm_voxelwise_scores, \
    get_sbm_vertexwise_scores_machine_learning, get_sbm_vertexwise_scores_deep_learning

# inputs
ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR = ROOT+"data/processed/"
LEARNING_CRV_TL_DIR = ROOT+"models/TL/TL_learningcurve/"
PATHS_VBM_763_VOXELWISE_TL=[ROOT+f"N763_classif_VBM_TL_run{i}" for i in range(1,11)]
PATHS_VBM_763_VOXELWISE_RIDL=[ROOT+f"N763_classif_VBM_RIDL_run{i}" for i in range(1,11)]
SPLITS_DICT_N763_PARTICIPANT_IDS_VBM_VOXELWISE = DATA_DIR+"participant_ids_tr_te_all_lrncurv_splits_DL_N763.pkl"
SPLITS_DICT_N763_PARTICIPANT_IDS_SBM_VERTEXWISE = DATA_DIR+"participant_ids_test_all_trainset_sizes_N763_SBM_vertexwise.pkl"

# ouputs
RESULTS_DIR_COMBINED_MODEL=ROOT+"reports/combined_model/"
RESULTS_DICT = RESULTS_DIR_COMBINED_MODEL+"summary_dict_results.pkl"
PLOTS_FOLDER=ROOT+"images/"

def bar_plot_by_sites_combiner_model(metric="roc_auc"):
    """
    plots a bar plot with ROC-AUCs (alternatively balanced accuracy) at max train set size (N approx. = 700) 
    for combiner model and all its base classifiers

    params
    ----------
    metric : str, "roc_auc" or "bacc"
    """
    assert metric in ["roc_auc", "bacc"]
    idx = 0 if metric == "roc_auc" else 1

    # metrics_dict format: metrics_dict[n][site][classifier]    .pkl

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
    # reshape data into long format for seaborn barplots
    df_melted = df.melt(id_vars="Site", var_name="Feature type", value_name="ROC-AUC")

    sns.set_theme(style="whitegrid")

    # choosing 5 distinct colors from seaborn’s palette
    palette = sns.color_palette("colorblind", 5)

    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=df_melted, x="Site", y="ROC-AUC", hue="Feature type", palette=palette)

    plt.xticks(rotation=75)
    plt.title("Combiner model vs. its base classifiers for each LOSO-CV test site", fontsize=20)
    plt.ylabel("ROC-AUC", fontsize=16)
    plt.xlabel("site", fontsize=16)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.show()

        


def compare_combined_vs_others(metric="roc_auc"):
    """
    Compare mean_combined_model vs other classifiers (mean_voxelwise_VBM,
    mean_vertexwise_SBM, ROI_VBM, ROI_SBM) with one-sample t-tests
    across sites for each training set size.
    the mean is computed across the 252 5-DE TL ensembles 
    (the std is related to the choice of five out of ten TL models for voxel-wise VBM features)
    Here, we're interested in the overall trend (whether the combiner model performs generally better than its base models,
    so we use the means directly).

    params
    ----------
    metric : str, "roc_auc" or "bacc"
    
    returns
    -------
    results : dict {comparison: {n: {"diffs": array, "t_stat": float, "p_val": float}}}
    """
    assert metric in ["roc_auc","bacc"]
    idx = 0 if metric == "roc_auc" else 1

    # metrics_dict format: metrics_dict[n][site][classifier]    .pkl

    metrics_dict = read_pkl(RESULTS_DIR_COMBINED_MODEL+"dict_metrics_combined_model_N763_learning_curves_combined_model_L2LR_vertexwise.pkl")  
    # metrics_dict = read_pkl(RESULTS_DIR_COMBINED_MODEL+"dict_metrics_combined_model_N763_learning_curves_combined_model_onlyROI.pkl")
    classifiers = list(metrics_dict[0]["Baltimore"].keys())
    comparisons = [c for c in classifiers if "std" not in c and "comb" not in c] # ['ROI_SBM', 'ROI_VBM', 'SBM_vertexwise' 'mean_voxelwise_VBM']
    results = {comp:{n:{} for n in range(9)} for comp in comparisons}

    for n in range(9):
        sites = metrics_dict[n].keys()

        for comp in comparisons:
            diffs = []
            mean_metric_oneclassif = []
            for site in sites:
                d = metrics_dict[n][site]
                combined = d["mean_combined_model"][idx]
                other = d[comp][idx]
                if n==8: 
                    mean_metric_oneclassif.append(other)
                diffs.append(combined - other)
            if n==8: 
                if comp == comparisons[0]: print(f"combined model mean {metric} : {combined}")
                print(f"{comp} mean {metric} over sites at max train set size : {round(np.mean(mean_metric_oneclassif),4)}, inter-site std \
                    {round(np.std(mean_metric_oneclassif),4)}")

            # one-sample t-test: is mean difference != 0
            t_stat, p_val = ttest_1samp(diffs, 0)

            results[comp][n] = {
                "diffs": np.array(diffs),
                "t_stat": t_stat,
                "p_val": p_val,
            }

    print(f"\n=== Combined vs others ({metric}) ===")
    for comp, vals in results.items():
        print(f"\nComparison: mean_combined_model vs {comp}")
        for n, stats in vals.items():
            print(f"  Size {n}: t = {stats['t_stat']:.3f}, p = {stats['p_val']:.8f}")

    # print("\ntest significance of difference btw VBM ROI and VBM voxelwise performances:")
    # for n in range(9):
    #     diffs = []
    #     mean_metric_oneclassif = []
    #     for site in sites:
    #         d = metrics_dict[n][site]
    #         roi_VBM = d['ROI_VBM'][idx]
    #         mean_voxelwise_VBM = d['mean_voxelwise_VBM'][idx]
    #         diffs.append(mean_voxelwise_VBM - roi_VBM) # does DL/voxel have higher ROC AUC than ROI + SVM RBF? (for VBM in both cases)
    #     t_stat, p_val = ttest_1samp(diffs, 0)
    #     print(f"differences voxel-wise VBM - ROI VBM for train size index {n}: p-val : {p_val:.3f}, t-stat {t_stat:.3f}")
    
    """
    size 0 is the smallest training set size, size 8 is the maximum training set size
    === Combined vs others (roc_auc) ===

    Comparison: mean_combined_model vs ROI_SBM
    Size 0: t = 3.639, p = 0.0039
    Size 1: t = 5.256, p = 0.0003
    Size 2: t = 4.611, p = 0.0008
    Size 3: t = 5.139, p = 0.0003
    Size 4: t = 3.611, p = 0.0041
    Size 5: t = 4.886, p = 0.0005
    Size 6: t = 3.977, p = 0.0022
    Size 7: t = 5.185, p = 0.0003
    Size 8: t = 9.627, p = 0.0000

    Comparison: mean_combined_model vs ROI_VBM
    Size 0: t = -0.271, p = 0.7912
    Size 1: t = 0.345, p = 0.7367
    Size 2: t = 1.088, p = 0.2999
    Size 3: t = 1.027, p = 0.3264
    Size 4: t = 2.736, p = 0.0194
    Size 5: t = 1.800, p = 0.0994
    Size 6: t = 1.479, p = 0.1671
    Size 7: t = 2.128, p = 0.0568
    Size 8: t = 2.786, p = 0.0177

    Comparison: mean_combined_model vs SBM_vertexwise
    Size 0: t = 2.716, p = 0.0201
    Size 1: t = 3.587, p = 0.0043
    Size 2: t = 3.034, p = 0.0114
    Size 3: t = 2.474, p = 0.0309
    Size 4: t = 4.618, p = 0.0007
    Size 5: t = 4.464, p = 0.0010
    Size 6: t = 6.334, p = 0.0001
    Size 7: t = 4.956, p = 0.0004
    Size 8: t = 4.585, p = 0.0008

    Comparison: mean_combined_model vs mean_voxelwise_VBM
    Size 0: t = 0.054, p = 0.9576
    Size 1: t = 1.414, p = 0.1849
    Size 2: t = 1.782, p = 0.1023
    Size 3: t = 0.658, p = 0.5242
    Size 4: t = 2.541, p = 0.0274
    Size 5: t = 1.063, p = 0.3106
    Size 6: t = 1.722, p = 0.1131
    Size 7: t = 2.743, p = 0.0191
    Size 8: t = 3.266, p = 0.0075
    
    at max training set size: only ROI model
    Comparison: mean_combined_model vs ROI_SBM
    Size 8: t = 5.420, p = 0.0002
    Comparison: mean_combined_model vs ROI_VBM
    Size 8: t = 2.877, p = 0.0151

    """
    return results



def cohens_kappa(vertexwise_model="ML", train_set_size_idx=8):
    y_predSBMROI, y_predSBMvertexwise = [], []
    y_predVBMROI, y_predVBMvoxelwise = [], []
    combination_nb = 1
    sites = get_predict_sites_list()
    
    for site in sites:
        # get SBM ROI scores
        _, sbm_score_te, _, y_true_te, _, _, metricsSBMROI = get_sbm_roi_scores(site, train_set_size_idx)
        y_predSBMROI.append((sbm_score_te > 0).astype(int))

        # get VBM ROI scores
        _, vbm_score_te, metricsVBMROI = get_vbm_roi_scores(site, train_set_size_idx)
        y_predVBMROI.append((vbm_score_te > 0).astype(int))

        # get SBM vertexwise scores
        if vertexwise_model=="DL":
            _, ypred_vertexwise_sbm_te, metricsSBMvertexwise = get_sbm_vertexwise_scores_deep_learning(site, train_set_size_idx, combination_nb)
            y_predSBMvertexwise.append((ypred_vertexwise_sbm_te > 0).astype(int))

        if vertexwise_model=="ML":
            _, ypred_vertexwise_sbm_te, metricsSBMvertexwise = get_sbm_vertexwise_scores_machine_learning(site, train_set_size_idx, model="L2LR")
            y_predSBMvertexwise.append((ypred_vertexwise_sbm_te > 0).astype(int))

        # get VBM voxelwise scores
        _, ypred_voxelwise_vbm_te, metricsVBMvoxelwise = get_vbm_voxelwise_scores(site, train_set_size_idx, combination_nb)
        y_predVBMvoxelwise.append((ypred_voxelwise_vbm_te > 0).astype(int))


    preds = {
        "SBMROI": np.concatenate(y_predSBMROI, axis=0),
        "SBMvertexwise": np.concatenate(y_predSBMvertexwise, axis=0),
        "VBMROI": np.concatenate(y_predVBMROI, axis=0),
        "VBMvoxelwise": np.concatenate(y_predVBMvoxelwise, axis=0),
    }

    # compute pairwise Cohen’s kappa
    kappa_results = {}
    for (name1, arr1), (name2, arr2) in itertools.combinations(preds.items(), 2):
        kappa = cohen_kappa_score(arr1, arr2)
        kappa_results[(name1, name2)] = kappa

    print("Pairwise Cohen’s kappa between classifiers:")
    for pair, kappa in kappa_results.items():
        print(f"{pair}: {kappa:.3f}")

    """
    CK :  Cohen's Kappa
    CK = 0.5 means they agree moderately.
    CK > 0.8 means they’re almost predicting the same labels.
    CK near 0 means they’re no better than random alignment.

    Pairwise Cohen’s kappa between classifiers: (with L2LR for SBM vertexwise)
    ('SBMROI', 'SBMvertexwise'): 0.406 (vs 0.248 for DL for SBM vertexwise)
    ('SBMROI', 'VBMROI'): 0.292
    ('SBMROI', 'VBMvoxelwise'): 0.230
    ('SBMvertexwise', 'VBMROI'): 0.233 (vs 0.304 for DL for SBM vertexwise)
    ('SBMvertexwise', 'VBMvoxelwise'): 0.240 (vs 0.308 for DL for SBM vertexwise)
    ('VBMROI', 'VBMvoxelwise'): 0.451
    """

def classif_one_site(results_dict, metrics_all_classifiers, site, train_set_size_idx, model_svm_vertexwise_ML=None, \
                         combination_nb=None, onlyROI=False, only_voxel_vertex_wise=False, only_VBM_voxel_SBM_ROI=False,\
                            onlyVBM=False, onlySBM=False, all_features=True, three_features=False, vertexwise_model="DL"):
    if three_features: all_features=False
    # get true labels and participant ids for train and test from SBM ROI function

    # get SBM ROI scores
    sbm_score_tr, sbm_score_te, y_train, y_test, ids_tr, ids_te, metricsSBMROI = get_sbm_roi_scores(site, train_set_size_idx)
    if not only_voxel_vertex_wise and not onlyVBM: 
        metrics_all_classifiers[train_set_size_idx][site]["ROI_SBM"]=metricsSBMROI

    # get VBM ROI scores
    if not only_voxel_vertex_wise and not onlySBM and not only_VBM_voxel_SBM_ROI: 
        vbm_score_tr, vbm_score_te, metricsVBMROI = get_vbm_roi_scores(site, train_set_size_idx)
        metrics_all_classifiers[train_set_size_idx][site]["ROI_VBM"]=metricsVBMROI

    if not onlyROI:
        if not three_features and not only_VBM_voxel_SBM_ROI:
            # get SBM vertexwise scores
            if vertexwise_model=="DL":
                ypred_vertexwise_sbm_tr, ypred_vertexwise_sbm_te, metricsSBMvertexwise = get_sbm_vertexwise_scores_deep_learning(site, train_set_size_idx, combination_nb)
                metrics_all_classifiers[train_set_size_idx][site][f"SBM_vertexwise_comb{combination_nb}"]=metricsSBMvertexwise

            else:
                ypred_vertexwise_sbm_tr, ypred_vertexwise_sbm_te, metricsSBMvertexwise = get_sbm_vertexwise_scores_machine_learning(site, train_set_size_idx, model=model_svm_vertexwise_ML)
                metrics_all_classifiers[train_set_size_idx][site]["SBM_vertexwise"]=metricsSBMvertexwise

        # get VBM voxelwise scores
        ypred_voxelwise_vbm_tr, ypred_voxelwise_vbm_te, metricsVBMvoxelwise = get_vbm_voxelwise_scores(site, train_set_size_idx, combination_nb)
        metrics_all_classifiers[train_set_size_idx][site][f"VBM_voxelwise_comb{combination_nb}"]=metricsVBMvoxelwise
    
    if three_features:
        X_train = np.column_stack((sbm_score_tr, vbm_score_tr, ypred_voxelwise_vbm_tr)) 
        X_test = np.column_stack((sbm_score_te, vbm_score_te, ypred_voxelwise_vbm_te)) 
        str_file_reg_info="three_features"

    if onlyROI:  
        X_train = np.column_stack((sbm_score_tr, vbm_score_tr))
        X_test = np.column_stack((sbm_score_te, vbm_score_te)) 
        str_file_reg_info="onlyROI"

    if only_voxel_vertex_wise: 
        X_train = np.column_stack((ypred_voxelwise_vbm_tr, ypred_vertexwise_sbm_tr)) 
        X_test = np.column_stack((ypred_voxelwise_vbm_te, ypred_vertexwise_sbm_te)) 
        str_file_reg_info="only_voxel_vertex_wise"

    if onlyVBM: 
        X_train = np.column_stack((ypred_voxelwise_vbm_tr, vbm_score_tr)) 
        X_test = np.column_stack((ypred_voxelwise_vbm_te, vbm_score_te)) 
        str_file_reg_info="onlyVBM"

    if onlySBM: 
        X_train = np.column_stack((ypred_vertexwise_sbm_tr, sbm_score_tr)) 
        X_test = np.column_stack((ypred_vertexwise_sbm_te, sbm_score_te)) 
        str_file_reg_info="onlySBM"

    if only_VBM_voxel_SBM_ROI:
        X_train = np.column_stack((ypred_voxelwise_vbm_tr, sbm_score_tr)) 
        X_test = np.column_stack((ypred_voxelwise_vbm_te, sbm_score_te)) 
        str_file_reg_info="only_VBM_voxel_SBM_ROI"


    if all_features: 
        # print("sbm_score_tr",np.shape(sbm_score_tr),"vbm_score_tr",np.shape(vbm_score_tr) )
        # print("ypred_voxelwise_vbm_tr",np.shape(ypred_voxelwise_vbm_tr),"ypred_vertexwise_sbm_tr",np.shape(ypred_vertexwise_sbm_tr))

        # print("sbm_score_te",np.shape(sbm_score_te),"vbm_score_te",np.shape(vbm_score_te) )
        # print("ypred_voxelwise_vbm_te",np.shape(ypred_voxelwise_vbm_te),"ypred_vertexwise_sbm_te",np.shape(ypred_vertexwise_sbm_te))

        X_train = np.column_stack((sbm_score_tr, vbm_score_tr, ypred_voxelwise_vbm_tr, ypred_vertexwise_sbm_tr)) 
        X_test = np.column_stack((sbm_score_te, vbm_score_te, ypred_voxelwise_vbm_te, ypred_vertexwise_sbm_te)) 
        str_file_reg_info="all_features"

    # print("X_train and ytrain shapes : ", X_train.shape, "  ",y_train.shape) 
    # print("X_test and ytest shapes : ",X_test.shape, "  ", y_test.shape) 

    # param_grid = {'C': [0.01, 0.1, 1., 10.], 'penalty': ['l2'],'class_weight':['balanced']}
    # classifier = GridSearchCV(estimator=lm.LogisticRegression(fit_intercept=False), param_grid=param_grid, cv=3)
    classifier = lm.LogisticRegression(C=0.01, class_weight='balanced', fit_intercept=False)

    # Pipeline
    pipe = make_pipeline(
        StandardScaler(),
        classifier
    )

    pipe.fit(X_train, y_train)

    if train_set_size_idx==8 and combination_nb==0:
        dict_regression_info={"site":site,"coefs":pipe.named_steps["logisticregression"].coef_[0],"X_train":X_train, "y_train":y_train, "X_test":X_test, "y_test":y_test}
        save_pkl(dict_regression_info, RESULTS_DIR_COMBINED_MODEL+f"XtrainXtest_and_coefs_combination_model_{site}_{str_file_reg_info}.pkl")

    y_pred = pipe.predict(X_test)

    # best_params = pipe.best_params_
    # print("Best Parameters:", best_params)

    # get classification scores for current classifier
    score_test = get_scores_pipeline(pipe, X_test)
    score_train = get_scores_pipeline(pipe, X_train)

    roc_auc = roc_auc_score(y_test, score_test)
    bacc = balanced_accuracy_score(y_test, y_pred)

    # print("roc auc for site ",site, ": ",roc_auc)

    results_dict[site] = {"roc_auc": roc_auc, "balanced-accuracy":bacc,"score test": score_test,"score train": score_train, \
                                "participant_ids_tr": ids_te, "participant_ids_te":ids_tr, "y_train": y_train, "y_test":y_test}

    if combination_nb: results_dict[site]["combination_nb"]=combination_nb

    return roc_auc, bacc

def run_combined_model(onlyROI=False, only_voxel_vertex_wise=False, onlyVBM=False, onlySBM=False,only_VBM_voxel_SBM_ROI=False, \
                           all_features=False, three_features=False, vertexwise_model="ML", save=False, model_svm_vertexwise_ML="L2LR"):
    """
    runs the combined model using scores of classifiers trained and tested with the ypred_voxelwise_sbm_te features : VBM ROI, VBM voxelwise, SBM ROI
    the corresponding classifiers are an support vector machine with RBF kernel, a 5-DE TL densenet121, and en elastic net, respectively.
    include_voxelwise_vbm (bool) : whether to include voxelwise VBM classifier (5-DE TL model) in the combined model
    N763 (bool) : whether to use classifiers trained on N763 dataset (no data impuation for SBM), or use the whole 861 subjects' data but therefore using 
                    data imputation for SBM ROI (elastic net model), since not all subjects had SBM preprocessing available.
    save (bool) : if True, save the classification results of the combined model
    onlydeep (bool) : use only DL produces scores in the combined model (scores from VBM voxelwise and SBM wholebrain)
    """
    sites = get_predict_sites_list()
    metrics_all_classifiers = {tr_idx:{site: {} for site in sites} for tr_idx in range(9)}
    assert vertexwise_model in ["DL","ML"]
    assert model_svm_vertexwise_ML in [None, "svm", "L2LR"]

    for n in [8]:# in range(9):
        print("training set size index ",n)
        results_dict = {}
        roc_auc_current_train_set_idx, bacc_current_train_set_idx = [], []
        
        for site in sites:
            print(site)
            roc_auc_current_site, bacc_current_site = [], []

            if not (onlyROI or (onlySBM and vertexwise_model=="ML")):
                for comb_idx in tqdm(range(252), desc="5-DeepEnsemble combinations", leave=False):     # 252             
                    roc_auc, bacc = classif_one_site(results_dict, metrics_all_classifiers, site, n, model_svm_vertexwise_ML, \
                            combination_nb=comb_idx, onlyROI=onlyROI, only_voxel_vertex_wise=only_voxel_vertex_wise, only_VBM_voxel_SBM_ROI=only_VBM_voxel_SBM_ROI, \
                            onlyVBM=onlyVBM, onlySBM=onlySBM, all_features=all_features, three_features=three_features, \
                                vertexwise_model=vertexwise_model)
                
                    roc_auc_current_site.append(roc_auc)
                    bacc_current_site.append(bacc)
            else:
                roc_auc, bacc = classif_one_site(results_dict, metrics_all_classifiers, site, n,model_svm_vertexwise_ML, \
                            onlyROI=onlyROI, only_voxel_vertex_wise=only_voxel_vertex_wise,only_VBM_voxel_SBM_ROI=only_VBM_voxel_SBM_ROI, \
                            onlyVBM=onlyVBM, onlySBM=onlySBM, all_features=all_features, three_features=three_features ,\
                                vertexwise_model=vertexwise_model)
                
                roc_auc_current_site.append(roc_auc)
                bacc_current_site.append(bacc)


            print(f"ROC-AUC for site {site} across combinations for train set size index {n}: ",
                round(100*np.mean(roc_auc_current_site),2),"%\nBalanced-Accuracy: ",
                round(100*np.mean(bacc_current_site),2),"%")
            
            roc_auc_current_train_set_idx.append(np.mean(roc_auc_current_site))
            bacc_current_train_set_idx.append(np.mean(bacc_current_site))
            
            metrics_all_classifiers[n][site]["mean_combined_model"]=(
                np.mean(roc_auc_current_site), np.mean(bacc_current_site)) # mean across combinations
            metrics_all_classifiers[n][site]["std_combined_model"]=(
                np.std(roc_auc_current_site), np.std(bacc_current_site)) # std across combinations

            site_dict = metrics_all_classifiers[n][site]
            # if SBM vertexwise combinations exist in the metrics dict, extract them
            comb_keys_SBM = [k for k in site_dict if k.startswith("SBM_vertexwise_comb")]

            if comb_keys_SBM: # skip if the keys aren't there (no SBM vertexwise DL)
                tuples_array = np.array([site_dict[k] for k in comb_keys_SBM])  # shape: (n_combinations, 2)
                metrics_all_classifiers[n][site]["mean_vertexwise_SBM"] = tuple(tuples_array.mean(axis=0))
                metrics_all_classifiers[n][site]["std_vertexwise_SBM"] = tuple(tuples_array.std(axis=0))

            # same thing for VBM voxelwise
            comb_keysVBM = [k for k in site_dict if k.startswith("VBM_voxelwise_comb")]
            if comb_keysVBM: 
                tuples_array = np.array([site_dict[k] for k in comb_keysVBM])  # shape: (n_combinations, 2)
                metrics_all_classifiers[n][site]["mean_voxelwise_VBM"] = tuple(tuples_array.mean(axis=0))
                metrics_all_classifiers[n][site]["std_voxelwise_VBM"] = tuple(tuples_array.std(axis=0))


        print(f"\nMean AUC over all combinations for train set size idx {n}",round(100*np.mean(roc_auc_current_train_set_idx),2),"%")
        print("Mean balanced-accuracy over all combinations ",round(100*np.mean(bacc_current_train_set_idx),2),"%")


    if all_features and vertexwise_model=="DL": filename="combined_model_5detl_vertexwise"
    if all_features and vertexwise_model=="ML": filename=f"combined_model_{model_svm_vertexwise_ML}_vertexwise"
    if onlyROI: filename="combined_model_onlyROI"
    if onlySBM: filename="combined_model_onlySBM"
    if onlyVBM: filename="combined_model_onlyVBM"
    if only_voxel_vertex_wise: filename="combined_model_voxelvertexwise"
    if only_VBM_voxel_SBM_ROI: filename="combined_model_VBM_voxel_SBM_ROI"
    if three_features: filename="combined_model_voxelwiseVBMroiVBMroiSBM"

    filename= f"learning_curves_{filename}"
    print("filename ",filename)

    # plot_learning_curves(filename, scores= metrics_all_classifiers, metric="roc_auc")
    # plot_learning_curves(filename, scores= metrics_all_classifiers, metric="bacc")

    if save: 
        save_pkl(results_dict, RESULTS_DIR_COMBINED_MODEL+f"dict_results_combined_model_N763_{filename}.pkl")
        save_pkl(metrics_all_classifiers, RESULTS_DIR_COMBINED_MODEL+f"dict_metrics_combined_model_N763_{filename}.pkl")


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

    Transfer Learning with 5-Deep Ensemble (roc_auc test set)
        train_idx   roc_auc
    0          0  0.665103
    1          1  0.674698
    2          2  0.687456
    3          3  0.687770
    4          4  0.706867
    5          5  0.724410
    6          6  0.716480
    7          7  0.719118
    8          8  0.733329

    RIDL with 5-DE (roc_auc test set)
        train_idx   roc_auc
    0          0  0.675118
    1          1  0.678292
    2          2  0.703718
    3          3  0.693182
    4          4  0.712632
    5          5  0.717533
    6          6  0.710035
    7          7  0.711741
    8          8  0.744307

    """

    # save dataframe is save is True
    split="train" if train else "test"
    if save: save_pkl(df_summary, RESULTS_DIR_COMBINED_MODEL+f"{split}_{mode}_VBM_763.pkl")
    return df_summary, df_roc_means


def get_5DE_SBM_vertexwise_763(train=False, test=True, verbose=False, save=False, mode="TL"):
    assert train or test and not (train and test),"train or test has to be True, but both cannot be True"
    assert mode in ["TL","RIDL"]

    list_sites=get_predict_sites_list()
    list_sizes_sbm=[75, 150, 200, 300, 400, 450, 500, 600, 700]
    final_results_all_combinations = {tr_idx: {site: {} for site in list_sites} for tr_idx in range(9)}  
    
    for trainset_size in range(9):
        path_dict=ROOT+f"reports/means_{mode}_5DE_ypred_train_and_test_N{trainset_size}_SBM_vertexwise.pkl"
        data=read_pkl(path_dict)
        
        for site in list_sites:
            sbm_vertexwise = read_pkl(ROOT+f"results_classif/classifSBM/svm_N{list_sizes_sbm[trainset_size]}_SBM_vertexwise_N763.pkl")
            ytrue = sbm_vertexwise[site]['y_test'] if test else sbm_vertexwise[site]['y_train']
            
            for idx_comb in range(252):  
                mean_pred = data[idx_comb+1][site]['ypred_tr'] if train else data[idx_comb+1][site]['ypred_te']
                roc_auc = roc_auc_score(ytrue, mean_pred) # get ROC-AUC for 5DE TL 
                # convert probabilities to labels
                y_pred_labels = (mean_pred >= 0.5).astype(int)
                bal_acc = balanced_accuracy_score(ytrue, y_pred_labels) # get Balanced-Accuracy for 5DE TL 
                final_results_all_combinations[trainset_size][site][idx_comb] = {
                            "mean_ypred": mean_pred, 
                            "roc_auc": roc_auc,
                            "balanced_acc": bal_acc,
                            }
    rows = []
    for train_idx, site_dict in final_results_all_combinations.items():
        for site, combos in site_dict.items():
            for comb_idx, comb_info in combos.items():
                rows.append({
                    "train_idx": train_idx,
                    "site": site,
                    "comb_idx": comb_idx,
                    "mean_ypred": comb_info["mean_ypred"],
                    "roc_auc": comb_info["roc_auc"],
                    "balanced_acc": comb_info["balanced_acc"]
                })


    df_summary = pd.DataFrame(rows)
    if verbose: print(df_summary)
    df_roc_means = df_summary.groupby("train_idx")["roc_auc"].mean().reset_index()
    if verbose: print(df_roc_means)
                
    split = "train" if train else "test"
    if save: save_pkl(df_summary, RESULTS_DIR_COMBINED_MODEL+f"{split}_{mode}_5DE_SBM_763.pkl")


# add Cohen's kappa computation here between SBM and VBM test sets predicted labels (VBM from this script, SBM without imputation)
def main():
    # plot_learning_curves(filename="learning_curves_combined_model_L2LR_vertexwise")
    # plot_learning_curves(metric="roc_auc")
    # quit()
    # bar_plot_by_sites_combiner_model()
    # compare_combined_vs_others("bacc")
    # quit()
    # # cohens_kappa()
    # run_combined_model(vertexwise_model="ML", three_features=True, model_svm_vertexwise_ML="L2LR", save=True)
    run_combined_model(only_VBM_voxel_SBM_ROI=True, save=True)
    quit()

    # run_combined_model(vertexwise_model="ML", all_features=True, model_svm_vertexwise_ML="L2LR", save=True)
    # run_combined_model(onlyVBM=True, save=True )
    # run_combined_model(onlyROI=True, save=True)
    # quit()

    # run_combined_model(onlySBM=True, save=True )
    # run_combined_model(only_voxel_vertex_wise=True, save=True )
    # quit()

    get_5DE_VBM_voxelwise_763(train=False, test=True, verbose=True, save=True, mode="TL")
    quit()
    get_5DE_VBM_voxelwise_763(train=True, test=False, verbose=True, save=True, mode="RIDL")
    quit()


    get_5DE_SBM_vertexwise_763(train=False, test=True, verbose=True, save=True, mode="RIDL")
    get_5DE_SBM_vertexwise_763(train=True, test=False, verbose=True, save=True, mode="RIDL")
    


    
if __name__ == "__main__":
    main()


"""
== small test on 25 combinations of 5-DE TL for VBM voxelwise: ==
77.29% roc auc and 68.4% bacc for SVM for vertexwise SBM
77.08% roc auc and 68.38% bacc for L2LR for vertexwise SBM
77.04% roc auc and 70.08% bacc for 5-DE TL for vertexwise SBM
--> not a big difference between the 3 classifiers for vertexwise SBM, so we pick the one that
performs best on SBM vertexwise data only, which is the L2LR


Only VBM
Mean AUC over all combinations for train set size idx 8 75.66 %
Mean balanced-accuracy over all combinations  69.24 %

Only ROI
Mean AUC over all combinations for train set size idx 8 74.91 %
Mean balanced-accuracy over all combinations  67.95 %

Each classifier separately on its own:
ROI_SBM mean roc_auc over sites : 0.693
ROI_VBM mean roc_auc over sites : 0.7339
SBM_vertexwise mean roc_auc over sites : 0.6529
mean_voxelwise_VBM mean roc_auc over sites : 0.7333

ROI_SBM mean bacc over sites : 0.5919
ROI_VBM mean bacc over sites : 0.6879
SBM_vertexwise mean bacc over sites : 0.5867
mean_voxelwise_VBM mean bacc over sites : 0.6738

*bacc = balanced accuracy

"""