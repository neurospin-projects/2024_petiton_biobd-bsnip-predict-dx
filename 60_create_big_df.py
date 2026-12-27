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

METRICS_DICT = ROOT+"reports/VBMvsSBM_voxelvertexwise_metrics_dict_07102025.pkl"


def get_df_classifiers_VBMvsSBM_ROI():
    """ saves classifier metrics for ROI features"""
    df = read_pkl(RESULTS_CLASSIF+'all_classification_results_dataframe.pkl' )
    df = df.rename(columns={"train_size_category": "train_set_size"})
    df = df.rename(columns={"test_balanced_accuracy": "test_BACC"})
    df = df.rename(columns={"test_roc_auc": "test_ROCAUC"})

    df = df[df["dataset"]=="N763"]
    df.reset_index(inplace=True, drop=True)
    df = df.drop(columns=['dataset'])
    df[df["feature_type"]=="vbm_voxelwise"]["atlas"]="Neuromorphometrics"
    df[df["classifier"]=="svm"]["classifier"]="SVM-RBF"

    df["morphometry"] = np.where(df["feature_type"].str.startswith("VBM_"),"VBM",
                                 np.where(df["feature_type"].str.startswith("SBM_"),"SBM",
                                          np.where(df["feature_type"].str.startswith("sbm_"),"SBM",
                                                   np.where(df["feature_type"].str.startswith("vbm_"),"VBM",
                                                    np.nan ))))
    

    df["granularity"] = np.where(df["feature_type"].str.endswith("_ROI"),"ROI",
                                 np.where(df["feature_type"].str.endswith("voxelwise"),"voxel",
                                          np.where(df["feature_type"].str.endswith("vertexwise"),"vertex",
                                                    np.nan )))

    print(df)
    print(set(df.feature_type.to_list()))
    print(set(df.morphometry.to_list()))
    print(set(df.granularity.to_list()))
    print(set(df.columns.to_list()))
    print(set(df.classifier.to_list()))

    return df


def save_voxelwise_vertexwise_classifiers():
    """
    returns df of voxelwise and vertexwise ML and DL (no deep ensemble) classifiers
    """
    sites = get_predict_sites_list()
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

    rows = []
    for i, (clf_name, (vbm_key, sbm_key)) in enumerate(classifiers.items()):
        print(i, "  ",clf_name, vbm_key, sbm_key)
        # VBM
        print(clf_name, " ", vbm_key)
        for n in range(len(X_VALS)):
            for site in sites:
                roc_auc = metrics_dict[site][n][vbm_key][0] #test_ROCAUC
                balanced_accuracy = metrics_dict[site][n][vbm_key][1] #test_BACC
                rows.append({
                    "feature_type" : vbm_key,
                    "classifier" : clf_name,
                    "fold-site" : site,
                    "atlas": np.nan,
                    "test_BACC":balanced_accuracy,
                    "morphometry":"VBM",
                    "granularity":"voxel",
                    "test_ROCAUC":roc_auc,
                    "train_set_size":X_VALS[n]
                })

        # SBM
        print(sbm_key)
        for n in range(len(X_VALS)):
            for site in sites:
                roc_auc = metrics_dict[site][n][sbm_key][0] #test_ROCAUC
                balanced_accuracy = metrics_dict[site][n][sbm_key][1] #test_BACC
                rows.append({
                    "feature_type" : sbm_key,
                    "classifier" : clf_name,
                    "fold-site" : site,
                    "atlas": np.nan,
                    "test_BACC":balanced_accuracy,
                    "morphometry":"SBM",
                    "granularity":"vertex",
                    "test_ROCAUC":roc_auc,
                    "train_set_size":X_VALS[n]
                })

    df = pd.DataFrame(rows)
    print(df)
    print(df.columns.to_list())
    print(set(df.classifier.to_list()))

    return df

def get_scores_deep_ensemble_voxel_vertex():
    """
    returns df with 5-DE TL and 5-DE RI-DL results for all 252 combinations of 5 models per ensemble, PLUS 
    MEAN values acroos all 252 combinations 
    all of this for each site and train set sizes
    """
    sites = get_predict_sites_list()

    rows = []
    for n in range(len(X_VALS)):
        print(n)
        for site in sites:
            print(site)
            mean_auc = {"5-DE TL VBM":[], "5-DE TL SBM":[], "5-DE RI-DL VBM":[], "5-DE RI-DL SBM":[]}
            mean_bacc = {"5-DE TL VBM":[], "5-DE TL SBM":[], "5-DE RI-DL VBM":[], "5-DE RI-DL SBM":[]}
    
            for comb_idx in range(252): # 252
                print(comb_idx)
                # get_vbm_voxelwise_scores can also output the y_pred for train and test sets (pre-activations of labels) 
                _, _, (roc_auc, bacc) = get_vbm_voxelwise_scores(site, n, comb_idx, mode="TL") #5DETL_VBM_voxelwise
                print("voxelwise 5DE TL")
                rows.append({
                        "feature_type" : f"5DETL_VBM_voxelwise_combination{comb_idx}",
                        "classifier" : "5-DE TL",
                        "fold-site" : site,
                        "atlas": np.nan,
                        "test_BACC":bacc,
                        "morphometry":"VBM",
                        "granularity":"voxel",
                        "test_ROCAUC":roc_auc,
                        "train_set_size":X_VALS[n]
                    })
                mean_auc["5-DE TL VBM"].append(roc_auc)
                mean_bacc["5-DE TL VBM"].append(bacc)
                print("vertexwise 5DE TL")

                _, _, (roc_auc, bacc) = get_sbm_vertexwise_scores_deep_learning(site, n, comb_idx, mode="TL") #5DETL_SBM_vertexwise
                rows.append({
                        "feature_type" : f"5DETL_SBM_vertexwise_combination{comb_idx}",
                        "classifier" : "5-DE TL",
                        "fold-site" : site,
                        "atlas": np.nan,
                        "test_BACC":bacc,
                        "morphometry":"SBM",
                        "granularity":"vertex",
                        "test_ROCAUC":roc_auc,
                        "train_set_size":X_VALS[n]
                    })
                mean_auc["5-DE TL SBM"].append(roc_auc)
                mean_bacc["5-DE TL SBM"].append(bacc)

                # RIDL 5-DE
                print("voxelwise 5DE RI-DL")

                _, _, (roc_auc, bacc) = get_vbm_voxelwise_scores(site, n, comb_idx, mode="RIDL") #5DERIDL_VBM_voxelwise
                rows.append({
                        "feature_type" : f"5DERIDL_VBM_voxelwise_combination{comb_idx}",
                        "classifier" : "5-DE RI-DL",
                        "fold-site" : site,
                        "atlas": np.nan,
                        "test_BACC":bacc,
                        "morphometry":"VBM",
                        "granularity":"voxel",
                        "test_ROCAUC":roc_auc,
                        "train_set_size":X_VALS[n]
                    })
                mean_auc["5-DE RI-DL VBM"].append(roc_auc)
                mean_bacc["5-DE RI-DL VBM"].append(bacc)

                print("vertexwise 5DE RI-DL")

                _, _, (roc_auc, bacc) = get_sbm_vertexwise_scores_deep_learning(site, n, comb_idx, mode="RIDL") #5DERIDL_SBM_vertexwise
                rows.append({
                        "feature_type" : f"5DERIDL_SBM_vertexwise_combination{comb_idx}",
                        "classifier" : "5-DE RI-DL",
                        "fold-site" : site,
                        "atlas": np.nan,
                        "test_BACC":bacc,
                        "morphometry":"SBM",
                        "granularity":"vertex",
                        "test_ROCAUC":roc_auc,
                        "train_set_size":X_VALS[n]
                    })
                mean_auc["5-DE RI-DL SBM"].append(roc_auc)
                mean_bacc["5-DE RI-DL SBM"].append(bacc)
                
            print("computing means...")

            rows.append({
                "feature_type": "5DETL_VBM_voxelwise_MEAN",
                "classifier": "5-DE TL",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": np.mean(mean_bacc["5-DE TL VBM"]),
                "morphometry": "VBM",
                "granularity": "voxel",
                "test_ROCAUC": np.mean(mean_auc["5-DE TL VBM"]),
                "train_set_size": X_VALS[n]
            })

            rows.append({
                "feature_type": "5DETL_SBM_vertexwise_MEAN",
                "classifier": "5-DE TL",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": np.mean(mean_bacc["5-DE TL SBM"]),
                "morphometry": "SBM",
                "granularity": "vertex",
                "test_ROCAUC": np.mean(mean_auc["5-DE TL SBM"]),
                "train_set_size": X_VALS[n]
            })

            rows.append({
                "feature_type": "5DERIDL_VBM_voxelwise_MEAN",
                "classifier": "5-DE RI-DL",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": np.mean(mean_bacc["5-DE RI-DL VBM"]),
                "morphometry": "VBM",
                "granularity": "voxel",
                "test_ROCAUC": np.mean(mean_auc["5-DE RI-DL VBM"]),
                "train_set_size": X_VALS[n]
            })

            rows.append({
                "feature_type": "5DERIDL_SBM_vertexwise_MEAN",
                "classifier": "5-DE RI-DL",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": np.mean(mean_bacc["5-DE RI-DL SBM"]),
                "morphometry": "SBM",
                "granularity": "vertex",
                "test_ROCAUC": np.mean(mean_auc["5-DE RI-DL SBM"]),
                "train_set_size": X_VALS[n]
            })

    df = pd.DataFrame(rows)
    print(df)
    return df

def get_combiner_df():
    scores = read_pkl(RESULTS_DIR_COMBINED_MODEL+f"dict_metrics_combined_model_N763_learning_curves_combined_model_L2LR_vertexwise.pkl")
    print(scores.keys())
    print(scores[8].keys())
    # print(scores[8]["Baltimore"].keys())
    list_sites = get_predict_sites_list()
    rows=[]
    for n in list(np.arange(9)):
        for site in list_sites:
            rows.append({
                "feature_type": "combiner_model_mean_over_combinations",
                "classifier": "Combiner",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": scores[n][site]["mean_combined_model"][1],
                "morphometry": "combined",
                "granularity": "combined",
                "test_ROCAUC": scores[n][site]["mean_combined_model"][0],
                "train_set_size": X_VALS[n]
            })
            rows.append({
                "feature_type": "combiner_model_std_over_combinations",
                "classifier": "Combiner",
                "fold-site": site,
                "atlas": np.nan,
                "test_BACC": scores[n][site]["std_combined_model"][1],
                "morphometry": "combined",
                "granularity": "combined",
                "test_ROCAUC": scores[n][site]["std_combined_model"][0],
                "train_set_size": X_VALS[n]
            })

    df_combiner = pd.DataFrame(rows)
    return df_combiner


def get_df_10_runs_for_each_DL_model():
    list_sites = get_predict_sites_list()
    rows=[]
    for n in tqdm(np.arange(9)):
        print(n)
        for site in list_sites:
            print(site, " n ",n)
            # TL 
            dfTLVBM, (roc_auc, bacc) = get_VBM_voxelwise_763(site, n, mode="TL")
            # print(dfTLVBM.columns.to_list())
            # print(set(dfTLVBM.run.to_list()))

            dfTLSBM, (roc_auc, bacc) = get_SBM_vertexwise_763(site, n, mode="TL")
            # print(dfTLSBM.columns.to_list())
            # print(set(dfTLSBM.run_nb.to_list()))

            dfRIDLVBM, (roc_auc, bacc) = get_VBM_voxelwise_763(site, n, mode="RIDL")
            # print(dfRIDLVBM.columns.to_list())
            # print(set(dfRIDLVBM.run.to_list()))

            dfRIDLSBM, (roc_auc, bacc) = get_SBM_vertexwise_763(site, n, mode="RIDL")
            # print(dfRIDLSBM.columns.to_list())
            # print(set(dfRIDLSBM.run_nb.to_list()))

            for run in list(np.arange(10)):
                # print("run ", run)
                df_TL_VBM_current_config = dfTLVBM[(dfTLVBM["run"]==run) & (dfTLVBM["site"]==site) & (dfTLVBM["train_idx"]==n)]
                rows.append({
                    "feature_type": f"TL_VBM_run_{run}",
                    "classifier": f"TL_run{run}",
                    "fold": site,
                    "atlas": np.nan,
                    "test_BACC": df_TL_VBM_current_config["balanced_accuracy"].iloc[0],
                    "morphometry": "VBM",
                    "granularity": "voxel",
                    "test_ROCAUC": df_TL_VBM_current_config["roc_auc"].iloc[0],
                    "train_set_size": X_VALS[n]
                })
                # print(df_TL_VBM_current_config["roc_auc"].iloc[0], df_TL_VBM_current_config["balanced_accuracy"].iloc[0])

                df_TL_SBM_current_config = dfTLSBM[(dfTLSBM["run_nb"]==run+1) & (dfTLSBM["site"]==site) & (dfTLSBM["trainset_size"]==n)]
                rows.append({
                    "feature_type": f"TL_SBM_run_{run}",
                    "classifier": f"TL_run{run}",
                    "fold": site,
                    "atlas": np.nan,
                    "test_BACC": df_TL_SBM_current_config["bacc_te"].iloc[0],
                    "morphometry": "SBM",
                    "granularity": "vertex",
                    "test_ROCAUC": df_TL_SBM_current_config["roc_auc_te"].iloc[0],
                    "train_set_size": X_VALS[n]
                })
                # print(df_TL_SBM_current_config["roc_auc_te"].iloc[0], df_TL_SBM_current_config["bacc_te"].iloc[0])

                df_RIDL_VBM_current_config = dfRIDLVBM[(dfRIDLVBM["run"]==run) & (dfRIDLVBM["site"]==site) & (dfRIDLVBM["train_idx"]==n)]
                rows.append({
                    "feature_type": f"RI-DL_VBM_run_{run}",
                    "classifier": f"RI-DL_run{run}",
                    "fold": site,
                    "atlas": np.nan,
                    "test_BACC": df_RIDL_VBM_current_config["balanced_accuracy"].iloc[0],
                    "morphometry": "VBM",
                    "granularity": "voxel",
                    "test_ROCAUC": df_RIDL_VBM_current_config["roc_auc"].iloc[0],
                    "train_set_size": X_VALS[n]
                })
                # print(df_RIDL_VBM_current_config["roc_auc"].iloc[0], df_RIDL_VBM_current_config["balanced_accuracy"].iloc[0])

                df_RIDL_SBM_current_config = dfRIDLSBM[(dfRIDLSBM["run_nb"]==run+1) & (dfRIDLSBM["site"]==site) & (dfRIDLSBM["trainset_size"]==n)]
                rows.append({
                    "feature_type": f"RI-DL_SBM_run_{run}",
                    "classifier": f"RI-DL_run{run}",
                    "fold": site,
                    "atlas": np.nan,
                    "test_BACC": df_RIDL_SBM_current_config["bacc_te"].iloc[0],
                    "morphometry": "SBM",
                    "granularity": "vertex",
                    "test_ROCAUC": df_RIDL_SBM_current_config["roc_auc_te"].iloc[0],
                    "train_set_size": X_VALS[n]
                })
                # print(df_RIDL_SBM_current_config["roc_auc_te"].iloc[0], df_RIDL_SBM_current_config["bacc_te"].iloc[0])

    df_all_runs_DL = pd.DataFrame(rows)
    return df_all_runs_DL

def get_normative_modeling_as_feature_extraction_df():
    zscores_res = pd.read_csv(ROOT+"results_classif/zscores_classification_results_dataframe.csv")
    # print(zscores_res)
    # print(zscores_res.columns.to_list())
    # print(zscores_res["classifier"].unique())
    # print(zscores_res["feature_type"].unique())
    # print(zscores_res["atlas"].unique())
    # print(zscores_res["dataset"].unique())
    # print(zscores_res["train_size_category"].unique())
    list_sites = get_predict_sites_list()
    rows=[]
    for n in tqdm(np.arange(9)):
        for site in list_sites:
            for classifier in ['L2LR', 'EN', 'svm' ,'MLP', 'xgboost']:
                # VBM
                zscores_res_current_config_VBM = zscores_res[(zscores_res["fold-site"]==site)
                                                & (zscores_res["train_size_category"]==X_VALS[n]) 
                                                & (zscores_res["dataset"]=="N763")
                                                & (zscores_res["atlas"]=="Neuromorphometrics")
                                                & (zscores_res["feature_type"]=="zscores_VBM_ROI")
                                                & (zscores_res["classifier"]==classifier)
                                                ]
                # add if pour svm to SVM-RBF
                rows.append({
                    "feature_type": "NM_ROI_VBM",
                    "classifier": classifier,
                    "fold-site": site,
                    "atlas": "Neuromorphometrics",
                    "test_BACC": zscores_res_current_config_VBM["test_balanced_accuracy"].iloc[0],
                    "morphometry": "VBM",
                    "granularity": "ROI",
                    "test_ROCAUC": zscores_res_current_config_VBM["test_roc_auc"].iloc[0],
                    "train_set_size": X_VALS[n],
                    "NormativeModeling_preprocessing":"yes"
                    })
                
                # SBM
                zscores_res_current_config_SBM = zscores_res[(zscores_res["fold-site"]==site)
                                                & (zscores_res["train_size_category"]==X_VALS[n]) 
                                                & (zscores_res["dataset"]=="N763")
                                                & (zscores_res["atlas"]=="Destrieux")
                                                & (zscores_res["feature_type"]=="zscores_SBM_ROI")
                                                & (zscores_res["classifier"]==classifier)
                                                ]

                rows.append({
                    "feature_type": "NM_ROI_SBM",
                    "classifier": classifier,
                    "fold-site": site,
                    "atlas": "Destrieux",
                    "test_BACC": zscores_res_current_config_SBM["test_balanced_accuracy"].iloc[0],
                    "morphometry": "SBM",
                    "granularity": "ROI",
                    "test_ROCAUC": zscores_res_current_config_SBM["test_roc_auc"].iloc[0],
                    "train_set_size": X_VALS[n],
                    "NormativeModeling_preprocessing":"yes"
                    })
                
    df_normative_modeling = pd.DataFrame(rows)
    df_normative_modeling["classifier"] = df_normative_modeling["classifier"].replace("svm", "SVM-RBF")

    return df_normative_modeling

def change_atlas_names_SBM_ROI(df):
    df.loc[df["feature_type"] == "SBM_ROI_no_subcortical", "granularity"] = "ROI"
    df.loc[df["feature_type"] == "SBM_ROI_7subROI", "granularity"] = "ROI"

    df.loc[df["feature_type"] == "SBM_ROI_no_subcortical", "atlas"] = df[df["feature_type"] == "SBM_ROI_no_subcortical"]["atlas"].iloc[0]+ "_no_subcortical_regions"
    df.loc[df["feature_type"] == "SBM_ROI_7subROI", "atlas"] = df[df["feature_type"] == "SBM_ROI_7subROI"]["atlas"].iloc[0]+ "_7subcortical_regions"

    print(df[(df["morphometry"]=="SBM") & (df["granularity"]=="ROI")]["atlas"].unique())
    df = df.rename(columns={"fold-site": "fold"}) # also, change fold-site column name to "fold" only
    
def get_df_desikan_subcortical_special_cases():
    """get performance metrics for SBM ROI without any subcortical ROI and 
    with only 7 subcortical ROI (what is done in Nunes et al 2020 (ENIGMA ML study)"""
    list_sites = get_predict_sites_list()
    rows=[]
    for subcortical in ["7subROI", "no_subcortical"]:
        for n in tqdm(np.arange(9)):
            for site in list_sites:
                for classifier in ['L2LR', 'EN', 'svm' ,'MLP', 'xgboost']:
                    folder = "with7subcorticalROI" if subcortical == "7subROI" else "no_subcortical"
                    path = ROOT+f"results_classif/classifSBM/{folder}/{classifier}_N{X_VALS[n]}_Desikan_SBM_ROI_{subcortical}_N763.pkl"
                    res = read_pkl(path)
                    roc_auc = res[site]["roc_auc"]
                    bacc = res[site]["balanced-accuracy"]
                    if subcortical == "7subROI": atlas_name = "Desikan_7subcortical_regions"
                    if subcortical == "no_subcortical": atlas_name = "Desikan_no_subcortical_regions"
                    rows.append({
                        "feature_type": f"ROI_SBM_{subcortical}",
                        "classifier": classifier,
                        "fold": site,
                        "atlas": atlas_name,
                        "test_BACC": bacc,
                        "morphometry": "SBM",
                        "granularity": "ROI",
                        "test_ROCAUC": roc_auc,
                        "train_set_size": X_VALS[n],
                        "NormativeModeling_preprocessing":"no"
                        })

    df_desikan_subcortical_special_cases = pd.DataFrame(rows)
    df_desikan_subcortical_special_cases["classifier"] = df_desikan_subcortical_special_cases["classifier"].replace("svm", "SVM-RBF")

    print(df_desikan_subcortical_special_cases)
    return df_desikan_subcortical_special_cases

def change_names_classifiers(df):
    df.loc[
        df["feature_type"] == "combiner_model_mean_over_combinations", 
        "classifier"
    ] = "Combiner_MEAN_over_combinations"

    df.loc[
        df["feature_type"] == "combiner_model_std_over_combinations", 
        "classifier"
    ] = "Combiner_STD_over_combinations"


    df.loc[
        df["feature_type"] == "5DERIDL_VBM_voxelwise_MEAN", 
        "classifier"
    ] = "5-DE RI-DL MEAN"

    df.loc[
        df["feature_type"] == "5DERIDL_SBM_vertexwise_MEAN", 
        "classifier"
    ] = "5-DE RI-DL MEAN"

    df.loc[
        df["feature_type"] == "5DETL_SBM_vertexwise_MEAN", 
        "classifier"
    ] = "5-DE TL MEAN"

    df.loc[
        df["feature_type"] == "5DETL_VBM_voxelwise_MEAN", 
        "classifier"
    ] = "5-DE TL MEAN"

    for i in np.arange(252):
        feature_name = f"5DERIDL_VBM_voxelwise_combination{i}"
        classifier_name = f"5-DE RI-DL combination{i}"
        df.loc[df["feature_type"] == feature_name, "classifier"] = classifier_name
        feature_name = f"5DERIDL_SBM_vertexwise_combination{i}"
        df.loc[df["feature_type"] == feature_name, "classifier"] = classifier_name

        feature_name = f"5DETL_VBM_voxelwise_combination{i}"
        classifier_name = f"5-DE TL combination{i}"
        df.loc[df["feature_type"] == feature_name, "classifier"] = classifier_name
        feature_name = f"5DETL_SBM_vertexwise_combination{i}"
        df.loc[df["feature_type"] == feature_name, "classifier"] = classifier_name

def create_main_dataframe(save=False):
    dfvoxelvertex = save_voxelwise_vertexwise_classifiers()
    dfROI = get_df_classifiers_VBMvsSBM_ROI()
    df5DE = get_scores_deep_ensemble_voxel_vertex()
    df_combiner = get_combiner_df()
    df_all = pd.concat([dfROI,dfvoxelvertex, df5DE, df_combiner], axis=0, ignore_index=True)
    df_all["NormativeModeling_preprocessing"]="no"
    df_normative_modeling = get_normative_modeling_as_feature_extraction_df()
    df_all = pd.concat([df_all,df_normative_modeling], axis=0, ignore_index=True)
    change_atlas_names_SBM_ROI(df_all)
    df_desikan_subcortical_special_cases = get_df_desikan_subcortical_special_cases()
    df_all = pd.concat([df_all, df_desikan_subcortical_special_cases], axis=0, ignore_index=True)
    change_names_classifiers(df_all)
    df_all.loc[df_all["classifier"] == "TL", "classifier"] = "TL MEAN"
    df_all.loc[df_all["classifier"] == "RI-DL", "classifier"] = "RI-DL MEAN"
    df_all_runs_DL = get_df_10_runs_for_each_DL_model() # or saved in pd.read_csv(ROOT+"df_all_03_02_2026.csv")
    df_all = pd.concat([df_all,df_all_runs_DL], axis=0, ignore_index=True)
    df_all["classifier"] = df_all["classifier"].replace("svm", "SVM-RBF")

    if save:
        df_all.to_csv(ROOT+"df_all_03_02_2026.csv",index=False)
        df_all.to_excel(ROOT+"df_all_03_02_2026.xlsx", index=False)
        print("dataframe saved to excel and csv under name df_all_03_02_2026 at ",ROOT, " path")

def main():
    # create_main_dataframe()
    df_all = pd.read_csv(ROOT+"df_all_03_02_2026.csv")
    # df columns 
    # ['train_set_size', 'test_ROCAUC', 'test_BACC', 'fold', 'classifier', 
    # 'feature_type', 'atlas', 'morphometry', 'granularity', 'NormativeModeling_preprocessing']



if __name__ == '__main__':
    main()