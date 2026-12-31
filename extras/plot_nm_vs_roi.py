"""
Extra analyses (not in the paper), kept for reviewer responses: classification performance with
normative-modeling z-scores vs raw ROI features.
  - plot_learning_curves: learning curves, ROI vs z-score features, 5 classifiers (VBM or SBM)
  - plot_roi_vs_nm_comparison: EN only, VBM and SBM on the same figure
  - ttests_comparisons_zscores_ROI: per-classifier paired t-tests (z-scores vs ROI) at one training set size

Inputs:    results_classif/zscores_classification_results_dataframe.csv (05_evaluate_zscores_with_BIOBD_BSNIP_NM.py),
           results_classif/all_classification_results_dataframe.pkl (save_df_results_and_plot_learning_curves.py)
Run after: 05_evaluate_zscores_with_BIOBD_BSNIP_NM.py
"""

import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import ttest_1samp
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # parent folder, to find utils.py
from save_df_results_and_plot_learning_curves import get_list_mean_and_std, plot_line
from utils import save_pkl, read_pkl

ROOT= "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
PATH_ALL_CLASSIF_DF = ROOT+"results_classif/all_classification_results_dataframe.pkl"
PATH_ZSCORES_CLASSIF_DF = ROOT+"results_classif/zscores_classification_results_dataframe.csv"


def plot_line_diff_color_for_VBM_SBM(means, N_values, color_dict, classifier, label_dict, diffauc, \
                                     cpt, linestyle_="solid", alpha=1,morphometry="VBM"):
    """
        plot line for one classifier for learning curve plot
    """
    if cpt==0 and cpt!=10 : 
        sns.lineplot(x=N_values, y=means, linewidth=5,\
                               label=morphometry+" ($\Delta$ = "+str(round(diffauc,2))+")", \
                                color= color_dict[morphometry],linestyle=linestyle_, alpha=alpha) 
    elif cpt ==10:
        sns.lineplot(x=N_values, y=means, linewidth=5, label=label_dict[classifier]+" (AUC = "+str(round(diffauc,2))+")", \
                     color= color_dict[morphometry],linestyle=linestyle_, alpha=alpha)
    else : 
        sns.lineplot(x=N_values, y=means, linewidth=5,  color= color_dict[morphometry],linestyle=linestyle_,alpha=alpha)
    
def plot_roi_vs_nm_comparison(metric="roc_auc", N763=True):
    """
    Simple plot comparing ROI vs NM features for SBM (EN) and VBM (EN) classifiers
    """
    N_values = [75, 150, 200, 300, 400, 450, 500, 600, 700] if N763 else [100,175,250,350,400,500,600,700,800]
    dataset = "N763" if N763 else "N861"
    
    results_zscores = pd.read_csv(PATH_ZSCORES_CLASSIF_DF)
    results_all = read_pkl(PATH_ALL_CLASSIF_DF)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    color_palette = sns.color_palette("colorblind")

    color_dict={
        "VBM" : color_palette[2],
        "SBM" : color_palette[3],
    }

    label_dict={
        "EN" : "EN",
        "svm" : "SVM-RBF",
    }

    # Plot SBM with EN classifier
    sbm_roi, _, sbmaucROI = get_list_mean_and_std(results_all, "EN", "SBM_ROI", "Destrieux", metric, dataset)
    sbm_nm, _, sbm_auczscores= get_list_mean_and_std(results_zscores, "EN", "zscores_SBM_ROI", "Destrieux", metric, dataset)
    diffauc_sbm = sbmaucROI-sbm_auczscores
    plot_line_diff_color_for_VBM_SBM(sbm_roi, N_values, color_dict, "EN", label_dict, diffauc_sbm, cpt=0, linestyle_="solid",alpha=1,morphometry="SBM")
    plot_line_diff_color_for_VBM_SBM(sbm_nm, N_values, color_dict, "EN", label_dict, 0, cpt=1, linestyle_="dashed",alpha=1,\
                                     morphometry="SBM")
    
    # Plot VBM with SVM classifier
    vbm_roi, _, vbmaucROI = get_list_mean_and_std(results_all, "EN", "VBM_ROI", "Neuromorphometrics", metric, dataset)
    vbm_nm, _, vbm_auczscores = get_list_mean_and_std(results_zscores, "EN", "zscores_VBM_ROI", "Neuromorphometrics", metric, dataset)
    diffauc_vbm = vbmaucROI-vbm_auczscores
    plot_line_diff_color_for_VBM_SBM(vbm_roi, N_values, color_dict, "EN", label_dict, diffauc_vbm, cpt=0, linestyle_="solid",alpha=1, morphometry="VBM")
    plot_line_diff_color_for_VBM_SBM(vbm_nm, N_values, color_dict, "EN", label_dict, 0, cpt=1, linestyle_="dashed",alpha=1,\
                                     morphometry="VBM")

    print("SBM ROI ROC AUCs:",sbm_roi)
    print("SBM NM ROC AUCs:",sbm_nm)
    print("\nVBM ROI ROC AUCs:",vbm_roi)
    print("VBM NM ROC AUCs:",vbm_nm)
    
    ax.set_xlabel("training dataset size", fontsize=25)
    ax.set_ylabel(f"Mean {metric.upper().replace('_', '-')} over LOSO test sites", fontsize=25)
    ax.set_title("Normative Modeling ROI vs. raw ROI - classification performance", fontsize=30)
    ax.legend()
    ax.grid(True)
    ax = plt.gca()
    legend1 = ax.legend(loc="upper left", bbox_to_anchor=(0, 1), fontsize=20)

    # adding the legend for dashed vs straigt lines for zscores vs ROI
    line = Line2D([0], [0], color='grey', linestyle='dashed')
    line.set_linewidth(4) # choose width of grey line in legend
    line_gray = Line2D([0], [0], color='grey', label='Regular Gray Line')
    line_gray.set_linewidth(4)

    list_legend = [
        f"raw-ROI AUC : VBM ({vbmaucROI:>5.2f}), SBM ({sbmaucROI:>5.2f})",
        f"NM-ROI AUC : VBM ({vbm_auczscores:>5.2f}), SBM ({sbm_auczscores:>5.2f})"
    ]

    legend2 = ax.legend([line_gray, line], list_legend, loc="upper left", bbox_to_anchor=(0, 0.15), fontsize=20)
    ax.add_artist(legend1)
    ax.add_artist(legend2)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.tight_layout()
    plt.show()

def plot_learning_curves(metric="roc_auc", N763=True, SBM=False, VBM=False, include_subcorticalROI=True, \
                         seven_subcortical_Nunes_replicate=False, atlas_SBM="Destrieux"):
    
    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"], "SBM atlas has to be either Desikan or Destrieux"
    assert metric in  ["roc_auc","balanced_accuracy"]

    if N763: 
        N_values = [75, 150, 200, 300, 400, 450, 500, 600, 700]
        str_N763="_N763"
        dataset="N763"
    else: 
        N_values = [100,175,250,350,400,500,600,700,800]
        str_N763="_N861"
        dataset="N861"

    results_zscores = pd.read_csv(PATH_ZSCORES_CLASSIF_DF)
    print(results_zscores)
    results_all = read_pkl(PATH_ALL_CLASSIF_DF)
    print(results_all)

    fig, ax1 = plt.subplots()
    deep_palette = sns.color_palette("deep")
    cpt = 0

    color_dict={
        "EN" : deep_palette[1],
        "xgboost" : deep_palette[2],
        "L2LR" : deep_palette[3],
        "svm" : deep_palette[4],
        "MLP":"#8B4513",
    }

    label_dict={
        "EN" : "EN",
        "xgboost" : "Gradient Boosting",
        "L2LR" : "L2LR",
        "svm" : "SVM-RBF",
        "MLP":"MLP",
    }

    dict_area_under_curve = {"L2LR":{},"EN":{}, "svm":{} ,"MLP":{},"xgboost":{}}

    if SBM:
        list_features = ["SBM_ROI","zscores_SBM_ROI"]
        if not include_subcorticalROI: list_features = ["SBM_ROI_no_subcortical","zscores_SBM_ROI"]
        if seven_subcortical_Nunes_replicate: list_features = ["SBM_ROI_7subROI","zscores_SBM_ROI"]
        preproc="_SBM_"+atlas_SBM
        atlas=atlas_SBM
    if VBM : 
        list_features = ["VBM_ROI","zscores_VBM_ROI"]
        preproc = "_VBM_Neuromorphometrics"
        atlas="Neuromorphometrics"


    for classifier_ in ["L2LR","EN", "svm" ,"MLP","xgboost"] :
        print(classifier_)
        cpt = 0
        diffauc = 0
        for plot_feature in list_features: 
            # set transparency higher for all classifiers except the best-performing one for current feature type
            if VBM:
                if classifier_=="svm": alpha =1
                else:  alpha = 0.3
            if SBM:
                if classifier_=="EN": alpha=1
                else: alpha = 0.3

            if "zscores" not in plot_feature: 
                meansROI, stds, aucROI = get_list_mean_and_std(results_all, classifier_, plot_feature, atlas, metric, dataset = dataset) 
                dict_area_under_curve[classifier_][plot_feature]=aucROI
                plot_line(meansROI, N_values, color_dict, classifier_, label_dict, diffauc, cpt, linestyle_="solid",alpha=alpha)
                print("ROI :",meansROI, "\n",stds,"\n",aucROI)
                means = meansROI

                
            if "zscores" in plot_feature:
                means_zscores, stds, auczscores = get_list_mean_and_std(results_zscores, classifier_, plot_feature, atlas, metric, dataset = dataset) 
                dict_area_under_curve[classifier_][plot_feature]=auczscores
                diffauc = aucROI-auczscores  
                plot_line(means_zscores, N_values, color_dict, classifier_, label_dict, diffauc, cpt, linestyle_="dashed",alpha=alpha) 
                print("zscores :",means_zscores, "\n",stds,"\n",auczscores)
                means = means_zscores

            cpt+=1

        differences=np.array(meansROI)-np.array(means_zscores)
        t_stat, p_value = ttest_1samp(differences, popmean=0)
        print("classifier : ",classifier_)
        print(f"T-statistic: {t_stat}")
        print(f"P-value: {p_value}")

        print(classifier_,"  ",plot_feature, " mean ",round(100*means[len(means)-1],3), "std ",round(100*stds[len(stds)-1],3))
        means = np.array(means)
        stds= np.array(stds)
        ax1 = plt.gca()

    ax1.set_xlabel("training dataset size", fontsize=25)
    if metric=="roc_auc": ax1.set_ylabel("Mean ROC-AUC over LOSO test sites", fontsize=25)
    if metric=="bacc": ax1.set_ylabel("Mean Balanced-Accuracy over LOSO test sites", fontsize=25)

    legend1 = ax1.legend(loc="upper left", bbox_to_anchor=(0, 1), fontsize=20)

    if VBM : ax1.set_title("VBM ROI vs NM & VBM ROI classification performance", fontsize=30)
    if SBM : ax1.set_title("SBM ROI vs NM & SBM ROI classification performance", fontsize=30)

   # adding the legend for dashed vs straigt lines for zscores vs ROI
    line = Line2D([0], [0], color='grey', linestyle='dashed')
    line.set_linewidth(4) # choose width of grey line in legend
    line_gray = Line2D([0], [0], color='grey', label='Regular Gray Line')
    line_gray.set_linewidth(4)

    print("dict_area_under_curve ",dict_area_under_curve)
    plotfeature1, plotfeature2 = list_features[0], list_features[1]

    if all(len(v) != 0 for v in dict_area_under_curve.values()):
        str_1 = ", AUC : L2LR ("+str(round(dict_area_under_curve['L2LR'][plotfeature1],2))+"), EN ("+str(round(dict_area_under_curve['EN'][plotfeature1],2))+\
            "), svm ("+str(round(dict_area_under_curve['svm'][plotfeature1],2))+"), MLP ("+str(round(dict_area_under_curve['MLP'][plotfeature1],2))+\
                "), GB ("+ str(round(dict_area_under_curve['xgboost'][plotfeature1],2))+")"
        print(str_1)
        str_2 = ", AUC : L2LR ("+str(round(dict_area_under_curve['L2LR'][plotfeature2],2))+"), EN ("+str(round(dict_area_under_curve['EN'][plotfeature2],2))+\
            "), svm ("+str(round(dict_area_under_curve['svm'][plotfeature2],2))+"), MLP ("+str(round(dict_area_under_curve['MLP'][plotfeature2],2))+\
                "), GB ("+ str(round(dict_area_under_curve['xgboost'][plotfeature2],2))+")"
        print(str_2)
    if VBM:
        legend2 = ax1.legend([line_gray, line],  ['VBM'+str_1,'NM VBM'+str_2],loc="upper left", bbox_to_anchor=(0, 0.15), fontsize=20)
    if SBM:
        legend2 = ax1.legend([line_gray, line],  ['SBM'+str_1,'NM SBM'+str_2],loc="upper left", bbox_to_anchor=(0, 0.15), fontsize=20)

    ax1.add_artist(legend1)
    ax1.add_artist(legend2)
    
    print(dict_area_under_curve)
    path_dictdiff = os.getcwd()+"/NormativeModeling/results_classif/differences_AUC_zscores"+preproc+"_"+metric+str_N763+".pkl"
    path_dict_aucs =  os.getcwd()+"/NormativeModeling/results_classif/AUC_zscores"+preproc+"_"+metric+str_N763+".pkl"

    if all(len(v) != 0 for v in dict_area_under_curve.values()):
        diff = {}
        for classif in ["L2LR","EN", "svm" ,"MLP","xgboost"]:
            diff[classif]=dict_area_under_curve[classif][plotfeature1]-dict_area_under_curve[classif][plotfeature2]
        print(diff)

        save_pkl(diff,path_dictdiff)
        save_pkl(dict_area_under_curve,path_dict_aucs)
        
    ax1.grid(True)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    # if saveplot : plt.savefig(os.getcwd()+'/learning_curve_'+feature+'_'+metric+'.svg', format='svg')
    plt.show()

def ttests_comparisons_zscores_ROI(metric="roc_auc", N763=True, SBM=False, VBM=False, include_subcorticalROI=True, \
                         seven_subcortical_Nunes_replicate=False, atlas_SBM="Destrieux", training_set_size=700):
    """
    Compare performances of classifiers when z-scores or ROI are used as features 
    we do the test with H0 being  zscore performance - ROI performance = 0

    in the paper, we used training_set_size = Nmax (700 for N763)
    
    """
    if not N763: assert training_set_size in [100,175,250,350,400,500,600,700,800]
    else: assert training_set_size in [75, 150, 200, 300, 400, 450, 500, 600, 700]
    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"], "SBM atlas has to be either Desikan or Destrieux"
    assert metric in  ["roc_auc","balanced_accuracy"]

    if N763: dataset="N763"
    else: dataset="N861"
    if VBM : 
        feature_type = "VBM_ROI"
        atlas = "Neuromorphometrics"
    if SBM : 
        feature_type = "SBM_ROI"
        atlas=atlas_SBM

    results_zscores = pd.read_csv(PATH_ZSCORES_CLASSIF_DF)
    results_all = read_pkl(PATH_ALL_CLASSIF_DF)

    for classifier in  ["L2LR", "EN","svm","MLP","xgboost"]:
        print("classifier : ",classifier)
        dfROI = results_all[(results_all['classifier'] == classifier) & (results_all['feature_type'] == feature_type) \
                            & (results_all['atlas'] == atlas) & (results_all['train_size_category'] == training_set_size) \
                                & (results_all['dataset'] == dataset)]
        
        dfROI_zscores = results_zscores[(results_zscores['classifier'] == classifier) & (results_zscores['feature_type'] == "zscores_"+feature_type) \
                                        & (results_zscores['atlas'] == atlas) & (results_zscores['train_size_category'] == training_set_size) \
                                            & (results_zscores['dataset'] == dataset)]

        metric_by_siteROI = dfROI["test_"+metric].values
        metric_by_siteROIzscores = dfROI_zscores["test_"+metric].values

        print("mean vbm ",np.mean(metric_by_siteROI))
        print("mean vbm zscores ", np.mean(metric_by_siteROIzscores))
        differences = np.array(metric_by_siteROIzscores) - np.array(metric_by_siteROI)
        print("mean differences (mean over LOSO-CV folds/sites) : ",np.mean(differences),"\ndifferences: ",differences)
        t_stat, p_value = ttest_1samp(differences, popmean=0)
        print(f"T-statistic: {t_stat}")
        print(f"P-value: {p_value}")
        if p_value<=0.05 and p_value>0.01: print("*")
        if p_value<=0.01 and p_value>0.001: print("**")
        if p_value<=0.001: print("***")
        if p_value>0.05: print("not significant")
        if p_value<=0.05 and np.mean(differences)<0: print("ROI outperform zscores")
        if p_value<=0.05 and np.mean(differences)>0: print("zscores outperform ROI")
        print("\n")


def main():
    plot_roi_vs_nm_comparison()
    plot_learning_curves(VBM=True)
    plot_learning_curves(SBM=True)
    ttests_comparisons_zscores_ROI(metric = "roc_auc", VBM=True)
    ttests_comparisons_zscores_ROI(metric = "roc_auc", SBM=True)

if __name__ == '__main__':
    main()
