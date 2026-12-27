import numpy as np, pandas as pd
from utils import read_pkl, get_predict_sites_list, get_scores_pipeline, save_pkl
import torch, torch.nn as nn, torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
from classification_scores_for_combined_model_fetchers import get_vbm_voxelwise_scores, \
    get_vbm_roi_scores_and_probas, get_sbm_roi_scores_and_probas, get_sbm_vertexwise_scores_machine_learning



def LLR(all_roi_probas_clf1, all_roi_probas_clf2, ytrue):
    """compute log likelihood ratio between the estimated test set probabilities of 2 classifiers:
    all_roi_probas_clf1 and all_roi_probas_clf2, with associated ytrue labels"""

    assert  len(all_roi_probas_clf2)==len(all_roi_probas_clf1)
    print("number of subjects' predictions used to compute the LLR :",len(all_roi_probas_clf1))

    # confidence : probabilities of the true label under each classifier
    conf_clf1 = np.where(ytrue == 1, all_roi_probas_clf1, 1 - all_roi_probas_clf1)
    conf_clf2 = np.where(ytrue == 1, all_roi_probas_clf2, 1 - all_roi_probas_clf2)
    # where predicted label is 1, have the Probabilty of predicting BD, 
    # where predicted label is 0, have the Probability of predicting HC. (1-P(BD)) 
    # later, we want to have the probability of predicting whichever label is correct

    # predictions
    pred_clf1 = (all_roi_probas_clf1 >= 0.5).astype(int)
    pred_clf2 = (all_roi_probas_clf2 >= 0.5).astype(int)

    # correctness masks (which clf is correct?)
    clf1_correct = (pred_clf1 == ytrue)
    clf2_correct = (pred_clf2 == ytrue)

    # disagreement only (exactly one correct, keep samples where only clf1 or clf2 is correct)
    xor_mask = clf1_correct ^ clf2_correct
    idx = np.where(xor_mask)[0]

    # split into correct vs wrong model per subject
    # where clf1 is correct, have the confidence of clf1, otherwise confidence of clf2
    conf_correct = np.where(clf1_correct[idx], conf_clf1[idx], conf_clf2[idx])
    # the opposite
    conf_wrong   = np.where(clf1_correct[idx], conf_clf2[idx], conf_clf1[idx])

    # per-subject (i.e. conf_correct and conf_wrong are arrays where each elements corresponds to one subject) LLR
    llr_subjects = np.log(conf_correct) - np.log(conf_wrong)

    assert len(conf_correct) == len(conf_wrong)
    print("number of subjects on which the two classifiers disagree :",len(conf_correct))


    # Fraction of subjects where correct classifier is more confident
    frac_correct_higher = np.mean(llr_subjects > 0)

    # aggregate (sum)
    llr_sum = np.sum(llr_subjects)

    """
    llr_sum is the same as doing 
    # computing the product of all confidences first, then taking the log
    llr_sum_alt = np.log(np.prod(conf_correct)) - np.log(np.prod(conf_wrong)), because
    the sum over log(product(C_correct))-log(product(C_wrong)) = log(product(C_correct/C_wrong)) = sum(log(C_correct/C_wrong))=sum(log(C_correct)-log(C_wrong)) 
    if uncommented, llr_sum_alt is equal to llr_sum
    """

    ratio_all_subjects = np.exp(llr_subjects)

    print("Mean LLR (correct vs wrong):", np.mean(llr_subjects))
    print("LLR sum:", llr_sum)
    print("Mean ratio (exp(LLR mean)):", round(np.mean(ratio_all_subjects),2), \
          "(in average, how many times more confident is the correct classifier compared to the incorrect one?)",\
            " corresponding std ", round(np.std(ratio_all_subjects),2))

    print("Fraction of disagreement subjects where correct classifier is more confident:", frac_correct_higher)

    return llr_subjects, llr_sum, ratio_all_subjects



def VBM_roi_vs_VBM_voxelwise(calibration=True, verbose=False):
    """ Computes the log likelihood ratio of probabilities for participants 
    where VBM ROI and VBM voxel-wise classifiers disagree on labelling"""

    sites= get_predict_sites_list()
    all_voxelwise_ypred, all_roi_ypred = [], []

    ytrue_all=[]
    for site in sites:
        # get probabilities ROI test set
        _, _, _, probas_vbm_roi_te ,y_true_tr, y_true_te, _ = \
            get_vbm_roi_scores_and_probas(site, 8)
        
        # get probabilities voxel-wise test set
        ypred_voxelwise_vbm_tr, ypred_voxelwise_vbm_te, _ = \
            get_vbm_voxelwise_scores(site, 8, 0)

        # save true labels for current test set
        ytrue_all.append(np.array(y_true_te))

        dl_scores_test_tensor = torch.from_numpy(ypred_voxelwise_vbm_te)  # convert to tensor


        # calibration 
        if calibration:
            # ==== Platt scaling ====
            # we set C to 0.0001 to have higher regularization as we only have training set data to fit the 
            # regression (no validation set)
            platt = LogisticRegression(C=0.0001, max_iter=1000)
            platt.fit(ypred_voxelwise_vbm_tr.reshape(-1,1), y_true_tr)
            logits_test_reshaped = ypred_voxelwise_vbm_te.reshape(-1,1)
            probas_vbm_voxelwise = platt.predict_proba(logits_test_reshaped)[:,1]  # probabilities
            probas_vbm_voxelwise_te=probas_vbm_voxelwise.squeeze()

        else: probas_vbm_voxelwise_te = torch.sigmoid(dl_scores_test_tensor).numpy()  # shape: (n_samples,)

        assert np.shape(probas_vbm_roi_te)==np.shape(probas_vbm_voxelwise_te)

        # add probabilities for current fold/site to lists 
        all_roi_ypred.append(probas_vbm_roi_te)
        all_voxelwise_ypred.append(probas_vbm_voxelwise_te)

    # get one list for all participants' predicted test probas for voxel-wise and ROI
    all_voxelwise_ypred = np.concatenate(all_voxelwise_ypred, axis=0)
    all_roi_ypred=np.concatenate(all_roi_ypred,axis=0) 
    # one list for all participants' labels
    ytrue_all=np.concatenate(ytrue_all, axis=0)

    llr_subjects, llr_sum, ratio = LLR(all_voxelwise_ypred, all_roi_ypred, ytrue_all)

    print("Brier DL:", brier_score_loss(ytrue_all, all_voxelwise_ypred))
    print("Brier SVM:", brier_score_loss(ytrue_all, all_roi_ypred))

    # Calibration curve (fraction of positives vs mean predicted prob)
    # to get an idea of the distribution of the predictions per bins
    # see https://scikit-learn.org/stable/modules/calibration.html 
    # prob_true_dl, prob_pred_dl = calibration_curve(ytrue_all, all_voxelwise_ypred, n_bins=10)
    # print("prob_true_dl",prob_true_dl)
    # print("prob_pred_dl",prob_pred_dl)
    # prob_true_svm, prob_pred_svm = calibration_curve(ytrue_all, all_roi_ypred, n_bins=10)
    # print("prob_true_svm",prob_true_svm)
    # print("prob_pred_svm",prob_pred_svm)


def VBM_roi_vs_SBM_roi():
    """ Computes the log likelihood ratio of probabilities for participants 
    where VBM ROI and SBM ROI classifiers disagree on labelling"""
    sites= get_predict_sites_list()

    all_roi_probas_sbm, all_roi_probas_vbm = [], []
    ytrue_all=[]
    for site in sites:
        # get probabilities VBM ROI test set
        _, _, _, probas_vbm_roi_te ,_, y_true_te, _ = \
            get_vbm_roi_scores_and_probas(site, 8)
        
        # get probabilities SBM ROI test set
        _, _,  _, probas_sbm_roi_te, _, sbm_y_te, _, _, _ = \
            get_sbm_roi_scores_and_probas(site, 8)
        
        assert list(y_true_te)==list(sbm_y_te)

        ytrue_all.append(np.array(y_true_te))
        all_roi_probas_vbm.append(probas_vbm_roi_te)
        all_roi_probas_sbm.append(probas_sbm_roi_te)

    all_roi_probas_sbm = np.concatenate(all_roi_probas_sbm,axis=0)
    all_roi_probas_vbm=np.concatenate(all_roi_probas_vbm,axis=0)
    ytrue_all=np.concatenate(ytrue_all, axis=0)

    llr_subjects, llr_sum, ratio = LLR(all_roi_probas_sbm, all_roi_probas_vbm, ytrue_all)


def compute_all_pairwise_LLR():
    """Compute LLR for all 6 pairs and display as a 4x4 matrix."""
    sites = get_predict_sites_list()

    vbm_roi, vbm_vox, sbm_roi, sbm_vx = [], [], [], []
    ytrue_all = []

    for site in sites:
        _, _, _, probas_vbm_roi_te, y_true_tr, y_true_te, _ = get_vbm_roi_scores_and_probas(site, 8)
        ypred_voxelwise_vbm_tr, ypred_voxelwise_vbm_te, _ = get_vbm_voxelwise_scores(site, 8, 0)
        _, _, _, probas_sbm_roi_te, _, sbm_y_te, _, _, _ = get_sbm_roi_scores_and_probas(site, 8)
        _, _, _, probas_svx_te, _, _, _ = get_sbm_vertexwise_scores_machine_learning(site, 8, model="L2LR")

        # calibration 
        # ==== Platt scaling ====
        # we set C to 0.0001 to have higher regularization as we only have training set data to fit the 
        # regression (no validation set)
        platt = LogisticRegression(C=0.0001, max_iter=1000)
        platt.fit(ypred_voxelwise_vbm_tr.reshape(-1,1), y_true_tr)
        logits_test_reshaped = ypred_voxelwise_vbm_te.reshape(-1,1)
        probas_vbm_voxelwise = platt.predict_proba(logits_test_reshaped)[:,1]  # probabilities
        probas_vbm_voxelwise_te = probas_vbm_voxelwise.squeeze()
        assert np.shape(probas_vbm_roi_te)==np.shape(probas_vbm_voxelwise_te)

        assert list(y_true_te) == list(sbm_y_te)


        vbm_roi.append(probas_vbm_roi_te)
        vbm_vox.append(probas_vbm_voxelwise_te)
        sbm_roi.append(probas_sbm_roi_te)
        sbm_vx.append(probas_svx_te)
        ytrue_all.append(np.array(y_true_te))

    vbm_roi = np.concatenate(vbm_roi)
    vbm_vox = np.concatenate(vbm_vox)
    sbm_roi = np.concatenate(sbm_roi)
    sbm_vx  = np.concatenate(sbm_vx)
    ytrue   = np.concatenate(ytrue_all)

    clfs = [vbm_roi, vbm_vox, sbm_roi, sbm_vx]
    labels = ["VBM ROI", "VBM\nvoxel-wise", "SBM ROI", "SBM\nvertex-wise"]
    n = len(clfs)

    matrix = np.full((n, n), np.nan)
    # go through all combinations of classifier-feature pairs
    for i in range(n):
        for j in range(i+1, n):
            llr_subjects, llr_sum, _ = LLR(clfs[i], clfs[j], ytrue)
            llr_clipped = np.clip(llr_subjects, -5, 5)
            # matrix[i, j] = np.mean(llr_clipped)
            # matrix[j, i] = np.mean(llr_clipped)
            matrix[i, j] = llr_sum
            matrix[j, i] = llr_sum

    # plot
    fig, ax = plt.subplots(figsize=(6, 5))
    np.fill_diagonal(matrix, np.nanmax(matrix))
    im = ax.imshow(matrix, cmap="Blues", vmin=0)

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=12, color="white")
            else:
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                        fontsize=11, fontweight="bold", color="black")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("LLR", fontsize=10)
    ax.set_title("Pairwise LLR", fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig("llr_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()


def main():
    compute_all_pairwise_LLR()

    # VBM_roi_vs_VBM_voxelwise(calibration=True)
    # VBM_roi_vs_SBM_roi()


if __name__ == "__main__":
    main()
