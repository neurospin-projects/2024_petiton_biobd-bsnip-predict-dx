"""
Uses the normative models trained in 04 to compute deviation scores (z-scores) of the BIOBD-BSNIP
participants for each LOSO-CV fold and training set size, then classifies BD vs HC from these z-scores
(5 classifiers) instead of the raw ROI measures. ROI measures are residualized on site before evaluation.
Feature sets: VBM ROI (Neuromorphometrics) and SBM ROI (Destrieux + 34 subcortical ROIs).
Optional (not in the paper): z-scores from the models trained with BIOBD-BSNIP healthy controls.
Plots and per-classifier tests comparing z-scores and ROI features: extras/plot_nm_vs_roi.py

Paper:     Results ("Normative modeling preprocessing"; paired t-test computed in 62)
Inputs:    trained normative models (04), VBM/SBM ROI csv files, LOSO-CV splits
Outputs:   NormativeModeling/BIOBDBSNIP/ (response/covariate files), z-scores in NormativeModeling/models/,
           NormativeModeling/results_classif/ (metrics), results_classif/zscores_classification_results_dataframe.csv
Run after: 04_train_WBLR_OpenBHB.py
"""

import os, numpy as np, pandas as pd, sys
import re
from PCNtoolkit.pcntoolkit.util.utils import create_bspline_basis
from PCNtoolkit.pcntoolkit.normative import predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from utils import get_participants, get_predict_sites_list,save_pkl, has_nan, has_inf, has_zero, has_zeros_col, \
        get_LOSO_CV_splits_N763, create_folder_if_not_exists, get_classifier, get_scores, read_pkl, \
            remove_zeros
sys.path.append('/neurospin/signatures/temp_sara/')
from pylearn_mulm.mulm.residualizer import Residualizer

ROOT= "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATAFOLDER= ROOT+"data/processed/"
PATH_ZSCORES_CLASSIF_DF = ROOT+"results_classif/zscores_classification_results_dataframe.csv"
TRAIN_SIZES = [75, 150, 200, 300, 400, 450, 500, 600, 700] # training set sizes (N=763 participants)
CLASSIFIERS = ["L2LR","EN","svm","MLP","xgboost"]

def get_VBM_data(datasize):
    splits = get_LOSO_CV_splits_N763()    
    assert datasize in TRAIN_SIZES,"wrong training dataset size!"

    # read participants dataframe
    participants = get_participants()
    # prepare residualizer for residualization on site only for covariates and response data
    formula_res, formula_full = "site", "site + age + sex + dx"
    # select the participants for VBM ROI (train+test participants of any of the 12 splits)
    # it has to be for max training set size, otherwise it won't cover the whole range of subjects
    Nmax = 700
    participants_all = list(splits["Baltimore-"+str(Nmax)][0])+list(splits["Baltimore-"+str(Nmax)][1])
    msk = list(participants[participants['participant_id'].isin(participants_all)].index)
    participants_VBM = participants.iloc[msk]   
    participants_VBM = participants_VBM.reset_index(drop=True)

    residualizer = Residualizer(data=participants_VBM, formula_res=formula_res, formula_full=formula_full)
    Zres = residualizer.get_design_mat(participants_VBM)
    
    VBMdf = pd.read_csv(DATAFOLDER+"VBMROI_Neuromorphometrics.csv")
    VBMdf["participant_id"] = VBMdf["participant_id"].str.removeprefix("sub-") 
    # reorder VBMdf to have rows in the same order as participants_VBM
    VBMdf = VBMdf.set_index('participant_id').reindex(participants_VBM["participant_id"].values).reset_index()

    return participants_VBM, VBMdf, residualizer, Zres, splits

def get_VBM_data_for_current_site(site, datasize, participants_VBM, VBMdf, residualizer, Zres, splits, return_labels=False):
    # get training and testing ROI dataframes (contains participant_id + TIV in addition to 330 ROIs)
    df_tr_ = VBMdf[VBMdf["participant_id"].isin(splits[site+"-"+str(datasize)][0])]
    df_te_ = VBMdf[VBMdf["participant_id"].isin(splits[site+"-"+str(datasize)][1])]
            
    y_train = pd.merge(df_tr_, participants_VBM, on ="participant_id")["dx"].values
    y_test = pd.merge(df_te_, participants_VBM, on ="participant_id")["dx"].values
    covariates_tr = pd.merge(df_tr_, participants_VBM, on ="participant_id")[["age","sex"]]
    covariates_te = pd.merge(df_te_, participants_VBM, on ="participant_id")[["age","sex"]]
    
    # find index in participants df of the train and test subjects for the current LOSO CV site and train data size
    train = list(participants_VBM.index[participants_VBM['participant_id'].isin(splits[site+"-"+str(datasize)][0])])
    test = list(participants_VBM.index[participants_VBM['participant_id'].isin(splits[site+"-"+str(datasize)][1])])
    
    assert list(y_train)==list(participants_VBM.iloc[train]["dx"].values)
    assert list(y_test)==list(participants_VBM.iloc[test]["dx"].values)
    
    # drop participant_ids , sessions, and global measures 
    # (TIV, total cerebrosplinal fluid, gray matter, and white matter volumes)
    exclude_elements = ['participant_id', 'session', 'TIV', 'CSF_Vol', 'GM_Vol', 'WM_Vol']
    df_tr_ = df_tr_.drop(columns=exclude_elements)
    df_te_ = df_te_.drop(columns=exclude_elements)

    # get ROI names in a list
    assert list(df_tr_.columns) == list(df_te_.columns)
    roi_names = list(df_te_.columns)

    df_tr_ = remove_zeros(df_tr_)
    df_te_ = remove_zeros(df_te_) 

    #remove zeros before creating np arrays of X_train and X_test as the PCN toolkit won't create zscores for the ROI
    # that contain only zeros anyways 
    # (Neuromorphometrics ROI with only zeros : ['lInfLatVen_GM_Vol', 'lOC_GM_Vol', 'lInfLatVen_CSF_Vol', 'lOC_CSF_Vol'])
    X_train = df_tr_.values
    X_test = df_te_.values

    # fit residualizer
    residualizer.fit(X_train, Zres[train])
    X_train = residualizer.transform(X_train, Zres[train])
    X_test = residualizer.transform(X_test, Zres[test])

    if return_labels: return X_train, X_test, df_tr_, df_te_, covariates_tr, covariates_te, y_train, y_test
    else: return X_train, X_test, df_tr_, df_te_, covariates_tr, covariates_te

def get_SBM_data(datasize, atlas):
    assert datasize in TRAIN_SIZES,"wrong training dataset size!"

    # read splits
    splits = get_LOSO_CV_splits_N763()

    # read participants dataframe
    participants = get_participants()

    # prepare residualizer for residualization on site 
    formula_res, formula_full = "site", "site + age + sex + dx"
    # select the participants for SBM ROI (train+test participants of any of the 12 splits)
    # it has to be for max training set size, otherwise it won't cover the whole range of subjects
    participants_all = list(splits["Baltimore-"+str(700)][0])+list(splits["Baltimore-"+str(700)][1])
    msk = list(participants[participants['participant_id'].isin(participants_all)].index)
    participants_SBM = participants.iloc[msk]   
    participants_SBM = participants_SBM.reset_index(drop=True)

    residualizer = Residualizer(data=participants_SBM, formula_res=formula_res, formula_full=formula_full)
    Zres = residualizer.get_design_mat(participants_SBM)
    
    SBMdf = pd.read_csv(DATAFOLDER+"SBMROI_"+atlas+"_CT_SA_subcortical_N763.csv")
    SBMdf["participant_id"] = SBMdf["participant_id"].str.removeprefix("sub-")

    # reorder SBMdf to have rows in the same order as participants_SBM
    SBMdf = SBMdf.set_index('participant_id').reindex(participants_SBM["participant_id"].values).reset_index()

    return participants_SBM, SBMdf, residualizer, Zres, splits

def get_SBM_data_for_current_site(site, datasize, participants_SBM, SBMdf, residualizer, Zres, splits, \
                                  SBM_subcortical=False, atlas="Destrieux", verbose=False, return_labels=False):
    assert atlas in  ["Destrieux","Desikan"], "wrong atlas name!"

    df_tr_ = SBMdf[SBMdf["participant_id"].isin(splits[site+"-"+str(datasize)][0])]
    df_te_ = SBMdf[SBMdf["participant_id"].isin(splits[site+"-"+str(datasize)][1])]
    y_train = pd.merge(df_tr_, participants_SBM, on ="participant_id")["dx"].values
    y_test = pd.merge(df_te_, participants_SBM, on ="participant_id")["dx"].values
    covariates_tr = pd.merge(df_tr_, participants_SBM, on ="participant_id")[["age","sex"]]
    covariates_te = pd.merge(df_te_, participants_SBM, on ="participant_id")[["age","sex"]]
    
    # find index in participants df of the train and test subjects for the current LOSO CV site and train data size
    train = list(participants_SBM.index[participants_SBM['participant_id'].isin(splits[site+"-"+str(datasize)][0])])
    test = list(participants_SBM.index[participants_SBM['participant_id'].isin(splits[site+"-"+str(datasize)][1])])

    assert list(y_train)==list(participants_SBM.iloc[train]["dx"].values)
    assert list(y_test)==list(participants_SBM.iloc[test]["dx"].values)
  
    df_tr_ = df_tr_.drop(columns=["participant_id", "TIV"])
    df_te_ = df_te_.drop(columns=["participant_id", "TIV"])

    X_train = df_tr_.values
    X_test = df_te_.values

    # get ROI names in a list
    assert list(df_tr_.columns) == list(df_te_.columns)
    roi_names = list(df_te_.columns)

    if not SBM_subcortical: 
        roi_names = [roi for roi in roi_names if roi.endswith("_thickness") or roi.endswith("_area")]
        if atlas=="Destrieux": assert len(roi_names) == 296 # 74 for each ROI type (area and cortical thickness) for both hemispheres
        if atlas=="Desikan": assert len(roi_names) == 136 # 34 for each ROI type (area and cortical thickness) for both hemispheres
        X_train = df_tr_[roi_names].values
        X_test = df_te_[roi_names].values
        df_tr_=df_tr_[roi_names]
        df_te_=df_te_[roi_names]
    else : 
        roi_names= [roi for roi in roi_names if not roi.endswith("_thickness") and not roi.endswith("_area")]
        assert len(roi_names)==34
        X_train = df_tr_[roi_names].values
        X_test = df_te_[roi_names].values
        df_tr_=df_tr_[roi_names]
        df_te_=df_te_[roi_names]

    if verbose:
        print("shape train: ",np.shape(X_train), ", test: ", np.shape(X_test))
        print("type train: ",type(X_train), ", test: ", type(X_test))
        print("roi_names : ", np.shape(roi_names), type(roi_names), " len ", len(roi_names))

    assert not has_nan(X_train) and not has_nan(X_test)

    # for SBM subcortical ROI, the 5th ventricle has values equal to zero for some sites
    if has_zeros_col(X_test) : 
        print("X_test has zeros")
        zero_columns_te = df_te_.columns[(df_te_ == 0).all()]
        if zero_columns_te.tolist() != ['5th-Ventricle']: 
            raise ValueError(f"unexpected ROI columns with only zeros in the test set: {zero_columns_te.tolist()}")

    if has_zeros_col(X_train) : 
        print("X_train has zeros")
        zero_columns_tr = df_tr_.columns[(df_tr_ == 0).all()]
        if zero_columns_tr.tolist() != ['5th-Ventricle']: 
            raise ValueError(f"unexpected ROI columns with only zeros in the training set: {zero_columns_tr.tolist()}")
    
    # fit residualizer
    residualizer.fit(X_train, Zres[train])
    X_train = residualizer.transform(X_train, Zres[train])
    X_test = residualizer.transform(X_test, Zres[test])
   

    # df_tr_, df_te_ are dataframes of train and test data before residualization
    # X_train and X_test are the np arrays of the ROI data after residualization
    if return_labels: return X_train, X_test, df_tr_, df_te_, covariates_tr, covariates_te, y_train, y_test
    else: return X_train, X_test, df_tr_, df_te_, covariates_tr, covariates_te

def create_resp_cov_BIOBDBSNIP(VBM=False, SBM=False,atlas_SBM="Desikan", SBM_subcortical=False, datasize=700, verbose=False):
    """
        creates the response (ROI measures residualized on site) and covariate (age, sex) files of the
        BIOBD-BSNIP participants, for each LOSO-CV fold, to evaluate them on the normative models
    """
    if SBM_subcortical: SBM=True
    assert datasize in TRAIN_SIZES,"wrong training dataset size!"

    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"]

    if VBM: participants_VBM, VBMdf,residualizer, Zres, splits = get_VBM_data(datasize)
    if SBM: participants_SBM, SBMdf, residualizer, Zres, splits = get_SBM_data(datasize, atlas=atlas_SBM)

    for site in get_predict_sites_list():
        if verbose : print("site : ", site)
        
        if VBM :
            X_train, X_test, rois_train, rois_test , covariates_tr, covariates_te = \
                get_VBM_data_for_current_site(site, datasize ,participants_VBM, VBMdf, residualizer, Zres, splits)
        
        if SBM:
            X_train, X_test, rois_train, rois_test , covariates_tr, covariates_te = \
                get_SBM_data_for_current_site(site, datasize ,participants_SBM, SBMdf, residualizer, Zres, splits, \
                                              SBM_subcortical=SBM_subcortical, atlas=atlas_SBM,verbose=verbose)


        if SBM_subcortical: # only needs to be specified in the case of SBM
            str_sub = "_subcortical"
            if VBM : str_sub = ""
        else : str_sub = ""

        rois_train = pd.DataFrame(X_train, index=rois_train.index, columns=rois_train.columns)
        rois_test = pd.DataFrame(X_test, index=rois_test.index, columns=rois_test.columns)
        
        if VBM : preproc = "_VBM_Neuromorphometrics"
        if SBM : preproc = "_SBM_"+atlas_SBM
        if SBM_subcortical: preproc = "_SBM"

        # save response files and covariates
        path_cohort = os.path.join(os.getcwd(),"NormativeModeling/BIOBDBSNIP")
        create_folder_if_not_exists(path_cohort)
        path_site = os.path.join(os.getcwd(),"NormativeModeling/BIOBDBSNIP/"+site)
        create_folder_if_not_exists(path_site)
        if verbose : print(path_site)
        str_vbm763 = "_N763"
 
        covariates_tr.to_csv(os.path.join(path_site, 'cov_tr'+preproc+str_sub+"_"+str(datasize)+str_vbm763+'.txt'), sep = '\t', header=False, index=False)
        rois_train.to_csv(os.path.join(path_site, 'resp_tr'+preproc+str_sub+"_"+str(datasize)+str_vbm763+'.txt'), sep = '\t', header=False, index=False)

        # always the same testing data size so we make sure the file hasn't already been saved
        if not os.path.exists(os.path.join(path_site, 'cov_te'+preproc+str_sub+str_vbm763+".txt")):
            covariates_te.to_csv(os.path.join(path_site, 'cov_te'+preproc+str_sub+str_vbm763+".txt"), sep = '\t', header=False, index=False)
        if not os.path.exists(os.path.join(path_site, 'resp_te'+preproc+str_sub+str_vbm763+".txt")):
            rois_test.to_csv(os.path.join(path_site, 'resp_te'+preproc+str_sub+str_vbm763+".txt"), sep = '\t', header=False, index=False)

        print("...saved")

def create_bspline_basis_BIOBDBSNIP(VBM=False, SBM=False, SBM_subcortical=False, atlas_SBM="Desikan",datasize=700):
    if SBM_subcortical: SBM=True
    assert datasize in TRAIN_SIZES,"wrong training dataset size!"

    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"],"SBM atlas has to be either Desikan or Destrieux"

    # read participants dataframe
    participants = get_participants()

    # read splits
    splits = get_LOSO_CV_splits_N763()
    Nmax=700

    # select the participants for SBM ROI (train+test participants of any of the 12 splits)
    # it has to be for max training set size, otherwise it won't cover the whole range of subjects
    participants_all = list(splits["Baltimore-"+str(Nmax)][0])+list(splits["Baltimore-"+str(Nmax)][1])
    msk = list(participants[participants['participant_id'].isin(participants_all)].index)
    df = participants.iloc[msk]   
    df = df.reset_index(drop=True)

    age_min = round(min(list(df["age"].unique())),1)
    age_max = round(max(list(df["age"].unique())),1)

    print("min and max age :", age_min, age_max) # for BIOBD BSNIP, dataset N=863 : 15.0, 79.2 
    # age_min, age_max = 5.9, 88.0 for OpenBHB

    B = create_bspline_basis(age_min, age_max)

    str_sub = ""

    if VBM : preproc = "_VBM_Neuromorphometrics"
    if SBM : preproc = "_SBM_"+atlas_SBM
    if SBM_subcortical: 
        preproc="_SBM"
        str_sub= "_subcortical"

    str_N763= "_N763"

    # create the basis expansion for the covariates
    print('Creating basis expansion ...')
    for site in get_predict_sites_list():
        print("site : ",site)
        path_cohort = os.path.join(os.getcwd(),"NormativeModeling/BIOBDBSNIP")
        create_folder_if_not_exists(path_cohort)
        data_dir_ = os.path.join(os.getcwd(),"NormativeModeling/BIOBDBSNIP/"+site)
        create_folder_if_not_exists(data_dir_)
        print("data dir for current site: ",data_dir_)

        # load train & test covariate data matrices
        X_tr = np.loadtxt(os.path.join(data_dir_, 'cov_tr'+preproc+str_sub+"_"+str(datasize)+str_N763+'.txt'))
        X_te = np.loadtxt(os.path.join(data_dir_, 'cov_te'+preproc+str_sub+str_N763+'.txt'))

        # add intercept column
        X_tr = np.concatenate((X_tr, np.ones((X_tr.shape[0],1))), axis=1)
        X_te = np.concatenate((X_te, np.ones((X_te.shape[0],1))), axis=1)

        # create Bspline basis set
        Phi = np.array([B(i) for i in X_tr[:,0]])
        Phis = np.array([B(i) for i in X_te[:,0]])

        X_tr = np.concatenate((X_tr, Phi), axis=1)
        X_te = np.concatenate((X_te, Phis), axis=1)

        np.savetxt(os.path.join(data_dir_, 'cov_bspline_tr'+preproc+str_sub+"_"+str(datasize)+str_N763+'.txt'), X_tr)
        if not os.path.exists(os.path.join(data_dir_, 'cov_bspline_te'+preproc+str_sub+str_N763+'.txt')):
            np.savetxt(os.path.join(data_dir_, 'cov_bspline_te'+preproc+str_sub+str_N763+'.txt'), X_te)
    print("...done.")

def run_predictions_on_LOSO_BIOBDBSNIP_rois(modelname="blr_VBM_Neuromorphometrics",model_type="blr", \
                                    VBM=True, SBM=False, SBM_subcortical=False, atlas_SBM ="Desikan",datasize=700,\
                                        concatenateOpenBHBBIOBDBSNIP=False, onlyBIOBDBSNIP=False):
    """
        evaluate BIOBD BSNIP ROI on normative models trained with VBM ROI, SBM ROI, or SBM surbcortical ROI
        concatenateOpenBHBBIOBDBSNIP (bool) : only used for supplementary experiment. if True, we evaluate deviation scores from
                a NM trained on OpenBHB concatenated with the healthy controls of the classification training set data of BIOBD/BSNIP 
                for each LOSO CV fold (data left out from the current fold's acquisition site). 
                In this case, one NM was trained for each train/test split of the LOSO-CV scheme, and only VBM ROI was used.
                in the paper, the reported results are achieved with datasize=700 
        onlyBIOBDBSNIP (bool) : only used for supplementary experiment. if True, we evaluate deviation scores from
                a NM trained only using the healthy controls of the classification training set data of BIOBD/BSNIP 
                for each LOSO CV fold (data left out from the current fold's acquisition site). 
                Like when concatenateOpenBHBBIOBDBSNIP is True, one NM was trained for each train/test split of the LOSO-CV scheme, 
                and only VBM ROI was used + in the paper, the reported results are achieved with datasize=700 
    """
    
    assert datasize in TRAIN_SIZES, "wrong training dataset size!"
    assert not (onlyBIOBDBSNIP and concatenateOpenBHBBIOBDBSNIP),"concatenateOpenBHBBIOBDBSNIP and onlyBIOBDBSNIP cannot both be true, as they refer to different normative models"

    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"], "SBM atlas has to be either Desikan or Destrieux"
 
    if SBM : VBM = False

    if VBM : assert modelname =="blr_VBM_Neuromorphometrics", "wrong model name"
    if not SBM_subcortical :
        if SBM and atlas_SBM=="Destrieux": assert modelname == "blr_SBM_Destrieux","wrong model name"
        if SBM and atlas_SBM=="Desikan" :assert modelname == "blr_SBM_Desikan","wrong model name"
    if SBM_subcortical: assert modelname=="blr_SBM_subcortical"

    if SBM_subcortical: str_sub = "_subcortical"
    else : str_sub = ""

    modelpath = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname+"/Models")

    if VBM : preproc = "_VBM_Neuromorphometrics"
    if SBM : preproc = "_SBM_"+atlas_SBM
    if SBM_subcortical: preproc = "_SBM"

    str_N763= "_N763"

    respath = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname+"/LOSO_BIOBDBSNIP")
    create_folder_if_not_exists(respath)

    for site in get_predict_sites_list():
        if concatenateOpenBHBBIOBDBSNIP or onlyBIOBDBSNIP : 
            assert VBM, "SBM not implemented for training of normative model with BIOBDBSNIP HC or BIOBDBSNIP HC concatenated to OpenBHB data"
            if concatenateOpenBHBBIOBDBSNIP : modelname_ = modelname+"_concatenateOpenBHB_BIOBDBSNIP_HC_"+site
            if onlyBIOBDBSNIP : modelname_ = modelname+"_onlyBIOBDBSNIP_HC_"+site
            modelpath = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname_+"/Models")
        print("site : ",site)
        respath_ = os.path.join(respath, site)
        if concatenateOpenBHBBIOBDBSNIP or onlyBIOBDBSNIP : 
            if concatenateOpenBHBBIOBDBSNIP : respath_ = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname+"_concatenateOpenBHB_BIOBDBSNIP_HC_zscores")
            if onlyBIOBDBSNIP : respath_ = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname+"_onlyBIOBDBSNIP_HC_zscores")
            create_folder_if_not_exists(respath_)
            respath_ = os.path.join(respath_, site)

        create_folder_if_not_exists(respath_)
        datapath = os.path.join(os.getcwd(), "NormativeModeling/BIOBDBSNIP/"+site)
        print("model : ",modelname)

        cov_file_trLOSO= os.path.join(datapath,'cov_bspline_tr'+preproc+str_sub+"_"+str(datasize)+str_N763+'.txt')
        resp_file_trLOSO = os.path.join(datapath, 'resp_tr'+preproc+str_sub+"_"+str(datasize)+str_N763+'.txt')
        cov_file_teLOSO = os.path.join(datapath, 'cov_bspline_te'+preproc+str_sub+str_N763+'.txt')
        # fixed test size so no need for "str(datasize)"
        resp_file_teLOSO = os.path.join(datapath, 'resp_te'+preproc+str_sub+str_N763+".txt")
        print(resp_file_trLOSO)
        print(resp_file_teLOSO)

        print("cov file tr \n", np.shape(np.loadtxt(cov_file_trLOSO)))
        print("resp file tr \n",np.shape(np.loadtxt(resp_file_trLOSO)))
        print("cov file te \n", np.shape(np.loadtxt(cov_file_teLOSO)))
        print("resp file te \n",np.shape(np.loadtxt(resp_file_teLOSO)))


        respath_tr = os.path.join(respath_,"LOSOtrain_"+str(datasize)+str_N763)
        print(respath_tr)
        create_folder_if_not_exists(respath_tr)
        print("respath_tr ",respath_tr)

        # check for failed ROI models (VBM only: 280 VBM ROIs)
        if VBM:
            existing_ids = {int(re.match(r'NM_0_(\d+)_estimate\.pkl', f).group(1)) 
                    for f in os.listdir(modelpath) if re.match(r'NM_0_(\d+)_estimate\.pkl', f)}
            missing_ids = sorted(set(range(280)) - existing_ids)
            print("len(existing_ids)",len(existing_ids))

            # delete ROIs for which the normative model has not been able to estimate a norm
            # in our case, this only happens when the WBLR is trained on BIOBD/BSNIP healthy controls only, when
            # galway is the held-out test site (that is thus not included in the training data of the normative model), 
            # and the WBLR estimation failed for only one ROI
            if missing_ids != []:
                print("the normative model failed to estimate a norm for at least one ROI!")
                resp_tr = np.loadtxt(resp_file_trLOSO)
                resp_te = np.loadtxt(resp_file_teLOSO)
                if len(missing_ids)==1:
                    resp_tr_new = np.delete(resp_tr, missing_ids[0], axis=1)
                    resp_te_new = np.delete(resp_te, missing_ids[0], axis=1)
                else : 
                    raise RuntimeError(f"the normative model failed to estimate a norm for more than one ROI, for site {site}")
                resp_file_trLOSO_modified = os.path.join(datapath, 'resp_tr'+preproc+str_sub+"_"+str(datasize)+str_N763+'_modified.txt')
                resp_file_teLOSO_modified = os.path.join(datapath, 'resp_te'+preproc+str_sub+str_N763+"_modified.txt")
                if len(existing_ids)!=resp_tr.shape[1]: np.savetxt(resp_file_trLOSO_modified, resp_tr_new)
                if len(existing_ids)!=resp_te.shape[1]: np.savetxt(resp_file_teLOSO_modified, resp_te_new)
                resp_file_trLOSO = resp_file_trLOSO_modified
                resp_file_teLOSO = resp_file_teLOSO_modified

        if os.path.exists(respath_tr):
            predict(cov_file_trLOSO,
                    alg='blr',
                    respfile=resp_file_trLOSO,
                    model_path= modelpath,
                    save_path = respath_tr)

        respath_te =os.path.join(respath_,"LOSOtest"+"_"+str(datasize)+str_N763)
        create_folder_if_not_exists(respath_te)
        if os.path.exists(respath_te):
            predict(cov_file_teLOSO,
                    alg=model_type,
                    respfile=resp_file_teLOSO,
                    model_path= modelpath,
                    save_path = respath_te)


def get_zscore_array(modelname, site, train=False, test=False, datasize=700,\
                     concatenateOpenBHBBIOBDBSNIP=False, onlyBIOBDBSNIP=False):   
    str_N763= "_N763"

    datapath = os.path.join(os.getcwd(), "NormativeModeling/models/"+modelname+"/LOSO_BIOBDBSNIP/"+site)
    if concatenateOpenBHBBIOBDBSNIP: datapath = os.path.join(os.getcwd(), "NormativeModeling/models/blr_VBM_Neuromorphometrics_concatenateOpenBHB_BIOBDBSNIP_HC_zscores/"+site)
    if onlyBIOBDBSNIP : datapath = os.path.join(os.getcwd(), "NormativeModeling/models/blr_VBM_Neuromorphometrics_onlyBIOBDBSNIP_HC_zscores/"+site)

    if train : 
        resp_path = datapath+"/LOSOtrain_"+str(datasize)+str_N763
    if test : 
        resp_path = datapath+"/LOSOtest_"+str(datasize)+str_N763

    zpath = os.path.join(resp_path,"Z_predict.txt")
    zscore = np.loadtxt(zpath)
    print("shape zscores :",np.shape(zscore))
    if has_nan(zscore) : 
        print("zscore has nan")
        zscore[np.isnan(zscore)] = 0
    zscore[np.isinf(zscore)] = 0

    return zscore

def VBM_ROI_names_with_cols_of_zeros(df):
    exclude_elements = ['participant_id', 'session', 'TIV', 'CSF_Vol', 'GM_Vol', 'WM_Vol']
    df = df.drop(columns=exclude_elements)
    columns_with_only_zeros = df.columns[(df == 0).all()]
    df = df.drop(columns=columns_with_only_zeros)
    print(columns_with_only_zeros)
    column_names = df.columns.tolist()
    return column_names

def remove_roi_extreme(array, roisBD, verbose = True, onlyBIOBDBSNIP=False, site=None):
    column_names = VBM_ROI_names_with_cols_of_zeros(roisBD)

    if onlyBIOBDBSNIP and site =="galway":
        column_names.pop(20)

    df_array = pd.DataFrame(array, columns=column_names)
    listmax = np.array(df_array.max())
    listmin = np.array(df_array.min())
    column_names = np.array(column_names)
    
    indices_max = [i for i, x in enumerate(listmax) if x > 1e15] #1e6
    indices_min = [i for i, x in enumerate(listmin) if x < -1e15]

    if verbose :
        print("ROI VBM with the maximum z-scores :",column_names[indices_max])
        print("ROI VBM with the minimum z-scores :",column_names[indices_min])
        u = list(column_names[indices_max])+list(column_names[indices_min])
        extremeROI = list(set(u))
        print(extremeROI)
        if not onlyBIOBDBSNIP: # too many ROI with extreme zscores when the model is trained only with HC from BIOBD BSNIP (probably due to the smaller nb of subjects used to train the NM)
            if not set(u) <= set(['rFusGy_GM_Vol' ,'rMidOccGy_GM_Vol', 'lSupOccGy_GM_Vol' ,'lSupTemGy_GM_Vol','lVenVen_CSF_Vol']):
                # l4thVen_CSF_Vol and rVenVen_CSF_Vol are extreme only in the case of WBLR trained with BIOBD BSNIP healthy controls (supplementary experiment)
                raise ValueError(f"unexpected ROIs with extreme z-scores: {extremeROI}")
        print("ROI VBM with extreme z-scores : ",extremeROI)

    if verbose :
        print("ROI VBM with the maximum z-scores :",column_names[indices_max])
        print(df_array.iloc[:,indices_max])

        print("ROI VBM with the minimum z-scores :",column_names[indices_min])
        print(df_array.iloc[:,indices_min])

    # remove ROI for which the z-scores are extreme
    columns_to_keep = [i for i in range(array.shape[1]) if (i not in indices_max) and (i not in indices_min)]
    if verbose : 
        print(len(columns_to_keep))
        print(np.shape(array))
    # Remove columns
    array_modified = array[:, columns_to_keep]
    if verbose :
        print(" Train : min ",np.min(array_modified), ' max ', np.max(array_modified))
        print(np.shape(array_modified))
    return array_modified, columns_to_keep

def run_classification(classif="svm", VBM=True, SBM=False,\
                       include_subcorticalROI=False, atlas_SBM="Destrieux", datasize = 700, verbose=False, \
                        concatenateOpenBHBBIOBDBSNIP=False, onlyBIOBDBSNIP=False):
    
    assert datasize in TRAIN_SIZES,"wrong training dataset size!"

    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"], "SBM atlas has to be either Desikan or Destrieux"
    str_BIOBDBSNIP = ""
    if concatenateOpenBHBBIOBDBSNIP or onlyBIOBDBSNIP : 
        assert VBM, "SBM not implemented for training of normative model with BIOBDBSNIP HC or BIOBDBSNIP HC concatenated to OpenBHB data"
        assert datasize==700  # this line can be changed or removed if you choose to get results for other training set data sizes. 
        if concatenateOpenBHBBIOBDBSNIP: str_BIOBDBSNIP="_concatenateOpenBHB_BIOBDBSNIP_HC"
        elif onlyBIOBDBSNIP: str_BIOBDBSNIP= "_onlyBIOBDBSNIP_HC"

    results_dict , metrics_dict= {}, {} 
    roc_auc_list , bacc_list = [], []

    if VBM: participants_VBM, roisdf,residualizer, Zres, splits = get_VBM_data(datasize)
    if SBM: participants_SBM, roisdf, residualizer, Zres, splits = get_SBM_data(datasize, atlas=atlas_SBM)
    for site in get_predict_sites_list():
        if verbose : print("site : ",site)
        if include_subcorticalROI: SBM=True
        if VBM : modelname="blr_VBM_Neuromorphometrics"  
        if SBM : modelname = "blr_SBM_"+atlas_SBM
        
        if VBM :
            X_train, X_test, rois_train, rois_test , covariates_tr, covariates_te, y_tr, y_te = \
                get_VBM_data_for_current_site(site, datasize, participants_VBM, roisdf, residualizer, Zres, splits,return_labels=True)
        
        if SBM:
            X_train, X_test, rois_train, rois_test , covariates_tr, covariates_te , y_tr, y_te = \
                get_SBM_data_for_current_site(site, datasize, participants_SBM, roisdf, residualizer, Zres, splits, atlas=atlas_SBM, return_labels=True)

        tr_ = get_zscore_array(modelname, site,train=True, test=False, datasize=datasize, concatenateOpenBHBBIOBDBSNIP=concatenateOpenBHBBIOBDBSNIP, onlyBIOBDBSNIP=onlyBIOBDBSNIP)
        te_ = get_zscore_array(modelname, site,train=False, test=True, datasize=datasize, concatenateOpenBHBBIOBDBSNIP=concatenateOpenBHBBIOBDBSNIP, onlyBIOBDBSNIP=onlyBIOBDBSNIP)

        if SBM and include_subcorticalROI:
            model_sub= "blr_SBM_subcortical"
            tr_sub = get_zscore_array(model_sub, site, train=True, test=False, datasize=datasize)
            te_sub = get_zscore_array(model_sub, site, train=False, test=True, datasize=datasize)
            tr_ = np.concatenate((tr_, tr_sub),axis=1)
            te_ = np.concatenate((te_, te_sub),axis=1)
            if atlas_SBM=="Destrieux":
                assert tr_.shape[1]==330 # 296 Destrieux ROI + 34 subcortical ROI
                assert te_.shape[1]==330


        if verbose:
            print("tr , te ", type(tr_), np.shape(tr_), type(te_), np.shape(te_))
            print(" Train : min ",np.min(tr_), ' max ', np.max(tr_))
            print(" Test : min ",np.min(te_), ' max ', np.max(te_))

        if VBM :
            tr_ , columns_to_keep = remove_roi_extreme(tr_, roisdf, verbose = True, onlyBIOBDBSNIP=onlyBIOBDBSNIP, site=site)
            te_ = te_[:, columns_to_keep]
            if verbose : print(" Test : min ",np.min(te_), ' max ', np.max(te_))

        assert not (has_nan(tr_) or has_inf(tr_) or has_zero(tr_) or has_nan(te_) or has_inf(te_)or has_zero(te_))     

        assert not any(np.all(tr_[:, i] == 0) for i in range(tr_.shape[1])),"tr_ has a column with only zeros!"
        assert not any(np.all(te_[:, i] == 0) for i in range(te_.shape[1])),"te_ has a column with only zeros!"
        

        # get classifier
        classifier = get_classifier(classif)

        scaler_ = StandardScaler()
        tr_ = scaler_.fit_transform(tr_)
        te_ = scaler_.transform(te_)

        assert (not (has_nan(tr_) or has_inf(tr_) or has_zero(tr_) or has_nan(te_) or has_inf(te_)or has_zero(te_))  )

        classifier.fit(tr_, y_tr)
        y_pred = classifier.predict(te_)
        score_test = get_scores(classifier, te_)

        # happens only with datasize=300, MLP classifier, and ROI VBM, and only one subject of Baltimore
        while has_inf(score_test): 
            print("score test has inf value for ",classif," and ",datasize)
            contains_neg_inf = np.any(score_test == -np.inf)
            contains_pos_inf = np.any(score_test == np.inf)
            if contains_neg_inf: 
                print("score test has -inf value")
                # Replace -inf with the minimum finite value
                min_finite_value = np.min(score_test[np.isfinite(score_test)])
                score_test[score_test == -np.inf] = min_finite_value
            if contains_pos_inf: 
                print("score test has +inf value")
                # Replace +inf with the minimum finite value
                max_finite_value = np.max(score_test[np.isfinite(score_test)])
                score_test[score_test == np.inf] = max_finite_value      
        
        bacc = balanced_accuracy_score(y_te, y_pred) 
        roc_auc = roc_auc_score(y_te, score_test)
        roc_auc_list.append(roc_auc)
        bacc_list.append(bacc)
        results_dict[site]=np.array(score_test)
        metrics_dict[site] = {"roc_auc": roc_auc, "balanced-accuracy":bacc}

    if verbose:
        print(classif)
        print("roc auc list mean : ", round(100*np.mean(roc_auc_list),1))
        print("roc auc list between-site std : ", round(100*np.std(roc_auc_list),1))
        print("balanced_accuracy list mean : ", round(100*np.mean(bacc_list),1))
        print("balanced_accuracy list between-site std : ", round(100*np.std(bacc_list),1))

    str_N763= "_N763"
    if VBM : preproc = "_VBM_Neuromorphometrics"
    if SBM : 
        if include_subcorticalROI : preproc = "_SBM_with_subcortical"
        else : preproc = "_SBM_"+atlas_SBM

    create_folder_if_not_exists(os.path.join(os.getcwd(),"NormativeModeling/results_classif"))
    results_file = os.path.join(os.getcwd() ,"NormativeModeling/results_classif/zscores"+preproc+"_metrics_"+str(classif)+"_N"+str(datasize)+str_N763+str_BIOBDBSNIP+".pkl")
    save_pkl(metrics_dict, results_file )

def fill_dataframe(path, df, datasize_list, VBM=False, SBM=False, include_subcorticalROI=False, atlas_SBM="Destrieux"):
    assert not(SBM and VBM),"both preprocessings can't be used simultaneously"
    assert atlas_SBM in ["Desikan","Destrieux"], "SBM atlas has to be either Desikan or Destrieux"
 
    if VBM : preproc = "_VBM_Neuromorphometrics"
    if SBM : 
        if include_subcorticalROI : preproc = "_SBM_with_subcortical"
        else : preproc = "_SBM_"+atlas_SBM
    str_N763= "_N763"
    for classifier in CLASSIFIERS:
        for datasize in datasize_list:
            resultsVBM = path+"zscores"+preproc+"_metrics_"+str(classifier)+"_N"+str(datasize)+str_N763+".pkl"
            data = read_pkl(resultsVBM)

            for site in get_predict_sites_list():
                df["train_size_category"].append(datasize)
                df["test_roc_auc"].append(data[site]['roc_auc'])
                df["test_balanced_accuracy"].append(data[site]['balanced-accuracy'])
                df["fold-site"].append(site)
                df["classifier"].append(classifier)

                if VBM : df["feature_type"].append("zscores_VBM_ROI")
                if SBM : 
                    if include_subcorticalROI: df["feature_type"].append("zscores_SBM_ROI")
                    else : df["feature_type"].append("zscores_SBM_ROI_no_subcortical")

                if VBM : df["atlas"].append("Neuromorphometrics")
                if SBM : df["atlas"].append(atlas_SBM)

                df["dataset"].append("N763")

def get_dataframe_zscores(include_subcorticalROI=True, atlas_SBM="Destrieux"):

    results = {"train_size_category":[],"test_roc_auc": [],"test_balanced_accuracy":[],\
                "fold-site": [], "classifier": [], "feature_type":[], "atlas":[],"dataset":[]}
    
    datasize_list = TRAIN_SIZES
    
    path = os.path.join(os.getcwd(),"NormativeModeling/results_classif/")    
    
    fill_dataframe(path, results, datasize_list, VBM=True, SBM=False, include_subcorticalROI=False)
    fill_dataframe(path, results, datasize_list, VBM=False, SBM=True, include_subcorticalROI=include_subcorticalROI, atlas_SBM=atlas_SBM)
    results=pd.DataFrame(results)
    # saving to overall classification results path (not results_classif in NormativeModeling folder)
    results.to_csv(PATH_ZSCORES_CLASSIF_DF, index=None)

    return results


def read_supplementary_results(concatenateOpenBHBBIOBDBSNIP=True, onlyBIOBDBSNIP=False):
    """
        print supplementary classification results using zscores from NM with LOSO CV strategy, with either
        a WBLR trained on both OpenBHB and HC of the train sets (by fold) of BIOBD/BSNIP (concatenateOpenBHBBIOBDBSNIP=True), 
        or a WBLR trained only on the HC of the train sets (by fold) of BIOBD/BSNIO (onlyBIOBDBSNIP=True)

        prints the classification results using zscores from the NM trained on OpenBHB only as well 
    """

    assert not (onlyBIOBDBSNIP and concatenateOpenBHBBIOBDBSNIP),"two different models"
    results = {"train_size_category":[],"test_roc_auc": [],"test_balanced_accuracy":[],\
                "fold-site": [], "classifier": [], "feature_type":[], "atlas":[], "dataset":[]}
    if concatenateOpenBHBBIOBDBSNIP: str_BIOBDBSNIP="_concatenateOpenBHB_BIOBDBSNIP_HC"
    elif onlyBIOBDBSNIP : str_BIOBDBSNIP= "_onlyBIOBDBSNIP_HC"
    results_path = os.path.join(os.getcwd(),"NormativeModeling/results_classif")

    # datasize is set to max training set size for N763 dataset, which is N=700
    
    for classifier in ["L2LR","EN","svm","MLP","xgboost"]:
        fullpath = results_path+"/zscores_VBM_Neuromorphometrics_metrics_"+classifier+"_N700_N763"+str_BIOBDBSNIP+".pkl" 
        data = read_pkl(fullpath)
        for site in get_predict_sites_list():
            results["train_size_category"].append(700)
            results["classifier"].append(classifier)
            results["feature_type"].append("zscores_VBM_ROI")
            results["test_roc_auc"].append(data[site]['roc_auc'])
            results["test_balanced_accuracy"].append(data[site]['balanced-accuracy'])
            results["atlas"].append("Neuromorphometrics")
            results["dataset"].append("N763")
            results["fold-site"].append(site)
    results=pd.DataFrame(results)
    print(results)
    print("test roc auc MEAN over all LOSO folds for N=700 and N763 for NM trained on "+str_BIOBDBSNIP+"\n", \
          round(results.groupby("classifier")["test_roc_auc"].mean()*100,2))
    print("corresponding STD:\n", round(results.groupby("classifier")["test_roc_auc"].std()*100,2))
    results.to_csv(ROOT+"results_classif/zscores_classif_df_supplementary_results_NM_trained_on"+str_BIOBDBSNIP+".csv", index=None)

    OpenBHBonly_results_df = get_dataframe_zscores(include_subcorticalROI=True, atlas_SBM="Destrieux")
    OpenBHBonly_results_df=OpenBHBonly_results_df[OpenBHBonly_results_df["train_size_category"]==700]
    OpenBHBonly_results_df = OpenBHBonly_results_df[OpenBHBonly_results_df["feature_type"]=="zscores_VBM_ROI"]

    print("\n\ntest roc auc MEAN over all LOSO folds for N=700 and N763 for NM trained on OpenBHB data only (results not in supplementary but in main paper)\n", \
          round(OpenBHBonly_results_df.groupby("classifier")["test_roc_auc"].mean()*100,2))
    print("corresponding STD:\n", round(OpenBHBonly_results_df.groupby("classifier")["test_roc_auc"].std()*100,2))


def compute_zscores_and_classify_OpenBHB_models():
    """paper results: z-scores from the normative models trained on OpenBHB only (04), then classification from the z-scores"""
    feature_sets = [ # (arguments, normative model name)
        (dict(VBM=True), "blr_VBM_Neuromorphometrics"),
        (dict(SBM=True, atlas_SBM="Destrieux"), "blr_SBM_Destrieux"),
        (dict(SBM=True, SBM_subcortical=True, atlas_SBM="Destrieux"), "blr_SBM_subcortical"),
    ]
    for datasize in TRAIN_SIZES:
        for fs, modelname in feature_sets:
            # 1) response and covariate files, 2) B-spline basis of age, 3) z-scores of the classification train and test sets
            create_resp_cov_BIOBDBSNIP(datasize=datasize, **fs)
            create_bspline_basis_BIOBDBSNIP(datasize=datasize, **fs)
            run_predictions_on_LOSO_BIOBDBSNIP_rois(modelname=modelname, datasize=datasize, **fs)

    # 4) classification from the z-scores (SBM: Destrieux z-scores + subcortical z-scores)
    for classif in CLASSIFIERS:
        for datasize in TRAIN_SIZES:
            run_classification(classif=classif, VBM=True, datasize=datasize)
            run_classification(classif=classif, VBM=False, SBM=True, include_subcorticalROI=True, atlas_SBM="Destrieux", datasize=datasize)

    # 5) dataframe of all results (read by 60_create_big_df.py)
    get_dataframe_zscores(include_subcorticalROI=True, atlas_SBM="Destrieux")

def compute_zscores_and_classify_BIOBDBSNIP_HC_models(concatenateOpenBHBBIOBDBSNIP=True):
    """
    not in the paper: same, for the VBM ROI normative models trained with the BIOBD-BSNIP HC of each LOSO-CV fold (04),
    concatenated with OpenBHB (concatenateOpenBHBBIOBDBSNIP=True) or alone (False), at maximum training set size only
    """
    onlyBIOBDBSNIP = not concatenateOpenBHBBIOBDBSNIP
    run_predictions_on_LOSO_BIOBDBSNIP_rois(VBM=True, datasize=700, concatenateOpenBHBBIOBDBSNIP=concatenateOpenBHBBIOBDBSNIP,
                                            onlyBIOBDBSNIP=onlyBIOBDBSNIP)
    for classif in CLASSIFIERS:
        run_classification(classif=classif, VBM=True, datasize=700, concatenateOpenBHBBIOBDBSNIP=concatenateOpenBHBBIOBDBSNIP,
                           onlyBIOBDBSNIP=onlyBIOBDBSNIP)
    read_supplementary_results(concatenateOpenBHBBIOBDBSNIP=concatenateOpenBHBBIOBDBSNIP, onlyBIOBDBSNIP=onlyBIOBDBSNIP)

def main():
    compute_zscores_and_classify_OpenBHB_models()

    run_models_with_BIOBDBSNIP_HC = False # set to True to also evaluate the models trained with BIOBD-BSNIP HC (not in the paper)
    if run_models_with_BIOBDBSNIP_HC:
        compute_zscores_and_classify_BIOBDBSNIP_HC_models(concatenateOpenBHBBIOBDBSNIP=True)
        compute_zscores_and_classify_BIOBDBSNIP_HC_models(concatenateOpenBHBBIOBDBSNIP=False)

if __name__ == '__main__':
    main()
