"""
Vertex-wise SBM classification of BD vs HC with 5 classifiers (SVM-RBF, EN, L2LR, MLP, XGBoost),
LOSO-CV and 9 training set sizes. Features: cortical thickness, curvature and sulcal depth of both
hemispheres, downsampled to icosahedral order 5 (10,242 vertices per hemisphere, 61,452 features).
Features are residualized on site, age and sex, then standardized.

Paper:     Tables S2 to S4, S6, S11 (SBM vertex-wise L2LR), Fig. 1 A1, B2; scores used by the combiner (30)
Inputs:    surface-lh_data.npy, surface-rh_data.npy, metadata.tsv (data_preparation/create_npyfiles...),
           dict_splits_test_all_trainset_sizes_N763.pkl (03)
Outputs:   results_classif/classifSBM/<classifier>_N<size>_SBM_vertexwise_N763.pkl
Run after: 03_create_splits_dict_classif_SBM_vertexwise_N763.py
"""

from utils import get_predict_sites_list, get_classifier, get_scores, save_pkl, read_pkl

import numpy as np, gc, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import sys, os, argparse
from tqdm import tqdm
from deep_learning_sbm.data_transforms import create_initial_transforms
sys.path.append('/neurospin/signatures/temp_sara/')
from pylearn_mulm.mulm.residualizer import Residualizer



MODALITIES_SBM_VERTEXWISE = ["surface-lh_data", "surface-rh_data"]
DATA_DIR_SBM_VERTEXWISE= "/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/data/processed/"
SPLITS_DICT_SBM_VERTEXWISE="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/dict_splits_test_all_trainset_sizes_N763.pkl"

# outputs
RESULTSFOLDER="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/results_classif/classifSBM/"

TRAIN_SIZES = [75, 150, 200, 300, 400, 450, 500, 600, 700] # training set sizes (N=763 participants)
CLASSIFIERS = ["svm", "MLP", "EN", "L2LR", "xgboost"]

def get_all_data(verbose=False):
    data_dict = {}
    metadata = pd.read_csv(DATA_DIR_SBM_VERTEXWISE + "metadata.tsv", sep="\t")
    for mod in MODALITIES_SBM_VERTEXWISE:
        data_path = os.path.join(DATA_DIR_SBM_VERTEXWISE, f"{mod}.npy")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        print(f"Loading {data_path}...")
        all_data = np.load(data_path)  # Shape: (n_subjects, n_vertices, n_metrics) =  (763, 163842, 3)
        data_dict[mod] = all_data
        print(f"Loaded {mod}: {all_data.shape}")

    # apply transforms to data, otherwise the nb of parameters is too huge
    data = {}
    initial_transform = create_initial_transforms()
    for mod, d in data_dict.items():
        if verbose: print(f"Applying initial transform to {mod}: {d.shape} -> ", end="") # shape now is (763, 3, 10242)
        # Apply initial transform to full data, then subset
        transformed_data = initial_transform(d)  # (n_subjects, n_metrics, n_vertices_downsampled)
        data[mod] = transformed_data  
        if verbose: print(f"{data[mod].shape}")

    # concatenate left and right hemispheres (763, 3, 20484)
    big_array_lh_rh=np.concatenate([data[MODALITIES_SBM_VERTEXWISE[0]], data[MODALITIES_SBM_VERTEXWISE[1]]], axis=2)
    n_subjects, n_metrics, n_vertices_downsampled = np.shape(big_array_lh_rh) 
    # flatten to get all metrics ("thickness", "curv", "sulc") in one dimension
    big_array_lh_rh_flat = big_array_lh_rh.reshape(n_subjects, n_metrics*n_vertices_downsampled)
    if verbose: print(big_array_lh_rh_flat.shape) # (763, 61452) for max train set size

    # rows of big_array_lh_rh_flat are in the same order as the participants in metadata
    return metadata, big_array_lh_rh_flat

def load_images(site, data_arr, metadata, datasize = 700, verbose=False):
    """
        site : (str) LOSO-CV site/fold. must be "Baltimore", "Boston", "Dallas",
                 "Detroit", "Hartford", "mannheim", "creteil", "udine", "galway", "pittsburgh", "grenoble", or "geneve".
        data_arr : (np array) vertex-wise SBM features of all participants (n_subjects, 61452),
                with rows in the same order as metadata
        metadata : (df) participant_id, age, sex, site and dx of all participants
        datasize : (int) approximate size of the training dataset (it varies depending on the LOSO-CV site as the test set is fixed)
                must be a value in list [75, 150, 200, 300, 400, 450, 500, 600, 700]

    """
    
    assert site in get_predict_sites_list()," wrong LOSO-CV site name!"
    list_datasizes = TRAIN_SIZES
    assert datasize in list_datasizes, "wrong training data size!"

    if verbose: print("np.shape metadata",np.shape(metadata))
    split_data = read_pkl(SPLITS_DICT_SBM_VERTEXWISE)
    traindata_size_idx = list_datasizes.index(datasize)
    if verbose : print("traindata_size ",traindata_size_idx)
    split_key = site + "_" + str(traindata_size_idx)
    indices_tr, indices_te = split_data[split_key]["train"], split_data[split_key]["test"]
    metadata_tr = metadata.iloc[indices_tr].reset_index(drop=True)
    metadata_te = metadata.iloc[indices_te].reset_index(drop=True)

    participant_id_tr = metadata_tr["participant_id"].values
    participant_id_te = metadata_te["participant_id"].values
    
    y_train = metadata_tr["dx"].values.astype(int)
    y_test = metadata_te["dx"].values.astype(int)

    all_labels = metadata.iloc[indices_tr+indices_te]["dx"].values.astype(int)
    if verbose:
        print(f"Dataset initialized with {len(all_labels)} samples")
        print(f"Label distribution: {np.bincount(all_labels)}") 

    X_train = data_arr[indices_tr]
    X_test = data_arr[indices_te]

    if verbose: 
        print("X_train",np.shape(X_train), type(X_train))
        print("X_test",np.shape(X_test), type(X_test))

    # prepare residualizer for residualization on age, sex, and site 
    formula_res, formula_full = "site + age + sex", "site + age + sex + dx"
    if datasize==700: assert len(metadata)==len(indices_tr)+len(indices_te)
    residualizer = Residualizer(data=metadata, formula_res=formula_res, formula_full=formula_full)
    Zres = residualizer.get_design_mat(metadata)

    Zres_tr = Zres[indices_tr]
    Zres_te = Zres[indices_te]
                     
    gc.collect()

    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test, \
            "Zres_tr":Zres_tr, "Zres_te": Zres_te, "residualizer":residualizer, "participant_id_tr":participant_id_tr, \
                "participant_id_te":participant_id_te}


def classif_vertexwise_SBM(classif="svm", datasize=700, save=False):
    assert classif in CLASSIFIERS
    metadata, data_arr = get_all_data()
    
    assert datasize in TRAIN_SIZES, "wrong training dataset size!"
    
    print("training dataset approximate size :", datasize)

    roc_auc_list, bacc_list = [],[] 
    metrics_dict = dict()
    list_sites = get_predict_sites_list()

    for site in tqdm(list_sites, desc=f"Processing sites ({classif})"): 

        # load images for current site and training dataset size
        dict_variables = load_images(site, data_arr, metadata, datasize)
        X_train, X_test = dict_variables["X_train"], dict_variables["X_test"]
        y_train, y_test = dict_variables["y_train"], dict_variables["y_test"]
        Zres_tr, Zres_te = dict_variables["Zres_tr"], dict_variables["Zres_te"]
        ids_tr, ids_te = dict_variables["participant_id_tr"], dict_variables["participant_id_te"]
        residualizer = dict_variables["residualizer"]
        
        print(" site : ", site)
       

        # get classifier
        classifier = get_classifier(classif)

        # fit residualizer
        residualizer.fit(X_train, Zres_tr)
        X_train = residualizer.transform(X_train, Zres_tr)
        X_test = residualizer.transform(X_test, Zres_te)

        # fit scaler
        scaler_ = StandardScaler()
        X_train = scaler_.fit_transform(X_train)
        X_test = scaler_.transform(X_test)

        classifier.fit(X_train, y_train)
        # sanity check (uncomment to use): with randomly permuted training labels, the classifier should
        # perform at chance level (ROC-AUC around 50%), which confirms there is no information leakage
        # classifier.fit(X_train, np.random.permutation(y_train))
        y_pred = classifier.predict(X_test)
        y_pred_tr = classifier.predict(X_train)
        
        # get classification scores for current classifier
        score_test = get_scores(classifier, X_test)  
        score_train = get_scores(classifier, X_train)  
        
        bacc = balanced_accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, score_test)
        roc_auc_list.append(roc_auc)
        bacc_list.append(bacc)

        metrics_dict[site]={"roc_auc": roc_auc, "balanced-accuracy":bacc, "y_pred_te":y_pred, "y_pred_tr": y_pred_tr, "score_test":score_test,\
                              "score_train":score_train, "y_train":y_train, "y_test" :y_test, "participant_ids_tr":ids_tr, "participant_ids_te":ids_te}
        
        if hasattr(classifier, "predict_proba"):
            y_proba = classifier.predict_proba(X_test)
            y_proba_tr = classifier.predict_proba(X_train)
            metrics_dict[site]["probas_test"]= y_proba[:, 1] #probas of class 1
            metrics_dict[site]["probas_train"]= y_proba_tr[:, 1] #probas of class 1

        print(site, " roc auc : ", round(100*roc_auc,2),"  balanced accuracy :", round(100*bacc,2))

    print("classification model : ", classif)
    print("mean roc auc over all sites : ",round(np.mean(roc_auc_list)*100,3))
    print("mean balanced accuracy over all sites : ",round(np.mean(bacc_list)*100,3))

    metrics_dict["mean over all sites"] = {"roc_auc": np.mean(roc_auc_list), "balanced-accuracy":np.mean(bacc_list)}

    if save:
        results_file = RESULTSFOLDER+classif+"_N"+str(datasize)+"_SBM_vertexwise_N763.pkl"
        print("\nsaving classification results ...")
        save_pkl(metrics_dict, results_file)


def main():
    parser = argparse.ArgumentParser()
    # training set size and classifier: by default, all training set sizes and all classifiers are run
    parser.add_argument("--datasize", type=int, choices = TRAIN_SIZES, help="training set size (default: all sizes)")
    parser.add_argument("--model", type=str, choices = CLASSIFIERS, help="classifier (default: all classifiers)")
    keyboard_args = parser.parse_args()

    classifiers = [keyboard_args.model] if keyboard_args.model else CLASSIFIERS
    sizes = [keyboard_args.datasize] if keyboard_args.datasize else TRAIN_SIZES
    for classif in classifiers:
        for size in sizes:
            classif_vertexwise_SBM(classif=classif, datasize=size, save=True)

if __name__ == '__main__':
    main()
