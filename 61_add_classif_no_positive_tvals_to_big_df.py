import numpy as np, pandas as pd
from utils import read_pkl, get_predict_sites_list


PATH="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/results_classif/classif_without_roi_positive_tvals_from_stats_univ/"

df = pd.read_csv("df_all_03_02_2026.csv")
print(df)

classif_names = ["EN","MLP","svm","xgboost","L2LR"]
sizes = [75, 150, 200, 300, 400, 450, 500, 600, 700]
df_col_names = ['train_set_size', 'test_ROCAUC', 'test_BACC', 'fold', 'classifier', 'feature_type', 'atlas', 'morphometry', 'granularity', 'NormativeModeling_preprocessing']
list_sites = get_predict_sites_list()

new_rows = []

for classif_name in classif_names:
    for idx_size in range(9):
        classif_file_sbm = f"{classif_name}_N{idx_size}_Destrieux_SBM_ROI_N763.pkl"
        classif_file_vbm = f"{classif_name}scores_tr_te_N763_train_size_N{idx_size}_vbmroi_no_Pallidums_no_Putamens.pkl"
        data_sbm = read_pkl(PATH+"SBM_ROI/"+classif_file_sbm)
        data_vbm = read_pkl(PATH+"VBM_ROI/"+classif_file_vbm)
        for site in list_sites:
            # VBM
            new_rows.append({
                "train_set_size": sizes[idx_size],
                "NormativeModeling_preprocessing": "no",
                "atlas": "Neuromorphometrics_no_Positives",
                "morphometry": "VBM",
                "granularity": "ROI",
                "feature_type": "VBM_ROI",
                "classifier": classif_name,
                "fold": site,
                "test_ROCAUC": data_vbm[site]["roc_auc"],
                "test_BACC": data_vbm[site]["balanced-accuracy"],
            })
            # SBM
            new_rows.append({
                "train_set_size": sizes[idx_size],
                "NormativeModeling_preprocessing": "no",
                "atlas": "Destrieux_no_Positives",
                "morphometry": "SBM",
                "granularity": "ROI",
                "feature_type": "SBM_ROI",
                "classifier": classif_name,
                "fold": site,
                "test_ROCAUC": data_sbm[site]["roc_auc"],
                "test_BACC": data_sbm[site]["balanced-accuracy"],
            })

df_new = pd.DataFrame(new_rows, columns=df_col_names)
print(df_new)
print("9 x 5 x 12 x 2 ", 9*5*12*2)
df_all = pd.concat([df, df_new], ignore_index=True)
print(df_all)

df_all.to_csv("df_all_08_03_2026.csv", index=False)
df_all.to_excel("df_all_08_03_2026.xlsx", index=False)
print(f"Saved {len(df_new)} new rows. Total: {len(df_all)} rows.")