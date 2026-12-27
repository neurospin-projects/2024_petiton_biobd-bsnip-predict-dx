"""
Univariate statistics on VBM and SBM ROI measures. For each ROI, fits
ROI ~ dx + sex + age + site (OLS) and saves the t- and p-values. Then lists the ROIs
with a positive diagnosis effect (uncorrected p < 0.05), which are removed to build
the "conservative GM reduction-only dataset".

Paper:     Methods ("Neuroimaging features"), Table S5
Inputs:    VBM_ROI_allfolds_280725.csv, SBM_ROI_Destrieux_allfolds_280725.csv (00_create_dfROI.py)
Outputs:   reports/results_stats/df_stats_univ_vbm_roi.csv, df_stats_univ_sbm_roi.csv
Run after: 00_create_dfROI.py
"""

import re
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from utils import get_predict_sites_list, remove_zeros

ROOT="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/"
DATA_DIR=ROOT+"data/processed/"
ROI_VBM_FILE = DATA_DIR+"VBM_ROI_allfolds_280725.csv"
ROI_SBM_FILE_Destrieux = DATA_DIR+"SBM_ROI_Destrieux_allfolds_280725.csv"

# outputs
RESULTSFOLDER=ROOT+"reports/results_stats/"

def sanitize_roi_name(name: str):
    """
    make column names safe to use in a statsmodels formula:
      - replace '-' and '+' with '_'
      - replace any remaining non-alphanumeric/underscore characters with '_'
      - collapse consecutive underscores, strip leading/trailing ones
      - start ROI names with 'roi_' so the name never starts with a digit (which happens for some ventricle ROI names)
    """
    safe = re.sub(r"[-+]", "_", name)      # - and + to _
    safe = re.sub(r"[^\w]", "_", safe)     # any other non-word char to _
    safe = re.sub(r"_+", "_", safe)        # collapse consecutive underscores
    safe = safe.strip("_")                 # strip leading/ending underscores
    safe = "roi_" + safe                   # always start with "roi_"
    return safe



def compute_statistics(df, list_rois, alpha=0.05, method="bonferroni", verbose=False):
    """computes OLS statistics and returns a dataframe of all p- and t- values
    for each model covariate (age, sex, site, diagnostic 'dx').
    Fits OLS (roi ~ C(dx) + C(sex) + age_centered + C(site)) for each ROI.
    Returns a long dataframe: Region | Regressor | T | P | Pcorr"""

    original_to_safe = {orig: sanitize_roi_name(orig) for orig in list_rois}
    safe_to_original = {v: k for k, v in original_to_safe.items()}

    df = df.rename(columns=original_to_safe)
    df["age_centered"] = df["age"] - df["age"].mean()

    regressor_map = {"dx": "C(dx)[T.1]", "sex": "C(sex)[T.male]", "age": "age_centered"}
    collected = {reg: {"rois": [], "tvals": [], "pvals": []} for reg in regressor_map}

    print(f"Fitting models for {len(list_rois)} ROIs ...")
    for safe_roi in original_to_safe.values():
        original_roi = safe_to_original[safe_roi]
        try:
            model = smf.ols(f"{safe_roi} ~ C(dx) + C(sex) + age_centered + C(site)", data=df).fit()
            for reg, key in regressor_map.items():
                collected[reg]["rois"].append(original_roi)
                collected[reg]["tvals"].append(model.tvalues[key])
                collected[reg]["pvals"].append(model.pvalues[key])
        except Exception as e:
            print(f"  Warning: model failed for '{safe_roi}': {e}")

    rows = []
    for reg, data in collected.items():
        _, pvals_corrected, _, _ = multipletests(data["pvals"], alpha=alpha, method=method)
        for roi, t, p, p_corr in zip(data["rois"], data["tvals"], data["pvals"], pvals_corrected):
            rows.append({"Region": roi, "Regressor": reg, "T": t, "P": p, "Pcorr": p_corr})

    stats = pd.DataFrame(rows)
    if verbose:
        print(stats.head(9).to_string(index=False))
    return stats



def get_significant_positive_rois(stats, preproc="vbm", alpha=0.05, corrected=False):
    """
    Returns a list of ROIs with a significantly positive dx effect.

    Parameters
    ----------
    stats     : dataframe output of compute_statistics (Region | Regressor | T | P | Pcorr)
    preproc   : "vbm" (filters to _GM_Vol ROIs only) or "sbm" (all ROIs)
    alpha     : significance threshold (default: 0.05)
    corrected : if True, uses Pcorr; if False, uses uncorrected P (default: False)
    """
    dx_stats = stats[stats["Regressor"] == "dx"]

    if preproc == "vbm":
        dx_stats = dx_stats[dx_stats["Region"].str.endswith("_GM_Vol")]

    p_col = "Pcorr" if corrected else "P"

    significant_positive = dx_stats[
        (dx_stats[p_col] < alpha) & (dx_stats["T"] > 0)
    ]["Region"].tolist()

    print(f"ROIs tested: {len(dx_stats)}")
    print(f"Significant positive ({'corrected' if corrected else 'uncorrected'}, alpha={alpha}): {len(significant_positive)}")

    return significant_positive


def compute_and_save_univariate_stats():
    # load ROI dataframes 
    # VBM
    df_vbm_roi = pd.read_csv(ROI_VBM_FILE)
    df_vbm_roi = remove_zeros(df_vbm_roi)
    list_rois_vbm = [r for r in df_vbm_roi.columns if r.endswith("_CSF_Vol") or r.endswith("_GM_Vol")]
    assert len(list_rois_vbm)==280, "there should be 280 rois"
    df_vbm_roi = df_vbm_roi[df_vbm_roi["SBMandVBM"]]

    # SBM
    df_sbm_roi = pd.read_csv(ROI_SBM_FILE_Destrieux)
    list_cols = list(df_sbm_roi.columns)
    list_lrn_curv_splits = ["lrn_curv_x"+str(i)+"_"+site for i in range(8) for site in get_predict_sites_list()]
    list_lrn_curv_splits = list_lrn_curv_splits+["lrn_curv_x8"]
    other_elements = ["participant_id","session","age","sex","site","TIV","dx"] +list_lrn_curv_splits
    list_rois_sbm = [r for r in list_cols if r not in other_elements]
    added_sub = 34 # 34 for each ROI type (area and cortical thickness) for both hemispheres
    assert len(list_rois_sbm) == 296 + added_sub

    print("VBM ROI (Neuromorphometrics) df \n", df_vbm_roi[list_rois_vbm+["participant_id","age","sex","site","dx"]])
    print("SBM ROI (Destrieux with 34 FreeSurfer subcortical ROIs) df \n", df_sbm_roi[list_rois_sbm+["participant_id","age","sex","site","dx"]])

    df_res_vbm = compute_statistics(df_vbm_roi, list_rois_vbm, verbose=False)
    print(df_res_vbm)
    df_res_vbm.to_csv(RESULTSFOLDER + "df_stats_univ_vbm_roi.csv", index=False)

    df_res_sbm = compute_statistics(df_sbm_roi, list_rois_sbm, verbose=False)
    print(df_res_sbm)
    df_res_sbm.to_csv(RESULTSFOLDER + "df_stats_univ_sbm_roi.csv", index=False)


def main():
    compute_and_save_univariate_stats()

    df_res_vbm = pd.read_csv(RESULTSFOLDER+"df_stats_univ_vbm_roi.csv")
    df_res_sbm = pd.read_csv(RESULTSFOLDER+"df_stats_univ_sbm_roi.csv")

    significant_positive_vbm = get_significant_positive_rois(df_res_vbm)
    print("vbm :",significant_positive_vbm) # ['lPal_GM_Vol', 'rPal_GM_Vol', 'lPut_GM_Vol', 'rPut_GM_Vol']

    significant_positive_sbm = get_significant_positive_rois(df_res_sbm, preproc="sbm")
    print("sbm :",significant_positive_sbm) 
    # ['lh_S_intrapariet_and_P_trans_area', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent', '3rd-Ventricle', '4th-Ventricle', 'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-choroid-plexus']


if __name__=="__main__":
    main()