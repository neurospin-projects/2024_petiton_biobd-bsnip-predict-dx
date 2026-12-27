# Utility function to describe categorical factors in a DataFrame
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import scipy.stats as stats

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)  # or a large value, e.g. 1000
pd.set_option('display.max_colwidth', None)

# %% Utils
def describe_factors(data):
    """
    Returns a DataFrame with a multi-index (factor, level) and a count column.
    Only categorical/object columns are considered as factors.
    """
    factors = data.select_dtypes(include=['category', 'object']).columns
    records = []
    for factor in factors:
        counts = data[factor].value_counts(dropna=False)
        for level, count in counts.items():
            records.append((factor, level, count))
    df_out = pd.DataFrame(records, columns=['factor', 'level', 'count'])
    df_out = df_out.set_index(['factor', 'level'])
    return df_out

def anova_with_eta_squared(model):
    """
    Compute Type II ANOVA with Eta-squared (η²) and Partial Eta-squared (ηₚ²).

    - Eta-squared (η²): proportion of total variance explained by each effect.
    - Partial eta-squared (ηₚ²): proportion of variance explained by an effect
      after controlling for the other effects.

    Parameters:
    -----------
    model : statsmodels.regression.linear_model.RegressionResultsWrapper
        A fitted OLS model from statsmodels.

    Returns:
    --------
    pd.DataFrame
        ANOVA table augmented with Eta-squared and Partial Eta-squared.
    """
    # Type II ANOVA table
    anova_table = sm.stats.anova_lm(model, typ=2)

    # Sum of squares
    ss_residual = anova_table.loc["Residual", "sum_sq"]
    ss_total = anova_table["sum_sq"].sum()

    # Effect sizes
    anova_table["Eta_Squared"] = anova_table["sum_sq"] / ss_total
    anova_table["Partial_Eta_Squared"] = (
        anova_table["sum_sq"] / (anova_table["sum_sq"] + ss_residual)
    )

    # Partial eta-squared not defined for residuals
    anova_table.loc["Residual", "Partial_Eta_Squared"] = float("nan")

    return anova_table


def paired_ttest(df, pair_cols, condition_col, levels, value_col='test_ROCAUC'):
    """
    Perform a paired (dependent) t-test between two levels of a categorical condition.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing the measurements.
    pair_cols : list[str]
        Columns that define matching rows (e.g. ['site', 'size', 'classifier', 'granularity']).
    condition_col : str
        Column name containing the condition with two levels to compare.
    levels : list[str]
        Two values in `condition_col` to contrast, e.g. ['VBM', 'SBM'].
    value_col : str
        Column with the numeric measurement to compare (default 'test_ROCAUC').

    Returns
    -------
    dict
        Dictionary with keys: "Mean difference", "Standard deviation of differences",
        "T-statistic", "P-value".
    """
    if len(levels) != 2:
        raise ValueError("levels must be a list of two values")

    lvl_a, lvl_b = levels

    # select and index by pairing columns
    a = df[df[condition_col] == lvl_a].set_index(pair_cols)[value_col]
    b = df[df[condition_col] == lvl_b].set_index(pair_cols)[value_col]

    # align indices to keep only matched pairs
    common_idx = a.index.intersection(b.index)
    if len(common_idx) == 0:
        raise ValueError("No matched pairs found for the provided pairing columns and levels")

    a = a.loc[common_idx].sort_index()
    b = b.loc[common_idx].sort_index()

    diffs = (a - b).values

    t_stat, p_val = stats.ttest_1samp(diffs, popmean=0)

    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1) if diffs.size > 1 else float('nan')

    return {
        "Contrast": f"{lvl_a} - {lvl_b}",
        "Mean difference": float(mean_diff),
        "Standard deviation of differences": float(std_diff),
        "T-statistic": float(t_stat),
        "P-value": float(p_val),
    }

def fix_data(data):

    data.rename(columns={'fold': 'Site', 'train_set_size': 'Size',
                        'morphometry': 'Morphometry', 'granularity': 'Granularity',
                        'classifier': 'Classifier', 'atlas': 'Atlas'}, inplace=True)
    data.Granularity = data.Granularity.replace({'voxel': 'voxel-vertex', 'vertex': 'voxel-vertex'})#, inplace=True)

    # Map Atlas names to Subcortical labels (preserve NaN for missing Atlas)
    subc_map = {
        'Neuromorphometrics': 'Neuromorphometrics',
        'Destrieux_no_subcortical_regions': 'no',
        'Destrieux_7subcortical_regions': '7 ROIs',
        'Desikan': '17 ROIs',
        'Destrieux': '17 ROIs',
        'Desikan_7subcortical_regions': '7 ROIs',
        'Desikan_no_subcortical_regions': 'no',
    }

    data['Subcortical'] = data['Atlas'].map(subc_map)

    # Simplify Atlas names by removing subcortical region suffixes
    atlas_map = {
        'Destrieux_no_subcortical_regions': 'Destrieux',
        'Destrieux_7subcortical_regions': 'Destrieux',
        'Desikan_no_subcortical_regions': 'Desikan',
        'Desikan_7subcortical_regions': 'Desikan',
    }

    data['Atlas'] = data['Atlas'].replace(atlas_map)

    return data

# %% Load data

# data = pd.read_csv("data/df_all_03_02_2026.csv")
data = pd.read_csv("data/processed/df_all_08_03_2026.csv")
data = fix_data(data)

# Exclude unwanted Atlas values
data = data[~data.Atlas.isin(['Neuromorphometrics_no_Positives', 'Destrieux_no_Positives'])]


print(data.columns)
#print(data.feature_type.unique().tolist())
print(data.Morphometry.unique().tolist())
#print(data.Classifier.unique().tolist())
print(data.Atlas.unique().tolist())
print(data.Granularity.unique())
print(data.Subcortical.unique())

"""
Index(['Size', 'test_ROCAUC', 'test_BACC', 'Site', 'Classifier', 'feature_type', 'Atlas', 'Morphometry', 'Granularity', 'NormativeModeling_preprocessing', 'Subcortical'], dtype='object')
['VBM_ROI', 'SBM_ROI_no_subcortical', 'SBM_ROI_7subROI', 'SBM_ROI', 'L2LR_VBM_voxelwise', 'L2LR_SBM_vertexwise', 'EN_VBM_voxelwise', 'EN_SBM_vertexwise', 'MLP_VBM_voxelwise', 'MLP_SBM_vertexwise', 'xgboost_VBM_voxelwise', 'xgboost_SBM_vertexwise', 'SVM_VBM_voxelwise', 'SVM_SBM_vertexwise', 'TL_VBM_voxelwise', 'TL_SBM_vertexwise', 'RIDL_VBM_voxelwise', 'RIDL_SBM_vertexwise', '5DETL_VBM_voxelwise_combination0', '5DETL_SBM_vertexwise_combination0', '5DERIDL_VBM_voxelwise_combination0', '5DERIDL_SBM_vertexwise_combination0', '5DETL_VBM_voxelwise_combination1', '5DETL_SBM_vertexwise_combination1', '5DERIDL_VBM_voxelwise_combination1', '5DERIDL_SBM_vertexwise_combination1', '5DETL_VBM_voxelwise_combination2', '5DETL_SBM_vertexwise_combination2', '5DERIDL_VBM_voxelwise_combination2', '5DERIDL_SBM_vertexwise_combination2', '5DETL_VBM_voxelwise_combination3', '5DETL_SBM_vertexwise_combination3', '5DERIDL_VBM_voxelwise_combination3', '5DERIDL_SBM_vertexwise_combination3', '5DETL_VBM_voxelwise_combination4', '5DETL_SBM_vertexwise_combination4', '5DERIDL_VBM_voxelwise_combination4', '5DERIDL_SBM_vertexwise_combination4', '5DETL_VBM_voxelwise_combination5', '5DETL_SBM_vertexwise_combination5', '5DERIDL_VBM_voxelwise_combination5', '5DERIDL_SBM_vertexwise_combination5', '5DETL_VBM_voxelwise_combination6', '5DETL_SBM_vertexwise_combination6', '5DERIDL_VBM_voxelwise_combination6', '5DERIDL_SBM_vertexwise_combination6', '5DETL_VBM_voxelwise_combination7', '5DETL_SBM_vertexwise_combination7', '5DERIDL_VBM_voxelwise_combination7', '5DERIDL_SBM_vertexwise_combination7', '5DETL_VBM_voxelwise_combination8', '5DETL_SBM_vertexwise_combination8', '5DERIDL_VBM_voxelwise_combination8', '5DERIDL_SBM_vertexwise_combination8', '5DETL_VBM_voxelwise_combination9', '5DETL_SBM_vertexwise_combination9', '5DERIDL_VBM_voxelwise_combination9', '5DERIDL_SBM_vertexwise_combination9', '5DETL_VBM_voxelwise_combination10', '5DETL_SBM_vertexwise_combination10', '5DERIDL_VBM_voxelwise_combination10', '5DERIDL_SBM_vertexwise_combination10', '5DETL_VBM_voxelwise_combination11', '5DETL_SBM_vertexwise_combination11', '5DERIDL_VBM_voxelwise_combination11', '5DERIDL_SBM_vertexwise_combination11', '5DETL_VBM_voxelwise_combination12', '5DETL_SBM_vertexwise_combination12', '5DERIDL_VBM_voxelwise_combination12', '5DERIDL_SBM_vertexwise_combination12', '5DETL_VBM_voxelwise_combination13', '5DETL_SBM_vertexwise_combination13', '5DERIDL_VBM_voxelwise_combination13', '5DERIDL_SBM_vertexwise_combination13', '5DETL_VBM_voxelwise_combination14', '5DETL_SBM_vertexwise_combination14', '5DERIDL_VBM_voxelwise_combination14', '5DERIDL_SBM_vertexwise_combination14', '5DETL_VBM_voxelwise_combination15', '5DETL_SBM_vertexwise_combination15', '5DERIDL_VBM_voxelwise_combination15', '5DERIDL_SBM_vertexwise_combination15', '5DETL_VBM_voxelwise_combination16', '5DETL_SBM_vertexwise_combination16', '5DERIDL_VBM_voxelwise_combination16', '5DERIDL_SBM_vertexwise_combination16', '5DETL_VBM_voxelwise_combination17', '5DETL_SBM_vertexwise_combination17', '5DERIDL_VBM_voxelwise_combination17', '5DERIDL_SBM_vertexwise_combination17', '5DETL_VBM_voxelwise_combination18', '5DETL_SBM_vertexwise_combination18', '5DERIDL_VBM_voxelwise_combination18', '5DERIDL_SBM_vertexwise_combination18', '5DETL_VBM_voxelwise_combination19', '5DETL_SBM_vertexwise_combination19', '5DERIDL_VBM_voxelwise_combination19', '5DERIDL_SBM_vertexwise_combination19', '5DETL_VBM_voxelwise_combination20', '5DETL_SBM_vertexwise_combination20', '5DERIDL_VBM_voxelwise_combination20', '5DERIDL_SBM_vertexwise_combination20', '5DETL_VBM_voxelwise_combination21', '5DETL_SBM_vertexwise_combination21', '5DERIDL_VBM_voxelwise_combination21', '5DERIDL_SBM_vertexwise_combination21', '5DETL_VBM_voxelwise_combination22', '5DETL_SBM_vertexwise_combination22', '5DERIDL_VBM_voxelwise_combination22', '5DERIDL_SBM_vertexwise_combination22', '5DETL_VBM_voxelwise_combination23', '5DETL_SBM_vertexwise_combination23', '5DERIDL_VBM_voxelwise_combination23', '5DERIDL_SBM_vertexwise_combination23', '5DETL_VBM_voxelwise_combination24', '5DETL_SBM_vertexwise_combination24', '5DERIDL_VBM_voxelwise_combination24', '5DERIDL_SBM_vertexwise_combination24', '5DETL_VBM_voxelwise_combination25', '5DETL_SBM_vertexwise_combination25', '5DERIDL_VBM_voxelwise_combination25', '5DERIDL_SBM_vertexwise_combination25', '5DETL_VBM_voxelwise_combination26', '5DETL_SBM_vertexwise_combination26', '5DERIDL_VBM_voxelwise_combination26', '5DERIDL_SBM_vertexwise_combination26', '5DETL_VBM_voxelwise_combination27', '5DETL_SBM_vertexwise_combination27', '5DERIDL_VBM_voxelwise_combination27', '5DERIDL_SBM_vertexwise_combination27', '5DETL_VBM_voxelwise_combination28', '5DETL_SBM_vertexwise_combination28', '5DERIDL_VBM_voxelwise_combination28', '5DERIDL_SBM_vertexwise_combination28', '5DETL_VBM_voxelwise_combination29', '5DETL_SBM_vertexwise_combination29', '5DERIDL_VBM_voxelwise_combination29', '5DERIDL_SBM_vertexwise_combination29', '5DETL_VBM_voxelwise_combination30', '5DETL_SBM_vertexwise_combination30', '5DERIDL_VBM_voxelwise_combination30', '5DERIDL_SBM_vertexwise_combination30', '5DETL_VBM_voxelwise_combination31', '5DETL_SBM_vertexwise_combination31', '5DERIDL_VBM_voxelwise_combination31', '5DERIDL_SBM_vertexwise_combination31', '5DETL_VBM_voxelwise_combination32', '5DETL_SBM_vertexwise_combination32', '5DERIDL_VBM_voxelwise_combination32', '5DERIDL_SBM_vertexwise_combination32', '5DETL_VBM_voxelwise_combination33', '5DETL_SBM_vertexwise_combination33', '5DERIDL_VBM_voxelwise_combination33', '5DERIDL_SBM_vertexwise_combination33', '5DETL_VBM_voxelwise_combination34', '5DETL_SBM_vertexwise_combination34', '5DERIDL_VBM_voxelwise_combination34', '5DERIDL_SBM_vertexwise_combination34', '5DETL_VBM_voxelwise_combination35', '5DETL_SBM_vertexwise_combination35', '5DERIDL_VBM_voxelwise_combination35', '5DERIDL_SBM_vertexwise_combination35', '5DETL_VBM_voxelwise_combination36', '5DETL_SBM_vertexwise_combination36', '5DERIDL_VBM_voxelwise_combination36', '5DERIDL_SBM_vertexwise_combination36', '5DETL_VBM_voxelwise_combination37', '5DETL_SBM_vertexwise_combination37', '5DERIDL_VBM_voxelwise_combination37', '5DERIDL_SBM_vertexwise_combination37', '5DETL_VBM_voxelwise_combination38', '5DETL_SBM_vertexwise_combination38', '5DERIDL_VBM_voxelwise_combination38', '5DERIDL_SBM_vertexwise_combination38', '5DETL_VBM_voxelwise_combination39', '5DETL_SBM_vertexwise_combination39', '5DERIDL_VBM_voxelwise_combination39', '5DERIDL_SBM_vertexwise_combination39', '5DETL_VBM_voxelwise_combination40', '5DETL_SBM_vertexwise_combination40', '5DERIDL_VBM_voxelwise_combination40', '5DERIDL_SBM_vertexwise_combination40', '5DETL_VBM_voxelwise_combination41', '5DETL_SBM_vertexwise_combination41', '5DERIDL_VBM_voxelwise_combination41', '5DERIDL_SBM_vertexwise_combination41', '5DETL_VBM_voxelwise_combination42', '5DETL_SBM_vertexwise_combination42', '5DERIDL_VBM_voxelwise_combination42', '5DERIDL_SBM_vertexwise_combination42', '5DETL_VBM_voxelwise_combination43', '5DETL_SBM_vertexwise_combination43', '5DERIDL_VBM_voxelwise_combination43', '5DERIDL_SBM_vertexwise_combination43', '5DETL_VBM_voxelwise_combination44', '5DETL_SBM_vertexwise_combination44', '5DERIDL_VBM_voxelwise_combination44', '5DERIDL_SBM_vertexwise_combination44', '5DETL_VBM_voxelwise_combination45', '5DETL_SBM_vertexwise_combination45', '5DERIDL_VBM_voxelwise_combination45', '5DERIDL_SBM_vertexwise_combination45', '5DETL_VBM_voxelwise_combination46', '5DETL_SBM_vertexwise_combination46', '5DERIDL_VBM_voxelwise_combination46', '5DERIDL_SBM_vertexwise_combination46', '5DETL_VBM_voxelwise_combination47', '5DETL_SBM_vertexwise_combination47', '5DERIDL_VBM_voxelwise_combination47', '5DERIDL_SBM_vertexwise_combination47', '5DETL_VBM_voxelwise_combination48', '5DETL_SBM_vertexwise_combination48', '5DERIDL_VBM_voxelwise_combination48', '5DERIDL_SBM_vertexwise_combination48', '5DETL_VBM_voxelwise_combination49', '5DETL_SBM_vertexwise_combination49', '5DERIDL_VBM_voxelwise_combination49', '5DERIDL_SBM_vertexwise_combination49', '5DETL_VBM_voxelwise_combination50', '5DETL_SBM_vertexwise_combination50', '5DERIDL_VBM_voxelwise_combination50', '5DERIDL_SBM_vertexwise_combination50', '5DETL_VBM_voxelwise_combination51', '5DETL_SBM_vertexwise_combination51', '5DERIDL_VBM_voxelwise_combination51', '5DERIDL_SBM_vertexwise_combination51', '5DETL_VBM_voxelwise_combination52', '5DETL_SBM_vertexwise_combination52', '5DERIDL_VBM_voxelwise_combination52', '5DERIDL_SBM_vertexwise_combination52', '5DETL_VBM_voxelwise_combination53', '5DETL_SBM_vertexwise_combination53', '5DERIDL_VBM_voxelwise_combination53', '5DERIDL_SBM_vertexwise_combination53', '5DETL_VBM_voxelwise_combination54', '5DETL_SBM_vertexwise_combination54', '5DERIDL_VBM_voxelwise_combination54', '5DERIDL_SBM_vertexwise_combination54', '5DETL_VBM_voxelwise_combination55', '5DETL_SBM_vertexwise_combination55', '5DERIDL_VBM_voxelwise_combination55', '5DERIDL_SBM_vertexwise_combination55', '5DETL_VBM_voxelwise_combination56', '5DETL_SBM_vertexwise_combination56', '5DERIDL_VBM_voxelwise_combination56', '5DERIDL_SBM_vertexwise_combination56', '5DETL_VBM_voxelwise_combination57', '5DETL_SBM_vertexwise_combination57', '5DERIDL_VBM_voxelwise_combination57', '5DERIDL_SBM_vertexwise_combination57', '5DETL_VBM_voxelwise_combination58', '5DETL_SBM_vertexwise_combination58', '5DERIDL_VBM_voxelwise_combination58', '5DERIDL_SBM_vertexwise_combination58', '5DETL_VBM_voxelwise_combination59', '5DETL_SBM_vertexwise_combination59', '5DERIDL_VBM_voxelwise_combination59', '5DERIDL_SBM_vertexwise_combination59', '5DETL_VBM_voxelwise_combination60', '5DETL_SBM_vertexwise_combination60', '5DERIDL_VBM_voxelwise_combination60', '5DERIDL_SBM_vertexwise_combination60', '5DETL_VBM_voxelwise_combination61', '5DETL_SBM_vertexwise_combination61', '5DERIDL_VBM_voxelwise_combination61', '5DERIDL_SBM_vertexwise_combination61', '5DETL_VBM_voxelwise_combination62', '5DETL_SBM_vertexwise_combination62', '5DERIDL_VBM_voxelwise_combination62', '5DERIDL_SBM_vertexwise_combination62', '5DETL_VBM_voxelwise_combination63', '5DETL_SBM_vertexwise_combination63', '5DERIDL_VBM_voxelwise_combination63', '5DERIDL_SBM_vertexwise_combination63', '5DETL_VBM_voxelwise_combination64', '5DETL_SBM_vertexwise_combination64', '5DERIDL_VBM_voxelwise_combination64', '5DERIDL_SBM_vertexwise_combination64', '5DETL_VBM_voxelwise_combination65', '5DETL_SBM_vertexwise_combination65', '5DERIDL_VBM_voxelwise_combination65', '5DERIDL_SBM_vertexwise_combination65', '5DETL_VBM_voxelwise_combination66', '5DETL_SBM_vertexwise_combination66', '5DERIDL_VBM_voxelwise_combination66', '5DERIDL_SBM_vertexwise_combination66', '5DETL_VBM_voxelwise_combination67', '5DETL_SBM_vertexwise_combination67', '5DERIDL_VBM_voxelwise_combination67', '5DERIDL_SBM_vertexwise_combination67', '5DETL_VBM_voxelwise_combination68', '5DETL_SBM_vertexwise_combination68', '5DERIDL_VBM_voxelwise_combination68', '5DERIDL_SBM_vertexwise_combination68', '5DETL_VBM_voxelwise_combination69', '5DETL_SBM_vertexwise_combination69', '5DERIDL_VBM_voxelwise_combination69', '5DERIDL_SBM_vertexwise_combination69', '5DETL_VBM_voxelwise_combination70', '5DETL_SBM_vertexwise_combination70', '5DERIDL_VBM_voxelwise_combination70', '5DERIDL_SBM_vertexwise_combination70', '5DETL_VBM_voxelwise_combination71', '5DETL_SBM_vertexwise_combination71', '5DERIDL_VBM_voxelwise_combination71', '5DERIDL_SBM_vertexwise_combination71', '5DETL_VBM_voxelwise_combination72', '5DETL_SBM_vertexwise_combination72', '5DERIDL_VBM_voxelwise_combination72', '5DERIDL_SBM_vertexwise_combination72', '5DETL_VBM_voxelwise_combination73', '5DETL_SBM_vertexwise_combination73', '5DERIDL_VBM_voxelwise_combination73', '5DERIDL_SBM_vertexwise_combination73', '5DETL_VBM_voxelwise_combination74', '5DETL_SBM_vertexwise_combination74', '5DERIDL_VBM_voxelwise_combination74', '5DERIDL_SBM_vertexwise_combination74', '5DETL_VBM_voxelwise_combination75', '5DETL_SBM_vertexwise_combination75', '5DERIDL_VBM_voxelwise_combination75', '5DERIDL_SBM_vertexwise_combination75', '5DETL_VBM_voxelwise_combination76', '5DETL_SBM_vertexwise_combination76', '5DERIDL_VBM_voxelwise_combination76', '5DERIDL_SBM_vertexwise_combination76', '5DETL_VBM_voxelwise_combination77', '5DETL_SBM_vertexwise_combination77', '5DERIDL_VBM_voxelwise_combination77', '5DERIDL_SBM_vertexwise_combination77', '5DETL_VBM_voxelwise_combination78', '5DETL_SBM_vertexwise_combination78', '5DERIDL_VBM_voxelwise_combination78', '5DERIDL_SBM_vertexwise_combination78', '5DETL_VBM_voxelwise_combination79', '5DETL_SBM_vertexwise_combination79', '5DERIDL_VBM_voxelwise_combination79', '5DERIDL_SBM_vertexwise_combination79', '5DETL_VBM_voxelwise_combination80', '5DETL_SBM_vertexwise_combination80', '5DERIDL_VBM_voxelwise_combination80', '5DERIDL_SBM_vertexwise_combination80', '5DETL_VBM_voxelwise_combination81', '5DETL_SBM_vertexwise_combination81', '5DERIDL_VBM_voxelwise_combination81', '5DERIDL_SBM_vertexwise_combination81', '5DETL_VBM_voxelwise_combination82', '5DETL_SBM_vertexwise_combination82', '5DERIDL_VBM_voxelwise_combination82', '5DERIDL_SBM_vertexwise_combination82', '5DETL_VBM_voxelwise_combination83', '5DETL_SBM_vertexwise_combination83', '5DERIDL_VBM_voxelwise_combination83', '5DERIDL_SBM_vertexwise_combination83', '5DETL_VBM_voxelwise_combination84', '5DETL_SBM_vertexwise_combination84', '5DERIDL_VBM_voxelwise_combination84', '5DERIDL_SBM_vertexwise_combination84', '5DETL_VBM_voxelwise_combination85', '5DETL_SBM_vertexwise_combination85', '5DERIDL_VBM_voxelwise_combination85', '5DERIDL_SBM_vertexwise_combination85', '5DETL_VBM_voxelwise_combination86', '5DETL_SBM_vertexwise_combination86', '5DERIDL_VBM_voxelwise_combination86', '5DERIDL_SBM_vertexwise_combination86', '5DETL_VBM_voxelwise_combination87', '5DETL_SBM_vertexwise_combination87', '5DERIDL_VBM_voxelwise_combination87', '5DERIDL_SBM_vertexwise_combination87', '5DETL_VBM_voxelwise_combination88', '5DETL_SBM_vertexwise_combination88', '5DERIDL_VBM_voxelwise_combination88', '5DERIDL_SBM_vertexwise_combination88', '5DETL_VBM_voxelwise_combination89', '5DETL_SBM_vertexwise_combination89', '5DERIDL_VBM_voxelwise_combination89', '5DERIDL_SBM_vertexwise_combination89', '5DETL_VBM_voxelwise_combination90', '5DETL_SBM_vertexwise_combination90', '5DERIDL_VBM_voxelwise_combination90', '5DERIDL_SBM_vertexwise_combination90', '5DETL_VBM_voxelwise_combination91', '5DETL_SBM_vertexwise_combination91', '5DERIDL_VBM_voxelwise_combination91', '5DERIDL_SBM_vertexwise_combination91', '5DETL_VBM_voxelwise_combination92', '5DETL_SBM_vertexwise_combination92', '5DERIDL_VBM_voxelwise_combination92', '5DERIDL_SBM_vertexwise_combination92', '5DETL_VBM_voxelwise_combination93', '5DETL_SBM_vertexwise_combination93', '5DERIDL_VBM_voxelwise_combination93', '5DERIDL_SBM_vertexwise_combination93', '5DETL_VBM_voxelwise_combination94', '5DETL_SBM_vertexwise_combination94', '5DERIDL_VBM_voxelwise_combination94', '5DERIDL_SBM_vertexwise_combination94', '5DETL_VBM_voxelwise_combination95', '5DETL_SBM_vertexwise_combination95', '5DERIDL_VBM_voxelwise_combination95', '5DERIDL_SBM_vertexwise_combination95', '5DETL_VBM_voxelwise_combination96', '5DETL_SBM_vertexwise_combination96', '5DERIDL_VBM_voxelwise_combination96', '5DERIDL_SBM_vertexwise_combination96', '5DETL_VBM_voxelwise_combination97', '5DETL_SBM_vertexwise_combination97', '5DERIDL_VBM_voxelwise_combination97', '5DERIDL_SBM_vertexwise_combination97', '5DETL_VBM_voxelwise_combination98', '5DETL_SBM_vertexwise_combination98', '5DERIDL_VBM_voxelwise_combination98', '5DERIDL_SBM_vertexwise_combination98', '5DETL_VBM_voxelwise_combination99', '5DETL_SBM_vertexwise_combination99', '5DERIDL_VBM_voxelwise_combination99', '5DERIDL_SBM_vertexwise_combination99', '5DETL_VBM_voxelwise_combination100', '5DETL_SBM_vertexwise_combination100', '5DERIDL_VBM_voxelwise_combination100', '5DERIDL_SBM_vertexwise_combination100', '5DETL_VBM_voxelwise_combination101', '5DETL_SBM_vertexwise_combination101', '5DERIDL_VBM_voxelwise_combination101', '5DERIDL_SBM_vertexwise_combination101', '5DETL_VBM_voxelwise_combination102', '5DETL_SBM_vertexwise_combination102', '5DERIDL_VBM_voxelwise_combination102', '5DERIDL_SBM_vertexwise_combination102', '5DETL_VBM_voxelwise_combination103', '5DETL_SBM_vertexwise_combination103', '5DERIDL_VBM_voxelwise_combination103', '5DERIDL_SBM_vertexwise_combination103', '5DETL_VBM_voxelwise_combination104', '5DETL_SBM_vertexwise_combination104', '5DERIDL_VBM_voxelwise_combination104', '5DERIDL_SBM_vertexwise_combination104', '5DETL_VBM_voxelwise_combination105', '5DETL_SBM_vertexwise_combination105', '5DERIDL_VBM_voxelwise_combination105', '5DERIDL_SBM_vertexwise_combination105', '5DETL_VBM_voxelwise_combination106', '5DETL_SBM_vertexwise_combination106', '5DERIDL_VBM_voxelwise_combination106', '5DERIDL_SBM_vertexwise_combination106', '5DETL_VBM_voxelwise_combination107', '5DETL_SBM_vertexwise_combination107', '5DERIDL_VBM_voxelwise_combination107', '5DERIDL_SBM_vertexwise_combination107', '5DETL_VBM_voxelwise_combination108', '5DETL_SBM_vertexwise_combination108', '5DERIDL_VBM_voxelwise_combination108', '5DERIDL_SBM_vertexwise_combination108', '5DETL_VBM_voxelwise_combination109', '5DETL_SBM_vertexwise_combination109', '5DERIDL_VBM_voxelwise_combination109', '5DERIDL_SBM_vertexwise_combination109', '5DETL_VBM_voxelwise_combination110', '5DETL_SBM_vertexwise_combination110', '5DERIDL_VBM_voxelwise_combination110', '5DERIDL_SBM_vertexwise_combination110', '5DETL_VBM_voxelwise_combination111', '5DETL_SBM_vertexwise_combination111', '5DERIDL_VBM_voxelwise_combination111', '5DERIDL_SBM_vertexwise_combination111', '5DETL_VBM_voxelwise_combination112', '5DETL_SBM_vertexwise_combination112', '5DERIDL_VBM_voxelwise_combination112', '5DERIDL_SBM_vertexwise_combination112', '5DETL_VBM_voxelwise_combination113', '5DETL_SBM_vertexwise_combination113', '5DERIDL_VBM_voxelwise_combination113', '5DERIDL_SBM_vertexwise_combination113', '5DETL_VBM_voxelwise_combination114', '5DETL_SBM_vertexwise_combination114', '5DERIDL_VBM_voxelwise_combination114', '5DERIDL_SBM_vertexwise_combination114', '5DETL_VBM_voxelwise_combination115', '5DETL_SBM_vertexwise_combination115', '5DERIDL_VBM_voxelwise_combination115', '5DERIDL_SBM_vertexwise_combination115', '5DETL_VBM_voxelwise_combination116', '5DETL_SBM_vertexwise_combination116', '5DERIDL_VBM_voxelwise_combination116', '5DERIDL_SBM_vertexwise_combination116', '5DETL_VBM_voxelwise_combination117', '5DETL_SBM_vertexwise_combination117', '5DERIDL_VBM_voxelwise_combination117', '5DERIDL_SBM_vertexwise_combination117', '5DETL_VBM_voxelwise_combination118', '5DETL_SBM_vertexwise_combination118', '5DERIDL_VBM_voxelwise_combination118', '5DERIDL_SBM_vertexwise_combination118', '5DETL_VBM_voxelwise_combination119', '5DETL_SBM_vertexwise_combination119', '5DERIDL_VBM_voxelwise_combination119', '5DERIDL_SBM_vertexwise_combination119', '5DETL_VBM_voxelwise_combination120', '5DETL_SBM_vertexwise_combination120', '5DERIDL_VBM_voxelwise_combination120', '5DERIDL_SBM_vertexwise_combination120', '5DETL_VBM_voxelwise_combination121', '5DETL_SBM_vertexwise_combination121', '5DERIDL_VBM_voxelwise_combination121', '5DERIDL_SBM_vertexwise_combination121', '5DETL_VBM_voxelwise_combination122', '5DETL_SBM_vertexwise_combination122', '5DERIDL_VBM_voxelwise_combination122', '5DERIDL_SBM_vertexwise_combination122', '5DETL_VBM_voxelwise_combination123', '5DETL_SBM_vertexwise_combination123', '5DERIDL_VBM_voxelwise_combination123', '5DERIDL_SBM_vertexwise_combination123', '5DETL_VBM_voxelwise_combination124', '5DETL_SBM_vertexwise_combination124', '5DERIDL_VBM_voxelwise_combination124', '5DERIDL_SBM_vertexwise_combination124', '5DETL_VBM_voxelwise_combination125', '5DETL_SBM_vertexwise_combination125', '5DERIDL_VBM_voxelwise_combination125', '5DERIDL_SBM_vertexwise_combination125', '5DETL_VBM_voxelwise_combination126', '5DETL_SBM_vertexwise_combination126', '5DERIDL_VBM_voxelwise_combination126', '5DERIDL_SBM_vertexwise_combination126', '5DETL_VBM_voxelwise_combination127', '5DETL_SBM_vertexwise_combination127', '5DERIDL_VBM_voxelwise_combination127', '5DERIDL_SBM_vertexwise_combination127', '5DETL_VBM_voxelwise_combination128', '5DETL_SBM_vertexwise_combination128', '5DERIDL_VBM_voxelwise_combination128', '5DERIDL_SBM_vertexwise_combination128', '5DETL_VBM_voxelwise_combination129', '5DETL_SBM_vertexwise_combination129', '5DERIDL_VBM_voxelwise_combination129', '5DERIDL_SBM_vertexwise_combination129', '5DETL_VBM_voxelwise_combination130', '5DETL_SBM_vertexwise_combination130', '5DERIDL_VBM_voxelwise_combination130', '5DERIDL_SBM_vertexwise_combination130', '5DETL_VBM_voxelwise_combination131', '5DETL_SBM_vertexwise_combination131', '5DERIDL_VBM_voxelwise_combination131', '5DERIDL_SBM_vertexwise_combination131', '5DETL_VBM_voxelwise_combination132', '5DETL_SBM_vertexwise_combination132', '5DERIDL_VBM_voxelwise_combination132', '5DERIDL_SBM_vertexwise_combination132', '5DETL_VBM_voxelwise_combination133', '5DETL_SBM_vertexwise_combination133', '5DERIDL_VBM_voxelwise_combination133', '5DERIDL_SBM_vertexwise_combination133', '5DETL_VBM_voxelwise_combination134', '5DETL_SBM_vertexwise_combination134', '5DERIDL_VBM_voxelwise_combination134', '5DERIDL_SBM_vertexwise_combination134', '5DETL_VBM_voxelwise_combination135', '5DETL_SBM_vertexwise_combination135', '5DERIDL_VBM_voxelwise_combination135', '5DERIDL_SBM_vertexwise_combination135', '5DETL_VBM_voxelwise_combination136', '5DETL_SBM_vertexwise_combination136', '5DERIDL_VBM_voxelwise_combination136', '5DERIDL_SBM_vertexwise_combination136', '5DETL_VBM_voxelwise_combination137', '5DETL_SBM_vertexwise_combination137', '5DERIDL_VBM_voxelwise_combination137', '5DERIDL_SBM_vertexwise_combination137', '5DETL_VBM_voxelwise_combination138', '5DETL_SBM_vertexwise_combination138', '5DERIDL_VBM_voxelwise_combination138', '5DERIDL_SBM_vertexwise_combination138', '5DETL_VBM_voxelwise_combination139', '5DETL_SBM_vertexwise_combination139', '5DERIDL_VBM_voxelwise_combination139', '5DERIDL_SBM_vertexwise_combination139', '5DETL_VBM_voxelwise_combination140', '5DETL_SBM_vertexwise_combination140', '5DERIDL_VBM_voxelwise_combination140', '5DERIDL_SBM_vertexwise_combination140', '5DETL_VBM_voxelwise_combination141', '5DETL_SBM_vertexwise_combination141', '5DERIDL_VBM_voxelwise_combination141', '5DERIDL_SBM_vertexwise_combination141', '5DETL_VBM_voxelwise_combination142', '5DETL_SBM_vertexwise_combination142', '5DERIDL_VBM_voxelwise_combination142', '5DERIDL_SBM_vertexwise_combination142', '5DETL_VBM_voxelwise_combination143', '5DETL_SBM_vertexwise_combination143', '5DERIDL_VBM_voxelwise_combination143', '5DERIDL_SBM_vertexwise_combination143', '5DETL_VBM_voxelwise_combination144', '5DETL_SBM_vertexwise_combination144', '5DERIDL_VBM_voxelwise_combination144', '5DERIDL_SBM_vertexwise_combination144', '5DETL_VBM_voxelwise_combination145', '5DETL_SBM_vertexwise_combination145', '5DERIDL_VBM_voxelwise_combination145', '5DERIDL_SBM_vertexwise_combination145', '5DETL_VBM_voxelwise_combination146', '5DETL_SBM_vertexwise_combination146', '5DERIDL_VBM_voxelwise_combination146', '5DERIDL_SBM_vertexwise_combination146', '5DETL_VBM_voxelwise_combination147', '5DETL_SBM_vertexwise_combination147', '5DERIDL_VBM_voxelwise_combination147', '5DERIDL_SBM_vertexwise_combination147', '5DETL_VBM_voxelwise_combination148', '5DETL_SBM_vertexwise_combination148', '5DERIDL_VBM_voxelwise_combination148', '5DERIDL_SBM_vertexwise_combination148', '5DETL_VBM_voxelwise_combination149', '5DETL_SBM_vertexwise_combination149', '5DERIDL_VBM_voxelwise_combination149', '5DERIDL_SBM_vertexwise_combination149', '5DETL_VBM_voxelwise_combination150', '5DETL_SBM_vertexwise_combination150', '5DERIDL_VBM_voxelwise_combination150', '5DERIDL_SBM_vertexwise_combination150', '5DETL_VBM_voxelwise_combination151', '5DETL_SBM_vertexwise_combination151', '5DERIDL_VBM_voxelwise_combination151', '5DERIDL_SBM_vertexwise_combination151', '5DETL_VBM_voxelwise_combination152', '5DETL_SBM_vertexwise_combination152', '5DERIDL_VBM_voxelwise_combination152', '5DERIDL_SBM_vertexwise_combination152', '5DETL_VBM_voxelwise_combination153', '5DETL_SBM_vertexwise_combination153', '5DERIDL_VBM_voxelwise_combination153', '5DERIDL_SBM_vertexwise_combination153', '5DETL_VBM_voxelwise_combination154', '5DETL_SBM_vertexwise_combination154', '5DERIDL_VBM_voxelwise_combination154', '5DERIDL_SBM_vertexwise_combination154', '5DETL_VBM_voxelwise_combination155', '5DETL_SBM_vertexwise_combination155', '5DERIDL_VBM_voxelwise_combination155', '5DERIDL_SBM_vertexwise_combination155', '5DETL_VBM_voxelwise_combination156', '5DETL_SBM_vertexwise_combination156', '5DERIDL_VBM_voxelwise_combination156', '5DERIDL_SBM_vertexwise_combination156', '5DETL_VBM_voxelwise_combination157', '5DETL_SBM_vertexwise_combination157', '5DERIDL_VBM_voxelwise_combination157', '5DERIDL_SBM_vertexwise_combination157', '5DETL_VBM_voxelwise_combination158', '5DETL_SBM_vertexwise_combination158', '5DERIDL_VBM_voxelwise_combination158', '5DERIDL_SBM_vertexwise_combination158', '5DETL_VBM_voxelwise_combination159', '5DETL_SBM_vertexwise_combination159', '5DERIDL_VBM_voxelwise_combination159', '5DERIDL_SBM_vertexwise_combination159', '5DETL_VBM_voxelwise_combination160', '5DETL_SBM_vertexwise_combination160', '5DERIDL_VBM_voxelwise_combination160', '5DERIDL_SBM_vertexwise_combination160', '5DETL_VBM_voxelwise_combination161', '5DETL_SBM_vertexwise_combination161', '5DERIDL_VBM_voxelwise_combination161', '5DERIDL_SBM_vertexwise_combination161', '5DETL_VBM_voxelwise_combination162', '5DETL_SBM_vertexwise_combination162', '5DERIDL_VBM_voxelwise_combination162', '5DERIDL_SBM_vertexwise_combination162', '5DETL_VBM_voxelwise_combination163', '5DETL_SBM_vertexwise_combination163', '5DERIDL_VBM_voxelwise_combination163', '5DERIDL_SBM_vertexwise_combination163', '5DETL_VBM_voxelwise_combination164', '5DETL_SBM_vertexwise_combination164', '5DERIDL_VBM_voxelwise_combination164', '5DERIDL_SBM_vertexwise_combination164', '5DETL_VBM_voxelwise_combination165', '5DETL_SBM_vertexwise_combination165', '5DERIDL_VBM_voxelwise_combination165', '5DERIDL_SBM_vertexwise_combination165', '5DETL_VBM_voxelwise_combination166', '5DETL_SBM_vertexwise_combination166', '5DERIDL_VBM_voxelwise_combination166', '5DERIDL_SBM_vertexwise_combination166', '5DETL_VBM_voxelwise_combination167', '5DETL_SBM_vertexwise_combination167', '5DERIDL_VBM_voxelwise_combination167', '5DERIDL_SBM_vertexwise_combination167', '5DETL_VBM_voxelwise_combination168', '5DETL_SBM_vertexwise_combination168', '5DERIDL_VBM_voxelwise_combination168', '5DERIDL_SBM_vertexwise_combination168', '5DETL_VBM_voxelwise_combination169', '5DETL_SBM_vertexwise_combination169', '5DERIDL_VBM_voxelwise_combination169', '5DERIDL_SBM_vertexwise_combination169', '5DETL_VBM_voxelwise_combination170', '5DETL_SBM_vertexwise_combination170', '5DERIDL_VBM_voxelwise_combination170', '5DERIDL_SBM_vertexwise_combination170', '5DETL_VBM_voxelwise_combination171', '5DETL_SBM_vertexwise_combination171', '5DERIDL_VBM_voxelwise_combination171', '5DERIDL_SBM_vertexwise_combination171', '5DETL_VBM_voxelwise_combination172', '5DETL_SBM_vertexwise_combination172', '5DERIDL_VBM_voxelwise_combination172', '5DERIDL_SBM_vertexwise_combination172', '5DETL_VBM_voxelwise_combination173', '5DETL_SBM_vertexwise_combination173', '5DERIDL_VBM_voxelwise_combination173', '5DERIDL_SBM_vertexwise_combination173', '5DETL_VBM_voxelwise_combination174', '5DETL_SBM_vertexwise_combination174', '5DERIDL_VBM_voxelwise_combination174', '5DERIDL_SBM_vertexwise_combination174', '5DETL_VBM_voxelwise_combination175', '5DETL_SBM_vertexwise_combination175', '5DERIDL_VBM_voxelwise_combination175', '5DERIDL_SBM_vertexwise_combination175', '5DETL_VBM_voxelwise_combination176', '5DETL_SBM_vertexwise_combination176', '5DERIDL_VBM_voxelwise_combination176', '5DERIDL_SBM_vertexwise_combination176', '5DETL_VBM_voxelwise_combination177', '5DETL_SBM_vertexwise_combination177', '5DERIDL_VBM_voxelwise_combination177', '5DERIDL_SBM_vertexwise_combination177', '5DETL_VBM_voxelwise_combination178', '5DETL_SBM_vertexwise_combination178', '5DERIDL_VBM_voxelwise_combination178', '5DERIDL_SBM_vertexwise_combination178', '5DETL_VBM_voxelwise_combination179', '5DETL_SBM_vertexwise_combination179', '5DERIDL_VBM_voxelwise_combination179', '5DERIDL_SBM_vertexwise_combination179', '5DETL_VBM_voxelwise_combination180', '5DETL_SBM_vertexwise_combination180', '5DERIDL_VBM_voxelwise_combination180', '5DERIDL_SBM_vertexwise_combination180', '5DETL_VBM_voxelwise_combination181', '5DETL_SBM_vertexwise_combination181', '5DERIDL_VBM_voxelwise_combination181', '5DERIDL_SBM_vertexwise_combination181', '5DETL_VBM_voxelwise_combination182', '5DETL_SBM_vertexwise_combination182', '5DERIDL_VBM_voxelwise_combination182', '5DERIDL_SBM_vertexwise_combination182', '5DETL_VBM_voxelwise_combination183', '5DETL_SBM_vertexwise_combination183', '5DERIDL_VBM_voxelwise_combination183', '5DERIDL_SBM_vertexwise_combination183', '5DETL_VBM_voxelwise_combination184', '5DETL_SBM_vertexwise_combination184', '5DERIDL_VBM_voxelwise_combination184', '5DERIDL_SBM_vertexwise_combination184', '5DETL_VBM_voxelwise_combination185', '5DETL_SBM_vertexwise_combination185', '5DERIDL_VBM_voxelwise_combination185', '5DERIDL_SBM_vertexwise_combination185', '5DETL_VBM_voxelwise_combination186', '5DETL_SBM_vertexwise_combination186', '5DERIDL_VBM_voxelwise_combination186', '5DERIDL_SBM_vertexwise_combination186', '5DETL_VBM_voxelwise_combination187', '5DETL_SBM_vertexwise_combination187', '5DERIDL_VBM_voxelwise_combination187', '5DERIDL_SBM_vertexwise_combination187', '5DETL_VBM_voxelwise_combination188', '5DETL_SBM_vertexwise_combination188', '5DERIDL_VBM_voxelwise_combination188', '5DERIDL_SBM_vertexwise_combination188', '5DETL_VBM_voxelwise_combination189', '5DETL_SBM_vertexwise_combination189', '5DERIDL_VBM_voxelwise_combination189', '5DERIDL_SBM_vertexwise_combination189', '5DETL_VBM_voxelwise_combination190', '5DETL_SBM_vertexwise_combination190', '5DERIDL_VBM_voxelwise_combination190', '5DERIDL_SBM_vertexwise_combination190', '5DETL_VBM_voxelwise_combination191', '5DETL_SBM_vertexwise_combination191', '5DERIDL_VBM_voxelwise_combination191', '5DERIDL_SBM_vertexwise_combination191', '5DETL_VBM_voxelwise_combination192', '5DETL_SBM_vertexwise_combination192', '5DERIDL_VBM_voxelwise_combination192', '5DERIDL_SBM_vertexwise_combination192', '5DETL_VBM_voxelwise_combination193', '5DETL_SBM_vertexwise_combination193', '5DERIDL_VBM_voxelwise_combination193', '5DERIDL_SBM_vertexwise_combination193', '5DETL_VBM_voxelwise_combination194', '5DETL_SBM_vertexwise_combination194', '5DERIDL_VBM_voxelwise_combination194', '5DERIDL_SBM_vertexwise_combination194', '5DETL_VBM_voxelwise_combination195', '5DETL_SBM_vertexwise_combination195', '5DERIDL_VBM_voxelwise_combination195', '5DERIDL_SBM_vertexwise_combination195', '5DETL_VBM_voxelwise_combination196', '5DETL_SBM_vertexwise_combination196', '5DERIDL_VBM_voxelwise_combination196', '5DERIDL_SBM_vertexwise_combination196', '5DETL_VBM_voxelwise_combination197', '5DETL_SBM_vertexwise_combination197', '5DERIDL_VBM_voxelwise_combination197', '5DERIDL_SBM_vertexwise_combination197', '5DETL_VBM_voxelwise_combination198', '5DETL_SBM_vertexwise_combination198', '5DERIDL_VBM_voxelwise_combination198', '5DERIDL_SBM_vertexwise_combination198', '5DETL_VBM_voxelwise_combination199', '5DETL_SBM_vertexwise_combination199', '5DERIDL_VBM_voxelwise_combination199', '5DERIDL_SBM_vertexwise_combination199', '5DETL_VBM_voxelwise_combination200', '5DETL_SBM_vertexwise_combination200', '5DERIDL_VBM_voxelwise_combination200', '5DERIDL_SBM_vertexwise_combination200', '5DETL_VBM_voxelwise_combination201', '5DETL_SBM_vertexwise_combination201', '5DERIDL_VBM_voxelwise_combination201', '5DERIDL_SBM_vertexwise_combination201', '5DETL_VBM_voxelwise_combination202', '5DETL_SBM_vertexwise_combination202', '5DERIDL_VBM_voxelwise_combination202', '5DERIDL_SBM_vertexwise_combination202', '5DETL_VBM_voxelwise_combination203', '5DETL_SBM_vertexwise_combination203', '5DERIDL_VBM_voxelwise_combination203', '5DERIDL_SBM_vertexwise_combination203', '5DETL_VBM_voxelwise_combination204', '5DETL_SBM_vertexwise_combination204', '5DERIDL_VBM_voxelwise_combination204', '5DERIDL_SBM_vertexwise_combination204', '5DETL_VBM_voxelwise_combination205', '5DETL_SBM_vertexwise_combination205', '5DERIDL_VBM_voxelwise_combination205', '5DERIDL_SBM_vertexwise_combination205', '5DETL_VBM_voxelwise_combination206', '5DETL_SBM_vertexwise_combination206', '5DERIDL_VBM_voxelwise_combination206', '5DERIDL_SBM_vertexwise_combination206', '5DETL_VBM_voxelwise_combination207', '5DETL_SBM_vertexwise_combination207', '5DERIDL_VBM_voxelwise_combination207', '5DERIDL_SBM_vertexwise_combination207', '5DETL_VBM_voxelwise_combination208', '5DETL_SBM_vertexwise_combination208', '5DERIDL_VBM_voxelwise_combination208', '5DERIDL_SBM_vertexwise_combination208', '5DETL_VBM_voxelwise_combination209', '5DETL_SBM_vertexwise_combination209', '5DERIDL_VBM_voxelwise_combination209', '5DERIDL_SBM_vertexwise_combination209', '5DETL_VBM_voxelwise_combination210', '5DETL_SBM_vertexwise_combination210', '5DERIDL_VBM_voxelwise_combination210', '5DERIDL_SBM_vertexwise_combination210', '5DETL_VBM_voxelwise_combination211', '5DETL_SBM_vertexwise_combination211', '5DERIDL_VBM_voxelwise_combination211', '5DERIDL_SBM_vertexwise_combination211', '5DETL_VBM_voxelwise_combination212', '5DETL_SBM_vertexwise_combination212', '5DERIDL_VBM_voxelwise_combination212', '5DERIDL_SBM_vertexwise_combination212', '5DETL_VBM_voxelwise_combination213', '5DETL_SBM_vertexwise_combination213', '5DERIDL_VBM_voxelwise_combination213', '5DERIDL_SBM_vertexwise_combination213', '5DETL_VBM_voxelwise_combination214', '5DETL_SBM_vertexwise_combination214', '5DERIDL_VBM_voxelwise_combination214', '5DERIDL_SBM_vertexwise_combination214', '5DETL_VBM_voxelwise_combination215', '5DETL_SBM_vertexwise_combination215', '5DERIDL_VBM_voxelwise_combination215', '5DERIDL_SBM_vertexwise_combination215', '5DETL_VBM_voxelwise_combination216', '5DETL_SBM_vertexwise_combination216', '5DERIDL_VBM_voxelwise_combination216', '5DERIDL_SBM_vertexwise_combination216', '5DETL_VBM_voxelwise_combination217', '5DETL_SBM_vertexwise_combination217', '5DERIDL_VBM_voxelwise_combination217', '5DERIDL_SBM_vertexwise_combination217', '5DETL_VBM_voxelwise_combination218', '5DETL_SBM_vertexwise_combination218', '5DERIDL_VBM_voxelwise_combination218', '5DERIDL_SBM_vertexwise_combination218', '5DETL_VBM_voxelwise_combination219', '5DETL_SBM_vertexwise_combination219', '5DERIDL_VBM_voxelwise_combination219', '5DERIDL_SBM_vertexwise_combination219', '5DETL_VBM_voxelwise_combination220', '5DETL_SBM_vertexwise_combination220', '5DERIDL_VBM_voxelwise_combination220', '5DERIDL_SBM_vertexwise_combination220', '5DETL_VBM_voxelwise_combination221', '5DETL_SBM_vertexwise_combination221', '5DERIDL_VBM_voxelwise_combination221', '5DERIDL_SBM_vertexwise_combination221', '5DETL_VBM_voxelwise_combination222', '5DETL_SBM_vertexwise_combination222', '5DERIDL_VBM_voxelwise_combination222', '5DERIDL_SBM_vertexwise_combination222', '5DETL_VBM_voxelwise_combination223', '5DETL_SBM_vertexwise_combination223', '5DERIDL_VBM_voxelwise_combination223', '5DERIDL_SBM_vertexwise_combination223', '5DETL_VBM_voxelwise_combination224', '5DETL_SBM_vertexwise_combination224', '5DERIDL_VBM_voxelwise_combination224', '5DERIDL_SBM_vertexwise_combination224', '5DETL_VBM_voxelwise_combination225', '5DETL_SBM_vertexwise_combination225', '5DERIDL_VBM_voxelwise_combination225', '5DERIDL_SBM_vertexwise_combination225', '5DETL_VBM_voxelwise_combination226', '5DETL_SBM_vertexwise_combination226', '5DERIDL_VBM_voxelwise_combination226', '5DERIDL_SBM_vertexwise_combination226', '5DETL_VBM_voxelwise_combination227', '5DETL_SBM_vertexwise_combination227', '5DERIDL_VBM_voxelwise_combination227', '5DERIDL_SBM_vertexwise_combination227', '5DETL_VBM_voxelwise_combination228', '5DETL_SBM_vertexwise_combination228', '5DERIDL_VBM_voxelwise_combination228', '5DERIDL_SBM_vertexwise_combination228', '5DETL_VBM_voxelwise_combination229', '5DETL_SBM_vertexwise_combination229', '5DERIDL_VBM_voxelwise_combination229', '5DERIDL_SBM_vertexwise_combination229', '5DETL_VBM_voxelwise_combination230', '5DETL_SBM_vertexwise_combination230', '5DERIDL_VBM_voxelwise_combination230', '5DERIDL_SBM_vertexwise_combination230', '5DETL_VBM_voxelwise_combination231', '5DETL_SBM_vertexwise_combination231', '5DERIDL_VBM_voxelwise_combination231', '5DERIDL_SBM_vertexwise_combination231', '5DETL_VBM_voxelwise_combination232', '5DETL_SBM_vertexwise_combination232', '5DERIDL_VBM_voxelwise_combination232', '5DERIDL_SBM_vertexwise_combination232', '5DETL_VBM_voxelwise_combination233', '5DETL_SBM_vertexwise_combination233', '5DERIDL_VBM_voxelwise_combination233', '5DERIDL_SBM_vertexwise_combination233', '5DETL_VBM_voxelwise_combination234', '5DETL_SBM_vertexwise_combination234', '5DERIDL_VBM_voxelwise_combination234', '5DERIDL_SBM_vertexwise_combination234', '5DETL_VBM_voxelwise_combination235', '5DETL_SBM_vertexwise_combination235', '5DERIDL_VBM_voxelwise_combination235', '5DERIDL_SBM_vertexwise_combination235', '5DETL_VBM_voxelwise_combination236', '5DETL_SBM_vertexwise_combination236', '5DERIDL_VBM_voxelwise_combination236', '5DERIDL_SBM_vertexwise_combination236', '5DETL_VBM_voxelwise_combination237', '5DETL_SBM_vertexwise_combination237', '5DERIDL_VBM_voxelwise_combination237', '5DERIDL_SBM_vertexwise_combination237', '5DETL_VBM_voxelwise_combination238', '5DETL_SBM_vertexwise_combination238', '5DERIDL_VBM_voxelwise_combination238', '5DERIDL_SBM_vertexwise_combination238', '5DETL_VBM_voxelwise_combination239', '5DETL_SBM_vertexwise_combination239', '5DERIDL_VBM_voxelwise_combination239', '5DERIDL_SBM_vertexwise_combination239', '5DETL_VBM_voxelwise_combination240', '5DETL_SBM_vertexwise_combination240', '5DERIDL_VBM_voxelwise_combination240', '5DERIDL_SBM_vertexwise_combination240', '5DETL_VBM_voxelwise_combination241', '5DETL_SBM_vertexwise_combination241', '5DERIDL_VBM_voxelwise_combination241', '5DERIDL_SBM_vertexwise_combination241', '5DETL_VBM_voxelwise_combination242', '5DETL_SBM_vertexwise_combination242', '5DERIDL_VBM_voxelwise_combination242', '5DERIDL_SBM_vertexwise_combination242', '5DETL_VBM_voxelwise_combination243', '5DETL_SBM_vertexwise_combination243', '5DERIDL_VBM_voxelwise_combination243', '5DERIDL_SBM_vertexwise_combination243', '5DETL_VBM_voxelwise_combination244', '5DETL_SBM_vertexwise_combination244', '5DERIDL_VBM_voxelwise_combination244', '5DERIDL_SBM_vertexwise_combination244', '5DETL_VBM_voxelwise_combination245', '5DETL_SBM_vertexwise_combination245', '5DERIDL_VBM_voxelwise_combination245', '5DERIDL_SBM_vertexwise_combination245', '5DETL_VBM_voxelwise_combination246', '5DETL_SBM_vertexwise_combination246', '5DERIDL_VBM_voxelwise_combination246', '5DERIDL_SBM_vertexwise_combination246', '5DETL_VBM_voxelwise_combination247', '5DETL_SBM_vertexwise_combination247', '5DERIDL_VBM_voxelwise_combination247', '5DERIDL_SBM_vertexwise_combination247', '5DETL_VBM_voxelwise_combination248', '5DETL_SBM_vertexwise_combination248', '5DERIDL_VBM_voxelwise_combination248', '5DERIDL_SBM_vertexwise_combination248', '5DETL_VBM_voxelwise_combination249', '5DETL_SBM_vertexwise_combination249', '5DERIDL_VBM_voxelwise_combination249', '5DERIDL_SBM_vertexwise_combination249', '5DETL_VBM_voxelwise_combination250', '5DETL_SBM_vertexwise_combination250', '5DERIDL_VBM_voxelwise_combination250', '5DERIDL_SBM_vertexwise_combination250', '5DETL_VBM_voxelwise_combination251', '5DETL_SBM_vertexwise_combination251', '5DERIDL_VBM_voxelwise_combination251', '5DERIDL_SBM_vertexwise_combination251', '5DETL_VBM_voxelwise_MEAN', '5DETL_SBM_vertexwise_MEAN', '5DERIDL_VBM_voxelwise_MEAN', '5DERIDL_SBM_vertexwise_MEAN', 'combiner_model_mean_over_combinations', 'combiner_model_std_over_combinations', 'NM_ROI_VBM', 'NM_ROI_SBM', 'ROI_SBM_7subROI', 'ROI_SBM_no_subcortical', 'TL_VBM_run_0', 'TL_SBM_run_0', 'RI-DL_VBM_run_0', 'RI-DL_SBM_run_0', 'TL_VBM_run_1', 'TL_SBM_run_1', 'RI-DL_VBM_run_1', 'RI-DL_SBM_run_1', 'TL_VBM_run_2', 'TL_SBM_run_2', 'RI-DL_VBM_run_2', 'RI-DL_SBM_run_2', 'TL_VBM_run_3', 'TL_SBM_run_3', 'RI-DL_VBM_run_3', 'RI-DL_SBM_run_3', 'TL_VBM_run_4', 'TL_SBM_run_4', 'RI-DL_VBM_run_4', 'RI-DL_SBM_run_4', 'TL_VBM_run_5', 'TL_SBM_run_5', 'RI-DL_VBM_run_5', 'RI-DL_SBM_run_5', 'TL_VBM_run_6', 'TL_SBM_run_6', 'RI-DL_VBM_run_6', 'RI-DL_SBM_run_6', 'TL_VBM_run_7', 'TL_SBM_run_7', 'RI-DL_VBM_run_7', 'RI-DL_SBM_run_7', 'TL_VBM_run_8', 'TL_SBM_run_8', 'RI-DL_VBM_run_8', 'RI-DL_SBM_run_8', 'TL_VBM_run_9', 'TL_SBM_run_9', 'RI-DL_VBM_run_9', 'RI-DL_SBM_run_9']
['VBM', 'SBM', 'combined']
['EN', 'SVM-RBF', 'L2LR', 'MLP', 'xgboost', 'TL MEAN', 'RI-DL MEAN', '5-DE TL combination0', '5-DE RI-DL combination0', '5-DE TL combination1', '5-DE RI-DL combination1', '5-DE TL combination2', '5-DE RI-DL combination2', '5-DE TL combination3', '5-DE RI-DL combination3', '5-DE TL combination4', '5-DE RI-DL combination4', '5-DE TL combination5', '5-DE RI-DL combination5', '5-DE TL combination6', '5-DE RI-DL combination6', '5-DE TL combination7', '5-DE RI-DL combination7', '5-DE TL combination8', '5-DE RI-DL combination8', '5-DE TL combination9', '5-DE RI-DL combination9', '5-DE TL combination10', '5-DE RI-DL combination10', '5-DE TL combination11', '5-DE RI-DL combination11', '5-DE TL combination12', '5-DE RI-DL combination12', '5-DE TL combination13', '5-DE RI-DL combination13', '5-DE TL combination14', '5-DE RI-DL combination14', '5-DE TL combination15', '5-DE RI-DL combination15', '5-DE TL combination16', '5-DE RI-DL combination16', '5-DE TL combination17', '5-DE RI-DL combination17', '5-DE TL combination18', '5-DE RI-DL combination18', '5-DE TL combination19', '5-DE RI-DL combination19', '5-DE TL combination20', '5-DE RI-DL combination20', '5-DE TL combination21', '5-DE RI-DL combination21', '5-DE TL combination22', '5-DE RI-DL combination22', '5-DE TL combination23', '5-DE RI-DL combination23', '5-DE TL combination24', '5-DE RI-DL combination24', '5-DE TL combination25', '5-DE RI-DL combination25', '5-DE TL combination26', '5-DE RI-DL combination26', '5-DE TL combination27', '5-DE RI-DL combination27', '5-DE TL combination28', '5-DE RI-DL combination28', '5-DE TL combination29', '5-DE RI-DL combination29', '5-DE TL combination30', '5-DE RI-DL combination30', '5-DE TL combination31', '5-DE RI-DL combination31', '5-DE TL combination32', '5-DE RI-DL combination32', '5-DE TL combination33', '5-DE RI-DL combination33', '5-DE TL combination34', '5-DE RI-DL combination34', '5-DE TL combination35', '5-DE RI-DL combination35', '5-DE TL combination36', '5-DE RI-DL combination36', '5-DE TL combination37', '5-DE RI-DL combination37', '5-DE TL combination38', '5-DE RI-DL combination38', '5-DE TL combination39', '5-DE RI-DL combination39', '5-DE TL combination40', '5-DE RI-DL combination40', '5-DE TL combination41', '5-DE RI-DL combination41', '5-DE TL combination42', '5-DE RI-DL combination42', '5-DE TL combination43', '5-DE RI-DL combination43', '5-DE TL combination44', '5-DE RI-DL combination44', '5-DE TL combination45', '5-DE RI-DL combination45', '5-DE TL combination46', '5-DE RI-DL combination46', '5-DE TL combination47', '5-DE RI-DL combination47', '5-DE TL combination48', '5-DE RI-DL combination48', '5-DE TL combination49', '5-DE RI-DL combination49', '5-DE TL combination50', '5-DE RI-DL combination50', '5-DE TL combination51', '5-DE RI-DL combination51', '5-DE TL combination52', '5-DE RI-DL combination52', '5-DE TL combination53', '5-DE RI-DL combination53', '5-DE TL combination54', '5-DE RI-DL combination54', '5-DE TL combination55', '5-DE RI-DL combination55', '5-DE TL combination56', '5-DE RI-DL combination56', '5-DE TL combination57', '5-DE RI-DL combination57', '5-DE TL combination58', '5-DE RI-DL combination58', '5-DE TL combination59', '5-DE RI-DL combination59', '5-DE TL combination60', '5-DE RI-DL combination60', '5-DE TL combination61', '5-DE RI-DL combination61', '5-DE TL combination62', '5-DE RI-DL combination62', '5-DE TL combination63', '5-DE RI-DL combination63', '5-DE TL combination64', '5-DE RI-DL combination64', '5-DE TL combination65', '5-DE RI-DL combination65', '5-DE TL combination66', '5-DE RI-DL combination66', '5-DE TL combination67', '5-DE RI-DL combination67', '5-DE TL combination68', '5-DE RI-DL combination68', '5-DE TL combination69', '5-DE RI-DL combination69', '5-DE TL combination70', '5-DE RI-DL combination70', '5-DE TL combination71', '5-DE RI-DL combination71', '5-DE TL combination72', '5-DE RI-DL combination72', '5-DE TL combination73', '5-DE RI-DL combination73', '5-DE TL combination74', '5-DE RI-DL combination74', '5-DE TL combination75', '5-DE RI-DL combination75', '5-DE TL combination76', '5-DE RI-DL combination76', '5-DE TL combination77', '5-DE RI-DL combination77', '5-DE TL combination78', '5-DE RI-DL combination78', '5-DE TL combination79', '5-DE RI-DL combination79', '5-DE TL combination80', '5-DE RI-DL combination80', '5-DE TL combination81', '5-DE RI-DL combination81', '5-DE TL combination82', '5-DE RI-DL combination82', '5-DE TL combination83', '5-DE RI-DL combination83', '5-DE TL combination84', '5-DE RI-DL combination84', '5-DE TL combination85', '5-DE RI-DL combination85', '5-DE TL combination86', '5-DE RI-DL combination86', '5-DE TL combination87', '5-DE RI-DL combination87', '5-DE TL combination88', '5-DE RI-DL combination88', '5-DE TL combination89', '5-DE RI-DL combination89', '5-DE TL combination90', '5-DE RI-DL combination90', '5-DE TL combination91', '5-DE RI-DL combination91', '5-DE TL combination92', '5-DE RI-DL combination92', '5-DE TL combination93', '5-DE RI-DL combination93', '5-DE TL combination94', '5-DE RI-DL combination94', '5-DE TL combination95', '5-DE RI-DL combination95', '5-DE TL combination96', '5-DE RI-DL combination96', '5-DE TL combination97', '5-DE RI-DL combination97', '5-DE TL combination98', '5-DE RI-DL combination98', '5-DE TL combination99', '5-DE RI-DL combination99', '5-DE TL combination100', '5-DE RI-DL combination100', '5-DE TL combination101', '5-DE RI-DL combination101', '5-DE TL combination102', '5-DE RI-DL combination102', '5-DE TL combination103', '5-DE RI-DL combination103', '5-DE TL combination104', '5-DE RI-DL combination104', '5-DE TL combination105', '5-DE RI-DL combination105', '5-DE TL combination106', '5-DE RI-DL combination106', '5-DE TL combination107', '5-DE RI-DL combination107', '5-DE TL combination108', '5-DE RI-DL combination108', '5-DE TL combination109', '5-DE RI-DL combination109', '5-DE TL combination110', '5-DE RI-DL combination110', '5-DE TL combination111', '5-DE RI-DL combination111', '5-DE TL combination112', '5-DE RI-DL combination112', '5-DE TL combination113', '5-DE RI-DL combination113', '5-DE TL combination114', '5-DE RI-DL combination114', '5-DE TL combination115', '5-DE RI-DL combination115', '5-DE TL combination116', '5-DE RI-DL combination116', '5-DE TL combination117', '5-DE RI-DL combination117', '5-DE TL combination118', '5-DE RI-DL combination118', '5-DE TL combination119', '5-DE RI-DL combination119', '5-DE TL combination120', '5-DE RI-DL combination120', '5-DE TL combination121', '5-DE RI-DL combination121', '5-DE TL combination122', '5-DE RI-DL combination122', '5-DE TL combination123', '5-DE RI-DL combination123', '5-DE TL combination124', '5-DE RI-DL combination124', '5-DE TL combination125', '5-DE RI-DL combination125', '5-DE TL combination126', '5-DE RI-DL combination126', '5-DE TL combination127', '5-DE RI-DL combination127', '5-DE TL combination128', '5-DE RI-DL combination128', '5-DE TL combination129', '5-DE RI-DL combination129', '5-DE TL combination130', '5-DE RI-DL combination130', '5-DE TL combination131', '5-DE RI-DL combination131', '5-DE TL combination132', '5-DE RI-DL combination132', '5-DE TL combination133', '5-DE RI-DL combination133', '5-DE TL combination134', '5-DE RI-DL combination134', '5-DE TL combination135', '5-DE RI-DL combination135', '5-DE TL combination136', '5-DE RI-DL combination136', '5-DE TL combination137', '5-DE RI-DL combination137', '5-DE TL combination138', '5-DE RI-DL combination138', '5-DE TL combination139', '5-DE RI-DL combination139', '5-DE TL combination140', '5-DE RI-DL combination140', '5-DE TL combination141', '5-DE RI-DL combination141', '5-DE TL combination142', '5-DE RI-DL combination142', '5-DE TL combination143', '5-DE RI-DL combination143', '5-DE TL combination144', '5-DE RI-DL combination144', '5-DE TL combination145', '5-DE RI-DL combination145', '5-DE TL combination146', '5-DE RI-DL combination146', '5-DE TL combination147', '5-DE RI-DL combination147', '5-DE TL combination148', '5-DE RI-DL combination148', '5-DE TL combination149', '5-DE RI-DL combination149', '5-DE TL combination150', '5-DE RI-DL combination150', '5-DE TL combination151', '5-DE RI-DL combination151', '5-DE TL combination152', '5-DE RI-DL combination152', '5-DE TL combination153', '5-DE RI-DL combination153', '5-DE TL combination154', '5-DE RI-DL combination154', '5-DE TL combination155', '5-DE RI-DL combination155', '5-DE TL combination156', '5-DE RI-DL combination156', '5-DE TL combination157', '5-DE RI-DL combination157', '5-DE TL combination158', '5-DE RI-DL combination158', '5-DE TL combination159', '5-DE RI-DL combination159', '5-DE TL combination160', '5-DE RI-DL combination160', '5-DE TL combination161', '5-DE RI-DL combination161', '5-DE TL combination162', '5-DE RI-DL combination162', '5-DE TL combination163', '5-DE RI-DL combination163', '5-DE TL combination164', '5-DE RI-DL combination164', '5-DE TL combination165', '5-DE RI-DL combination165', '5-DE TL combination166', '5-DE RI-DL combination166', '5-DE TL combination167', '5-DE RI-DL combination167', '5-DE TL combination168', '5-DE RI-DL combination168', '5-DE TL combination169', '5-DE RI-DL combination169', '5-DE TL combination170', '5-DE RI-DL combination170', '5-DE TL combination171', '5-DE RI-DL combination171', '5-DE TL combination172', '5-DE RI-DL combination172', '5-DE TL combination173', '5-DE RI-DL combination173', '5-DE TL combination174', '5-DE RI-DL combination174', '5-DE TL combination175', '5-DE RI-DL combination175', '5-DE TL combination176', '5-DE RI-DL combination176', '5-DE TL combination177', '5-DE RI-DL combination177', '5-DE TL combination178', '5-DE RI-DL combination178', '5-DE TL combination179', '5-DE RI-DL combination179', '5-DE TL combination180', '5-DE RI-DL combination180', '5-DE TL combination181', '5-DE RI-DL combination181', '5-DE TL combination182', '5-DE RI-DL combination182', '5-DE TL combination183', '5-DE RI-DL combination183', '5-DE TL combination184', '5-DE RI-DL combination184', '5-DE TL combination185', '5-DE RI-DL combination185', '5-DE TL combination186', '5-DE RI-DL combination186', '5-DE TL combination187', '5-DE RI-DL combination187', '5-DE TL combination188', '5-DE RI-DL combination188', '5-DE TL combination189', '5-DE RI-DL combination189', '5-DE TL combination190', '5-DE RI-DL combination190', '5-DE TL combination191', '5-DE RI-DL combination191', '5-DE TL combination192', '5-DE RI-DL combination192', '5-DE TL combination193', '5-DE RI-DL combination193', '5-DE TL combination194', '5-DE RI-DL combination194', '5-DE TL combination195', '5-DE RI-DL combination195', '5-DE TL combination196', '5-DE RI-DL combination196', '5-DE TL combination197', '5-DE RI-DL combination197', '5-DE TL combination198', '5-DE RI-DL combination198', '5-DE TL combination199', '5-DE RI-DL combination199', '5-DE TL combination200', '5-DE RI-DL combination200', '5-DE TL combination201', '5-DE RI-DL combination201', '5-DE TL combination202', '5-DE RI-DL combination202', '5-DE TL combination203', '5-DE RI-DL combination203', '5-DE TL combination204', '5-DE RI-DL combination204', '5-DE TL combination205', '5-DE RI-DL combination205', '5-DE TL combination206', '5-DE RI-DL combination206', '5-DE TL combination207', '5-DE RI-DL combination207', '5-DE TL combination208', '5-DE RI-DL combination208', '5-DE TL combination209', '5-DE RI-DL combination209', '5-DE TL combination210', '5-DE RI-DL combination210', '5-DE TL combination211', '5-DE RI-DL combination211', '5-DE TL combination212', '5-DE RI-DL combination212', '5-DE TL combination213', '5-DE RI-DL combination213', '5-DE TL combination214', '5-DE RI-DL combination214', '5-DE TL combination215', '5-DE RI-DL combination215', '5-DE TL combination216', '5-DE RI-DL combination216', '5-DE TL combination217', '5-DE RI-DL combination217', '5-DE TL combination218', '5-DE RI-DL combination218', '5-DE TL combination219', '5-DE RI-DL combination219', '5-DE TL combination220', '5-DE RI-DL combination220', '5-DE TL combination221', '5-DE RI-DL combination221', '5-DE TL combination222', '5-DE RI-DL combination222', '5-DE TL combination223', '5-DE RI-DL combination223', '5-DE TL combination224', '5-DE RI-DL combination224', '5-DE TL combination225', '5-DE RI-DL combination225', '5-DE TL combination226', '5-DE RI-DL combination226', '5-DE TL combination227', '5-DE RI-DL combination227', '5-DE TL combination228', '5-DE RI-DL combination228', '5-DE TL combination229', '5-DE RI-DL combination229', '5-DE TL combination230', '5-DE RI-DL combination230', '5-DE TL combination231', '5-DE RI-DL combination231', '5-DE TL combination232', '5-DE RI-DL combination232', '5-DE TL combination233', '5-DE RI-DL combination233', '5-DE TL combination234', '5-DE RI-DL combination234', '5-DE TL combination235', '5-DE RI-DL combination235', '5-DE TL combination236', '5-DE RI-DL combination236', '5-DE TL combination237', '5-DE RI-DL combination237', '5-DE TL combination238', '5-DE RI-DL combination238', '5-DE TL combination239', '5-DE RI-DL combination239', '5-DE TL combination240', '5-DE RI-DL combination240', '5-DE TL combination241', '5-DE RI-DL combination241', '5-DE TL combination242', '5-DE RI-DL combination242', '5-DE TL combination243', '5-DE RI-DL combination243', '5-DE TL combination244', '5-DE RI-DL combination244', '5-DE TL combination245', '5-DE RI-DL combination245', '5-DE TL combination246', '5-DE RI-DL combination246', '5-DE TL combination247', '5-DE RI-DL combination247', '5-DE TL combination248', '5-DE RI-DL combination248', '5-DE TL combination249', '5-DE RI-DL combination249', '5-DE TL combination250', '5-DE RI-DL combination250', '5-DE TL combination251', '5-DE RI-DL combination251', '5-DE TL MEAN', '5-DE RI-DL MEAN', 'Combiner_MEAN_over_combinations', 'Combiner_STD_over_combinations', 'TL_run0', 'RI-DL_run0', 'TL_run1', 'RI-DL_run1', 'TL_run2', 'RI-DL_run2', 'TL_run3', 'RI-DL_run3', 'TL_run4', 'RI-DL_run4', 'TL_run5', 'RI-DL_run5', 'TL_run6', 'RI-DL_run6', 'TL_run7', 'RI-DL_run7', 'TL_run8', 'RI-DL_run8', 'TL_run9', 'RI-DL_run9']
['Neuromorphometrics', 'Destrieux', 'Desikan', nan]
['ROI' 'voxel-vertex' 'combined']
['Neuromorphometrics' 'no' '7 ROIs' '17 ROIs' nan]
"""

# %% Factorial (ANOVA) analysis with all factors
print("############################################################################")
df = data[data.Granularity.isin(['ROI', 'voxel-vertex']) & 
          (data.NormativeModeling_preprocessing == 'no') &
          ((data.Morphometry == 'VBM') | 
           (((data.Morphometry == 'SBM') & (data.Granularity == 'ROI') & data.Atlas.isin(['Destrieux', 'Desikan']) & data.Subcortical.isin(['17 ROIs'])) | 
            ((data.Morphometry == 'SBM') & (data.Granularity == 'voxel-vertex')))) &
          data.Classifier.isin(['EN', 'svm', 'L2LR', 'MLP', 'xgboost', 'SVM-RBF'])]



print("## Tab. 1. Factorial ANOVA of Predictive Performance (ROC-AUC) by explanatory factors : Site, Size, Classifier, Granularity, Morphometry")
lmfact_all = smf.ols("test_ROCAUC~Site + Size  + Classifier + Granularity + Morphometry", df).fit()
print(anova_with_eta_squared(lmfact_all).sort_values(by='Partial_Eta_Squared', ascending=False))

"""
                sum_sq      df           F         PR(>F)  Eta_Squared  Partial_Eta_Squared
Site          6.819942    11.0  102.907544  8.594454e-196     0.263158             0.296876
Morphometry   1.434004     1.0  238.017824   1.630348e-51     0.055333             0.081540
Size          1.098852     1.0  182.388872   2.931821e-40     0.042401             0.063697
Classifier    0.406080     4.0   16.850441   1.187730e-13     0.015669             0.024524
Granularity   0.004440     1.0    0.736940   3.907196e-01     0.000171             0.000275
Residual     16.152420  2681.0         NaN            NaN     0.623267                  NaN
"""
print("""
=> Morphometry and Classifier are both significant, but Morphometry (8.15% of variance explained) account for more than 3 
times more variance as the classifiers (2.45%).
""")

print("## Mean, max, min by Granularity, Morphometry, and Classsifiers")
## Agregate for Granularity, Morphometry, and Classifiers, then compute mean
agregate_byfactor = df.groupby(['Granularity', 'Morphometry', 'Classifier'])['test_ROCAUC'].mean().reset_index()

print("## Tab. 2. Predictive Performance (ROC-AUC) by Granularity and Morphometry")
## Agregate for Granularity, Morphometry,  then compute mean, min, max across Classifiers
print(agregate_byfactor.groupby(['Granularity', 'Morphometry'])['test_ROCAUC'].agg(mean='mean', min='min', max='max'))

"""
## Tab. 2: Predictive Performance (ROC-AUC) by Granularity and Morphometry
                              mean       min       max
Granularity  Morphometry                              
ROI          SBM          0.622976  0.597775  0.647053
             VBM          0.678433  0.637734  0.703231
voxel-vertex SBM          0.628069  0.596501  0.648398
             VBM          0.665449  0.646935  0.685572
"""

print(
"""
=> VBM has a higher performance than SBM, with a mean ROCAUC of 0.678 [0.63-0.70] vs 0.623 [0.60-0.65] for ROI and 0.665 [0.65-0.69] 
vs 0.628 [0.59-0.65] for voxel-vertex
""")


print("## Tab. 3. Predictive Performance (ROC-AUC) of non-deep classifiers")
print(agregate_byfactor.groupby(['Classifier'])['test_ROCAUC'].agg(mean='mean', min='min', max='max').sort_values("mean", ascending=False))

print(
"""
=> No single classifier stands out as the best, with mean ROCAUC ranging from 63.6% to 66.3% across classifiers.
=> Non-linear classifiers (SVM-RBFn LMP, xgboost) do not clearly outperform linear classifiers (EN, L2LR).
"""
)

## Paired t-test to compare VBM vs SBM and voxel-vertex vs ROI, controlling for Site, Size, Classifier, and Granularity or Morphometry
ttest_morphometry = paired_ttest(df, pair_cols=['Site', 'Size', 'Classifier', 'Granularity'], 
        condition_col='Morphometry', levels=['VBM', 'SBM'], value_col='test_ROCAUC')

ttest_granularity = paired_ttest(df, pair_cols=['Site', 'Size', 'Classifier', 'Morphometry'], 
             condition_col='Granularity', levels=['voxel-vertex', 'ROI'], value_col='test_ROCAUC')

ttest_morphGranu = pd.DataFrame([ttest_morphometry, ttest_granularity], index=['Morphometry', 'Granularity'])

print("# Tab. 4 Paired t-test of Predictive Performance (ROC-AUC) for Morphometry and Granularity effects")
print(ttest_morphGranu)

"""
# Tab. 4: Paired t-test of Predictive Performance (ROC-AUC) for Morphometry and Granularity effects
                       Contrast  Mean difference  Standard deviation of differences  T-statistic       P-value
Morphometry           VBM - SBM         0.049431                           0.101970    19.511272  2.584641e-76
Granularity  voxel-vertex - ROI        -0.000933                           0.107651    -0.348883  7.272224e-01
"""

print("""
=> VBM has a significantly higher performance than SBM, with a mean difference of 5% in ROCAUC.
=> Granularity does not have a significant effect, with a mean difference of 0.0009 in ROCAUC between voxel-vertex and ROI.
""")

# %% Focus on ROI-SBM data to test Atlas and Subcortical effects
print("\n############################################################################")
print("ATLAS & Subcortical effect (ROI only)")

print("## Descriptive statistics by Atlas, Morphometry, and Subcortical")
df_roi = data[(data.Granularity == 'ROI') & (data.NormativeModeling_preprocessing == 'no')]

print(df_roi.groupby(['Atlas', 'Morphometry', 'Subcortical'])['test_ROCAUC'].describe().round(3))
"""
                                                    count   mean    std    min    25%    50%    75%    max
Atlas              Morphometry Subcortical                                                                
Desikan            SBM         17 ROIs              540.0  0.620  0.102  0.322  0.549  0.617  0.682  0.961
                               7 ROIs               540.0  0.582  0.097  0.310  0.517  0.577  0.645  1.000
                               no                   540.0  0.574  0.093  0.335  0.510  0.569  0.641  0.980
Destrieux          SBM         17 ROIs              540.0  0.626  0.098  0.275  0.566  0.634  0.690  0.941
                               7 ROIs              1080.0  0.591  0.096  0.275  0.526  0.594  0.657  1.000
                               no                  1080.0  0.584  0.097  0.176  0.523  0.588  0.651  0.980
Neuromorphometrics VBM         Neuromorphometrics   540.0  0.678  0.087  0.373  0.628  0.684  0.730  0.984
"""

print("## Focus on ROI-SBM data to test Atlas and Subcortical effects")
df_roi_sbm = data[(data.Granularity == 'ROI') & (data.NormativeModeling_preprocessing == 'no') & (data.Morphometry == 'SBM')]
df_roi_sbm = df_roi_sbm[~df_roi_sbm.Atlas.isin(['Neuromorphometrics_no_Positives', 'Destrieux_no_Positives'])]

print("## Tab. 5: Factorial ANOVA of Predictive Performance (ROC-AUC), on ROI-SBM based features, by explanatory factors : Site, Size, Classifier, SubCortical, Atlas")
lmfact_roi_sbm = smf.ols("test_ROCAUC~Site + Size + Atlas + Classifier + Subcortical", df_roi_sbm).fit()
print(anova_with_eta_squared(lmfact_roi_sbm).sort_values(by='Partial_Eta_Squared', ascending=False))

"""
## Tab. 5: Factorial ANOVA of Predictive Performance (ROC-AUC), on ROI-SBM based features, by explanatory factors : Site, Size, Classifier, SubCortical, Atlas
                sum_sq      df           F         PR(>F)  Eta_Squared  Partial_Eta_Squared
Site          8.791203    11.0  113.582387  1.570243e-228     0.208579             0.225142
Subcortical   1.326916     2.0   94.290719   8.367483e-41     0.031482             0.042014
Size          0.976050     1.0  138.716234   1.543405e-31     0.023158             0.031251
Classifier    0.724432     4.0   25.739070   4.136925e-21     0.017188             0.023383
Atlas         0.073304     1.0   10.417974   1.257315e-03     0.001739             0.002417
Residual     30.256110  4300.0         NaN            NaN     0.717854                  NaN
"""

print(
"""=>  Subcortical, and Classifier have significant effect. Atlas does not have a significant effect.
Subcortical ROIs have the higher effect size (4.2% of variance explained).
"""
)
print("## Tab. 6: Predictive Performance (ROC-AUC) by Atlas and Subcortical ROIs, on ROI-SBM based features")

# Concatenate the three tables (df_atlasSubcort, df_subcort, df_atlas), keeping mean, and std-dev, and None
agregate_byfactor = df_roi_sbm.groupby(['Atlas', 'Subcortical', 'Classifier'])['test_ROCAUC'].mean().reset_index()

df_atlasSubcort = agregate_byfactor.groupby(['Atlas', 'Subcortical'])['test_ROCAUC'].agg(mean='mean', std='std', min='min', max='max').reset_index()

df_subcort = agregate_byfactor.groupby(['Subcortical'])['test_ROCAUC'].agg(mean='mean', std='std', min='min', max='max').reset_index()
df_subcort['Atlas'] = None#'Desikan+Destrieux'

df_atlas = agregate_byfactor.groupby(['Atlas'])['test_ROCAUC'].agg(mean='mean', std='std', min='min', max='max').reset_index()
df_atlas['Subcortical'] = None#'No+7+17 ROIs'

# Concatenate
perf_atlasSubcort = pd.concat([df_atlasSubcort, df_subcort, df_atlas], ignore_index=True)
perf_atlasSubcort = perf_atlasSubcort.set_index(['Atlas', 'Subcortical'])
print(perf_atlasSubcort.round(5))

"""
                                   mean      std      min      max
Atlas             Subcortical                                     
Desikan           17 ROIs       0.61989  0.02270  0.59500  0.65059
                  7 ROIs        0.58203  0.01046  0.57286  0.59528
                  no            0.57360  0.01267  0.56262  0.59455
Destrieux         17 ROIs       0.62606  0.02090  0.59236  0.64351
                  7 ROIs        0.59075  0.01354  0.57097  0.60465
                  no            0.58392  0.01438  0.56500  0.60190
Desikan+Destrieux 17 ROIs       0.62298  0.02082  0.59236  0.65059
                  7 ROIs        0.58639  0.01230  0.57097  0.60465
                  no            0.57876  0.01388  0.56262  0.60190
Desikan           No+7+17 ROIs  0.59184  0.02566  0.56262  0.65059
Destrieux         No+7+17 ROIs  0.60024  0.02453  0.56500  0.64351
"""
print(
"""
=> Adding Subcortical ROIs improves performance, with a mean ROCAUC of 
62.29% [0.59236  0.65059] for 17 ROIs,
58.04% [0.57286  0.60465] for 7 ROIs, and
57.88% [0.56262  0.60190] for no subcortical ROIs.
=> 
"""
)


print("# Tab. 7: Paired t-test of Predictive Performance (ROC-AUC) for Morphometry and Granularity effects")

ttest_subcortical1 = paired_ttest(df_roi_sbm, pair_cols=['Site', 'Size', 'Classifier', 'Atlas'], 
            condition_col='Subcortical', levels=['17 ROIs', '7 ROIs'], value_col='test_ROCAUC')


ttest_subcortical2 = paired_ttest(df_roi_sbm, pair_cols=['Site', 'Size', 'Classifier', 'Atlas'], 
            condition_col='Subcortical', levels=['7 ROIs', 'no'], value_col='test_ROCAUC')

paired_ttest_morphGranu = pd.DataFrame([ttest_subcortical1, ttest_subcortical2], index=['Subcortical', 'Subcortical'])
print(paired_ttest_morphGranu)

"""
# Tab. 7: Paired t-test of Predictive Performance (ROC-AUC) for Morphometry and Granularity effects
                     Contrast  Mean difference  Standard deviation of differences  T-statistic       P-value
Subcortical  17 ROIs - 7 ROIs         0.036163                           0.082855    17.567313  2.269208e-63
Subcortical       7 ROIs - no         0.007361                           0.060579     4.890782  1.104133e-06
"""

print("""
=> Both comparisons are significant, with 17 ROIs performing significantly better than 7 ROIs,
and 7 ROIs performing significantly better than no subcortical ROIs.
However, the effect size is larger (3.6%) between 17 and 7 ROIs than between 7 and no subcortical ROIs than between 7 and no subcortical ROIs (0.7%).
""")


# %% Preprocessing "Normative Modeling" at ROI granularity
print("\n############################################################################")
print("Normative Modeling preprocessing effect (ROI only)")

d_nn = data[(data.Granularity.isin(['ROI'])) & 
          #(data.NormativeModeling_preprocessing == 'no') &
            ((data.Morphometry == 'VBM') | 
             (((data.Morphometry == 'SBM') & data.Atlas.isin(['Destrieux', 'Desikan']) & data.Subcortical.isin(['17 ROIs'])))) & 
          data.Classifier.isin(['EN', 'svm', 'L2LR', 'MLP', 'xgboost', 'SVM-RBF'])]


# print(describe_factors(d_nn))
print(d_nn.groupby(['Granularity','Morphometry', 'NormativeModeling_preprocessing'])['test_ROCAUC'].agg(mean='mean', std='std'))

print(paired_ttest(d_nn, pair_cols=['Site', 'Size', 'Classifier'], 
            condition_col='NormativeModeling_preprocessing', levels=['yes', 'no'], value_col='test_ROCAUC'))
"""
{'Contrast': 'yes - no',
 'Mean difference': -0.007044316034712805,
 'Standard deviation of differences': 0.10776984868528895,
 'T-statistic': -3.7206092705038913,
 'P-value': 0.00020211644300228903}
"""
print("=> Normative modeling preprocessing lead to a non-significant decrese of performance (0.7%), ")

# %%  Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM data without Normative Modeling preprocessing
# test = describe_factors(data)
# print(describe_factors(data))

d_dl = data[(data.NormativeModeling_preprocessing == 'no') &
            (data.Granularity.isin(['voxel-vertex'])) & 
            (data.Morphometry.isin(['VBM', 'SBM'])) &
            data.Classifier.isin(['5-DE TL MEAN', 'L2LR', 'SVM-RBF'])]


# print(describe_factors(d_dl))
# print(d_dl.groupby(['Size', 'Morphometry', 'Classifier'])['test_ROCAUC'].mean())#.reset_index()

ttest_dl_l2lr = paired_ttest(d_dl[d_dl.Morphometry == 'VBM'], pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['5-DE TL MEAN', 'L2LR'], value_col='test_ROCAUC')
ttest_dl_svm = paired_ttest(d_dl[d_dl.Morphometry == 'VBM'], pair_cols=['Site', 'Size', 'Morphometry'], 
            condition_col='Classifier', levels=['5-DE TL MEAN', 'SVM-RBF'], value_col='test_ROCAUC')

ttest_dl_sml = pd.DataFrame([ttest_dl_l2lr, ttest_dl_svm], index=['Deep-Learning vs L2LR', 'Deep-Learning vs SVM-RBF'])

print("\n############################################################################")
print("Tab. 8: Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM")
print(ttest_dl_sml)

"""
############################################################################
Tab. 8: Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM
                                        Contrast  Mean difference  Standard deviation of differences  T-statistic       P-value
Deep-Learning vs L2LR        5-DE TL MEAN - L2LR         0.038729                           0.057260     7.029146  2.028910e-10
Deep-Learning vs SVM-RBF  5-DE TL MEAN - SVM-RBF         0.036880                           0.062109     6.170929  1.236213e-08
"""

print(
"""=> Deep-Learning significantly outperforms both L2LR and SVM-RBF, with a mean difference of 3.9% in ROCAUC compared to L2LR, and 3.7% compared to SVM-RBF.
"""
)
# %%  Combiners vs individual classifiers
# Combining VBM and SBM features at different granularities (ROI and voxel/vertex) results in the best overall 
# classification performance. Five classifiers are shown, each in a different color. 
# Four are the combiner classifier’s base classifiers: the best-performing classifiers for 
# VBM ROI (SVM-RBF), 
# SBM ROI (EN), 
# SBM vertex-wise (L2LR), and 
# VBM voxel-wise (5-DE TL)
# The other (in brown) is the combiner classifier


mask_vbmroisvm = (data.Granularity == 'ROI') & (data.Morphometry == 'VBM') & (data.Classifier == 'SVM-RBF') & (data.NormativeModeling_preprocessing == 'no')
mask_sbmroienet = (data.Granularity == 'ROI') & (data.Morphometry == 'SBM') & (data.Classifier == 'EN') & (data.Atlas == 'Destrieux') & (data.Subcortical == '17 ROIs') & (data.NormativeModeling_preprocessing == 'no')
mask_sbmvertl2lr = (data.Granularity == 'voxel-vertex') & (data.Morphometry == 'SBM') & (data.Classifier == 'L2LR') & (data.NormativeModeling_preprocessing == 'no')
mask_vbmvoxdl = (data.Granularity == 'voxel-vertex') & (data.Morphometry == 'VBM') & (data.Classifier == '5-DE TL MEAN') & (data.NormativeModeling_preprocessing == 'no')
mask_combiner = (data.Classifier == 'Combiner_MEAN_over_combinations')
mask_tot = (mask_vbmroisvm | mask_sbmroienet) | ((mask_vbmvoxdl | mask_sbmvertl2lr) | mask_combiner)

assert np.all(np.array([np.sum(mask_vbmroisvm), np.sum(mask_sbmroienet), np.sum(mask_vbmvoxdl), np.sum(mask_sbmvertl2lr), np.sum(mask_combiner)]) == 108)
d_comb = data[mask_tot]
d_comb.loc[:, 'Classifier'] = d_comb['Classifier'].replace({
    'SVM-RBF': 'VBM ROI SVM',
    'EN':      'SBM ROI EN',
    'L2LR': 'SBM vertex-wise L2LR',
    '5-DE TL MEAN': 'VBM voxel-wise DL',
    'Combiner_MEAN_over_combinations': 'Combiner'})


print("\n############################################################################")
print("Tab. 8: # Compute mean and std-dev of ROCAUC for each Classifier, for all sizes (average) and for size 700 (max), then merge the two tables")


stat_auc_ave = d_comb.groupby(['Classifier'])['test_ROCAUC'].agg(['mean', 'std'])
stat_auc_max = d_comb[d_comb.Size == 700].groupby(['Classifier'])['test_ROCAUC'].agg(['mean', 'std'])

stat_auc_ave.index = pd.MultiIndex.from_product([stat_auc_ave.index, ['Average']], names=['Classifier', 'Size'])
stat_auc_max.index = pd.MultiIndex.from_product([stat_auc_max.index, ['Max']], names=['Classifier', 'Size'])
stat_auc_merged = pd.concat([stat_auc_ave, stat_auc_max]).sort_index()
# print(stat_auc_merged)

stat_bacc_ave = d_comb.groupby(['Classifier'])['test_BACC'].agg(['mean', 'std'])
stat_bacc_max = d_comb[d_comb.Size == 700].groupby(['Classifier'])['test_BACC'].agg(['mean', 'std'])

stat_bacc_ave.index = pd.MultiIndex.from_product([stat_bacc_ave.index, ['Average']], names=['Classifier', 'Size'])
stat_bacc_max.index = pd.MultiIndex.from_product([stat_bacc_max.index, ['Max']], names=['Classifier', 'Size'])
stat_bacc_merged = pd.concat([stat_bacc_ave, stat_bacc_max]).sort_index()
# print(stat_bacc_merged)


# Add a first-level column index 'Metric' to each DataFrame
stat_auc_merged.columns = pd.MultiIndex.from_product([['ROC-AUC'], stat_auc_merged.columns])
stat_bacc_merged.columns = pd.MultiIndex.from_product([['BACC'], stat_bacc_merged.columns])

# Concatenate along columns
stat_metrics_merged = pd.concat([stat_auc_merged, stat_bacc_merged], axis=1)
# print(stat_metrics_merged)

# Desired order for the Classifier index
desired_order = ['Combiner', 'VBM ROI SVM', 'VBM voxel-wise DL', 'SBM ROI EN', 'SBM vertex-wise L2LR']

# Reorder the rows according to the desired order (for both Size levels)
idx = [(clf, size) for clf in desired_order for size in stat_metrics_merged.index.levels[1] if (clf, size) in stat_metrics_merged.index]
stat_metrics_merged_ordered = stat_metrics_merged.loc[idx]
print(stat_metrics_merged_ordered)


# print(d_comb.groupby(['Size', 'Classifier'])['test_ROCAUC'].mean())#.reset_index()

ttest_comb_vbmroisvm = paired_ttest(d_comb, pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['Combiner', 'VBM ROI SVM'], value_col='test_ROCAUC')

ttest_comb_sbmroienet = paired_ttest(d_comb, pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['Combiner', 'SBM ROI EN'], value_col='test_ROCAUC')

ttest_comb_sbmvertl2lr = paired_ttest(d_comb, pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['Combiner', 'SBM vertex-wise L2LR'], value_col='test_ROCAUC')

ttest_comb_vbmvoxdl = paired_ttest(d_comb, pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['Combiner', 'VBM voxel-wise DL'], value_col='test_ROCAUC')

d_comb2 = d_comb.copy()
d_comb2.loc[d_comb2.Classifier != 'Combiner', 'Classifier'] = "All"
ttest_comb_all = paired_ttest(d_comb2, pair_cols=['Site', 'Size'], 
            condition_col='Classifier', levels=['Combiner', 'All'], value_col='test_ROCAUC')

ttest_comb = pd.DataFrame([ttest_comb_vbmroisvm, ttest_comb_sbmroienet, ttest_comb_sbmvertl2lr, ttest_comb_vbmvoxdl, ttest_comb_all],
                          index=['Combiner vs VBM ROI SVM',
                                 'Combiner vs SBM ROI EN',
                                 'Combiner vs SBM vertex-wise L2LR',
                                 'Combiner vs VBM voxel-wise DL',
                                 'Combiner vs All'])

print("\n############################################################################")
print("Tab. 8: Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM")
print(ttest_comb)

"""
############################################################################
Tab. 8: Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM
############################################################################
Tab. 8: Deep-Learning  vs Standard Machine Learning (SML) classifiers, on voxel-vertex VBM
                                                         Contrast  Mean difference  Standard deviation of differences  T-statistic       P-value
Combiner vs VBM ROI SVM                    Combiner - VBM ROI SVM         0.023016                           0.066929     3.573711  5.293867e-04
Combiner vs SBM ROI EN                      Combiner - SBM ROI EN         0.082735                           0.061680    13.939643  8.391687e-26
Combiner vs SBM vertex-wise L2LR  Combiner - SBM vertex-wise L2LR         0.077849                           0.073016    11.080148  1.827256e-19
Combiner vs VBM voxel-wise DL        Combiner - VBM voxel-wise DL         0.024555                           0.058509     4.361319  2.985712e-05
Combiner vs All                                    Combiner - All         0.052038                           0.070947    15.245251  2.786854e-42""
"""

print(
"""
=> The Combiner significantly outperforms all individual classifiers, with an average mean difference of 5.2% in ROCAUC compared to all individual classifiers.
""")



# %% Keep only ROI with negative univariate associations 
print("\n############################################################################")

"""
Quand on ne corrige pas pour les comparaisons multiples, on a les deux Putamens et Pallidums pour la VBM.
Pour la SBM, les ROIs non corrigées avec des p-values <0.05 et t-values >0:
- Left intraparietal sulcus and transverse parietal area
puis ces ROIs sont des ROIs de ventricules :
- Left lateral ventricle
- Left inferior lateral ventricle
- Third ventricle
- Fourth ventricle
- Left choroid plexus
- Right lateral ventricle
- Right inferior lateral ventricle
- Right choroid plexus

Pour la classif j'ai donc retiré ['lPal_GM_Vol','rPal_GM_Vol', 'lPal_CSF_Vol', 'rPal_CSF_Vol', 'lPut_GM_Vol','rPut_GM_Vol', 'lPut_CSF_Vol', 'rPut_CSF_Vol'] pour la VBM, et
['lh_S_intrapariet_and_P_trans_area', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent', '3rd-Ventricle', '4th-Ventricle', 'Left-choroid-plexus', 'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-choroid-plexus'] pour la SBM.
"""

print("Keep only ROI with negative univariate associations")
data = pd.read_csv("data/df_all_08_03_2026.csv")
data = fix_data(data)

df = data[data.Atlas.isin(['Neuromorphometrics_no_Positives', 'Destrieux_no_Positives'])]
print(describe_factors(df))

#print("## Tab. 1. Factorial ANOVA of Predictive Performance (ROC-AUC) by explanatory factors : Site, Size, Classifier, Granularity, Morphometry")
lmfact_all = smf.ols("test_ROCAUC~Site + Size  + Classifier  + Morphometry", df).fit()
print(anova_with_eta_squared(lmfact_all).sort_values(by='Partial_Eta_Squared', ascending=False))
"""
               sum_sq      df           F        PR(>F)  Eta_Squared  Partial_Eta_Squared
Site         2.149082    11.0   29.595941  1.175218e-54     0.190166             0.234625
Morphometry  1.335001     1.0  202.233608  3.858783e-42     0.118130             0.159965
Classifier   0.475245     4.0   17.998225  2.597164e-14     0.042053             0.063486
Size         0.331211     1.0   50.173772  2.557511e-12     0.029308             0.045113
Residual     7.010560  1062.0         NaN           NaN     0.620343                  NaN
"""

print("""
=> Morphometry and Classifier are both significant, but Morphometry (15.99% of variance explained) account for more than 3 
times more variance as the classifiers (6.35%).
""")

print("## Mean, max, min by Morphometry, and Classsifiers")
## Agregate for Granularity, Morphometry, and Classifiers, then compute mean
agregate_byfactor = df.groupby(['Morphometry', 'Classifier'])['test_ROCAUC'].mean().reset_index()

print("## Tab. 2. Predictive Performance (ROC-AUC) by Morphometry")
## Agregate for Granularity, Morphometry,  then compute mean, min, max across Classifiers
print(agregate_byfactor.groupby(['Morphometry'])['test_ROCAUC'].agg(mean='mean', min='min', max='max'))
"""
                 mean       min       max
Morphometry                              
SBM          0.597435  0.569929  0.617243
VBM          0.667751  0.619165  0.691742
"""

print("""
=> Removing ROI with positive univariate associations: the performance of VBM is only slightly reduced (0.668 vs 0.678), demonstating that the increase of GM volume in BD is not the main driver of VBM performance.
""")

## Paired t-test to compare VBM vs SBM and voxel-vertex vs ROI, controlling for Site, Size, Classifier, and Granularity or Morphometry
ttest_morphometry = paired_ttest(df, pair_cols=['Site', 'Size', 'Classifier'], 
        condition_col='Morphometry', levels=['VBM', 'SBM'], value_col='test_ROCAUC')
print(ttest_morphometry)

{'Contrast': 'VBM - SBM', 'Mean difference': 0.0703167627366684, 'Standard deviation of differences': 0.1256759335274705, 'T-statistic': 13.001804405716578, 'P-value': 8.239520054507903e-34}
print("""
=> VBM still outperforms SBM, with a mean ROCAUC of 0.668 [0.62-0.69] vs 0.597 [0.57-0.62] for SBM, and a mean difference of 7% T = 13.0, P < 0.001 in ROCAUC.
""")


# %% Descriptive statistics

DATAFOLDER="/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/data/processed/"
DATAFOLDER="./data/"

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind, binomtest


def get_participants():
    return pd.read_csv(DATAFOLDER+"participantsBD_763.csv")

def descriptive_statistics(df):
    results = {}

    # (i) Proportion of 'BD' in dx and binomial test vs 50%
    n = len(df)
    results['N'] = n
    n_bd = (df['dx'] == 'BD').sum()
    prop_bd = n_bd / n
    binom_p = binomtest(n_bd, n, 0.5, alternative='two-sided')
    results['BD(N)'] = n_bd
    results['BD(%)'] = float(prop_bd)
    results['BD vs 50% binom p'] = float(binom_p.pvalue)

    # (ii) Chi2 test between sex and dx
    contingency = pd.crosstab(df['sex'], df['dx'])
    chi2, p_chi2, _, _ = chi2_contingency(contingency)
    n_f = (df['sex'] == 'F').sum()
    prop_f = n_f / n
    results['Female (N)'] = float(n_f)
    results['Female (%)'] = float(prop_f)
    results['sex-dx chi2 p'] = float(p_chi2)

    # (iii) Two-sample t-test for age between dx groups
    age_bd = df.loc[df['dx'] == 'BD', 'age']
    age_other = df.loc[df['dx'] != 'BD', 'age']
    t_stat, p_ttest = ttest_ind(age_bd, age_other, nan_policy='omit')
    #results['Age'] = df['age'].mean()
    results['Age (BD)'] = age_bd.mean()
    results['Age (CTL)'] = age_other.mean()
    results['age-dx t-test p'] = float(p_ttest)

    return results

participants = get_participants()
participants['sex'] = participants['sex'].map({0: 'M', 1: 'F'})
participants['dx'] = participants['dx'].map({0: 'CTL', 1: 'BD'})
# participants['age']

def update_dict(d, **kwargs):
    d.update(kwargs)
    return d

stat_desc = [update_dict(descriptive_statistics(df), Study=study, Site=site) for (study, site), 
             df in participants.groupby(['study', 'site'])]

stat_desc.append(update_dict(descriptive_statistics(participants), Study='Total', Site=''))
stat_desc_df = pd.DataFrame(stat_desc)
stat_desc_df.set_index(['Study', 'Site'], inplace=True)
print(stat_desc_df)


"""
Here is the output of the descriptive statistics for each study site and for the total sample:
Group columns:
- BD(N)     BD(%) => N BD (%) significance of 'BD vs 50% binom p' as *, ** or *** for p<0.05, 0.01, 0.001 respectively
- Female (N)  Female (%)  sex-dx chi2 p => N Female (%) significance of 'sex-dx chi2 p' as *, ** or *** for p<0.05, 0.01, 0.001 respectively
- Age (BD)  Age (CTL)  age-dx t-test p => Mean Age BD, CTL significance of 'age-dx t-test p' as *, ** or *** for p<0.05, 0.01, 0.001 respectively
Report only two decimals

                    N  BD(N)     BD(%)  BD vs 50% binom p  Female (N)  Female (%)  sex-dx chi2 p   Age (BD)  Age (CTL)  age-dx t-test p
Study Site                                                                                                                             
BIOBD creteil      72     34  0.472222           0.723948        36.0    0.500000       0.033620  35.352941  35.078947     9.203374e-01
      galway       20     17  0.850000           0.002577        10.0    0.500000       1.000000  41.058824  42.666667     7.867498e-01
      geneve       53     25  0.471698           0.783846        25.0    0.471698       0.696532  32.560000  30.285714     4.790483e-01
      grenoble     32     23  0.718750           0.020062        17.0    0.531250       0.571189  44.000000  41.222222     4.963407e-01
      mannheim     78     40  0.512821           0.909946        43.0    0.551282       1.000000  40.950000  41.368421     8.714562e-01
      pittsburgh   85     57  0.670588           0.002195        60.0    0.705882       0.251366  34.087719  33.464286     7.299074e-01
      udine       126     36  0.285714           0.000002        54.0    0.428571       0.049530  49.953076  34.229888     2.517299e-11
BSNIP Baltimore    80     28  0.350000           0.009683        52.0    0.650000       0.882790  35.500000  44.307692     1.629899e-03
      Boston       51     27  0.529412           0.779768        31.0    0.607843       0.230171  35.481481  33.083333     4.602233e-01
      Dallas       65     23  0.353846           0.024812        42.0    0.646154       0.374083  40.217391  40.833333     8.267764e-01
      Detroit      27      6  0.222222           0.005925        15.0    0.555556       0.043545  44.166667  30.809524     2.618478e-02
      Hartford     74     26  0.351351           0.014080        41.0    0.554054       0.350601  35.692308  36.458333     8.052219e-01
Total             763    342  0.448231           0.004714       426.0    0.558322       0.819828  38.524300  36.768860     4.236256e-02
"""


# %% Feature importance

# Utils
x = np.arange(0, 10).reshape(5, 2)
def stat_summary(x):
    """_summary_

    Parameters
    ----------
    x : _type_
        _description_

    Returns
    -------
    _type_
        _description_
    Example
    -------
    >>> import numpy as np
    >>> import scipy.stats as stats
    stat_summary([1, 2, 3, 4, 5])
    stat_summary(np.arange(0, 10).reshape(5, 2))
    {'mean': 3.0, 'std': 1.5811388300841898, 'zscore': 1.8973665961010275, 'tvalue': 3.1622776601683795, 'pvalue': 0.012701
    """
    n = len(x)
    mean = np.mean(x, axis=0)
    std = np.std(x, ddof=1, axis=0)
    zscore = (mean - 0) / std# if std != 0 else np.nan
    tvalue, pvalue = stats.ttest_1samp(x, 0)
    ci = stats.t.interval(0.95, n-1, loc=mean, scale=std/np.sqrt(n))# if n > 1 else (np.nan, np.nan)
    return {
        'mean': mean,
        'std': std,
        'zscore': zscore,
        'tvalue': tvalue,
        'pvalue': pvalue,
        'ci_lower': ci[0],
        'ci_upper': ci[1]
    }

def roi_stat_summary(df, value_col='test_ROCAUC', roi_col='ROI'):
    summary = []
    for roi, group in df.groupby(roi_col):
        stats_dict = stat_summary(group[value_col])
        stats_dict[roi_col] = roi
        summary.append(stats_dict)
    summary_df = pd.DataFrame(summary)
    summary_df = summary_df.sort_values('pvalue')
    # Move roi_col to be the first column
    cols = [roi_col] + [col for col in summary_df.columns if col != roi_col]
    summary_df = summary_df[cols]
    # Bonferroni correction for multiple comparisons
    n_tests = len(summary_df)
    summary_df['pvalue_bonferroni'] = summary_df['pvalue'] * n_tests
    summary_df['pvalue_bonferroni'] = summary_df['pvalue_bonferroni'].clip(upper=1.0)
    return summary_df


# SBM_ROI_Destrieux_all_subcortical_EN_weights_by_fold_11_03_26.csv   SBM_ROI_haufe_covariances_by_fold_11_03_26.csv   SBM_ROI_haufe_covariances_from_concatenation_11_03_26.csv   VBM_ROI_haufe_covariances_by_fold_11_03_26.csv   VBM_ROI_haufe_covariances_from_concatenation_11_03_26.csv
# SBM_ROI_Destrieux_all_subcortical_EN_weights_by_fold_11_03_26.xlsx  SBM_ROI_haufe_covariances_by_fold_11_03_26.xlsx  SBM_ROI_haufe_covariances_from_concatenation_11_03_26.xlsx  VBM_ROI_haufe_covariances_by_fold_11_03_26.xlsx  VBM_ROI_haufe_covariances_from_concatenation_11_03_26.xlsx


feat_imp_sbm = roi_stat_summary(pd.read_csv("models/feature_importance/SBM_ROI_haufe_covariances_by_fold_11_03_26.csv"),
                                value_col='haufe_coefficients', roi_col='ROI').to_csv("models/feature_importance/SBM_ROI_haufe_covariances_by_fold_11_03_26_summary.csv", index=False)

feat_imp_vbm = roi_stat_summary(pd.read_csv("models/feature_importance/VBM_ROI_haufe_covariances_by_fold_11_03_26.csv"),
                                value_col='haufe_coefficients', roi_col='ROI').to_csv("models/feature_importance/VBM_ROI_haufe_covariances_by_fold_11_03_26_summary.csv", index=False)