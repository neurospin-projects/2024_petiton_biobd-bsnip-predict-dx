"""
Fetcher for the BIOBD-BSNIP data, written for this project on the model of experiments/fetchers/openbhb.py of
https://github.com/neurospin-projects/2022_cambroise_surfaugment
(C. Ambroise, V. Frouin, B. Dufumier, E. Duchesnay and A. Grigis, MixUp brain-cortical augmentations in
self-supervised learning, Machine Learning in Clinical Neuroimaging (MLCN) 2023) (same code, without the docstrings).
"""
import os
import pandas as pd
from .multiblock_fetcher import fetch_multiblock_wrapper

DEFAULTS = {
    "multiblock": {
        "test_size": None, "seed": 42,  # None forces use of predefined splits
        "stratify": ["age", "sex", "site"], "discretize": ["age"],
        "blocks": ["surface-lh", "surface-rh"]
    }
}

def get_train_test_split_wrapper(datasetdir):
    def get_train_test_split():
        subject_column_name = "participant_id"
        subjects = None
        subjects_test = None
        if os.path.exists(os.path.join(datasetdir, "train_subjects.tsv")):
            subjects = pd.read_table(os.path.join(
                datasetdir, "train_subjects.tsv"))[subject_column_name].values
        if os.path.exists(os.path.join(datasetdir, "test_subjects.tsv")):
            subjects_test = pd.read_table(os.path.join(
                datasetdir, "test_subjects.tsv"))[subject_column_name].values
        return subjects, subjects_test
    return get_train_test_split

def make_all_fetchers(datasetdir):
    fetchers = {}
    fetchers["multiblock"] = fetch_multiblock_wrapper(
        datasetdir=datasetdir,
        defaults=DEFAULTS["multiblock"],
        get_train_test_split=get_train_test_split_wrapper(datasetdir)
    )
    return fetchers