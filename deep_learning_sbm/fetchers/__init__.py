"""
Adapted from experiments/fetchers/__init__.py of https://github.com/neurospin-projects/2022_cambroise_surfaugment
(C. Ambroise, V. Frouin, B. Dufumier, E. Duchesnay and A. Grigis, MixUp brain-cortical augmentations in
self-supervised learning, Machine Learning in Clinical Neuroimaging (MLCN) 2023): the HBN fetcher is removed and the BIOBD-BSNIP fetcher is added.
"""
from .openbhb import (make_all_fetchers as make_openbhb_fetchers,
                      DEFAULTS as openbhb_defaults)
from .biobdbsnip import (make_all_fetchers as make_biobdbsnip_fetchers,
                      DEFAULTS as biobdbsnip_defaults)
