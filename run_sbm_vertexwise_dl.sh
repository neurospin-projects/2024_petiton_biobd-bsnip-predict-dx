#!/bin/bash
# Pretraining of the SBM vertex-wise spherical CNN encoder on OpenBHB (deep_learning_sbm/train_ssl_yaware.py).
# The encoder used in the paper is the one saved at epoch 300 (model_epoch_300_encoder.pth), which
# 20_fine_tuning_SBM_vertexwise.py loads from models/SBM_TL/pretrained_model/.
# Fine-tuning (20) is then run as shown in the usage example at the top of 20_fine_tuning_SBM_vertexwise.py.
# Run from the repository root.

# environment (Python 3.10)
python -m venv venv-sbm_dl
source venv-sbm_dl/bin/activate
pip install --upgrade pip setuptools wheel
pip install git+https://github.com/neurospin-deepinsight/surfify@master
pip install iterative-stratification neurocombat-sklearn
python -c "import scipy; import sklearn; import torch; import surfify; print('All imports OK')"

# paths
export BHBDATADIR=/neurospin/brainomics/20_deepint/data/fetchers/openbhb/ico5/
export OUTDIR=/neurospin/signatures/2024_petiton_biobd-bsnip-predict-dx/2022_cambroise_surfaugment/y_aware_sigma5_save_encoders/

# /!\ long run /!\ SimCLR pretraining with the y-aware loss; the weights are saved every 10 epochs in
# $OUTDIR/ssl_scnns/checkpoints/<run id>/
python deep_learning_sbm/train_ssl_yaware.py --datadir $BHBDATADIR --outdir $OUTDIR \
    --latent-dim 128 --batch-size 1024 --normalize --standardize --cutout --blur --noise \
    --learning-rate 2e-3 --epochs 400 --loss-param 2 --sigma_yaware 5
