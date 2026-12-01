# Against the Grain: Investigating Three CNN Training Strategies for Permeability Prediction in 3D Rock Images

Honours thesis (CVEN4953), Bachelor of Engineering, School of Civil and Environmental Engineering, UNSW Sydney.

## Overview

Deep learning can predict rock permeability directly from 3D micro-CT images, but published models are usually trained on limited data and rarely tested on independent datasets. This project asks:

> How do training strategy and training-data composition affect the accuracy of a pretrained 3D CNN ([Elmorsy et al., 2022](#reference)) when predicting permeability from new rock images?

A dataset of **55,435 subvolumes** (100 × 100 × 100 voxels, 3 µm/voxel) was built from five rock types (four sandstones and one limestone). Reference permeabilities were computed with a pore-scale finite volume solver (PFVS). Five models were then compared.

## Results

Combined test set (sandstone and carbonate), predictions within the 95th percentile of absolute relative error (ARE):

| Model                     | Description                                              | R²   | Mean ARE | Training time |
| ------------------------- | -------------------------------------------------------- | ---- | -------- | ------------- |
| Foundation model          | Pretrained model of Elmorsy et al. (2022), no retraining | 0.45 | 1.45     | n/a           |
| Federated learning        | Simulated: 3 clients fine-tune without sharing raw data  | 0.81 | 0.29     | ~3 hours      |
| Fine tune                 | Foundation model fine-tuned on the new dataset           | 0.87 | 0.25     | ~5 hours      |
| From scratch              | Same architecture, random initial weights                | 0.90 | 0.27     | ~3 days       |
| Fine tune, high perm only | Fine-tuned on high-permeability samples only             | 0.35 | 1.91     | < 1 hour      |

**Key findings**

- The foundation model transferred poorly to the new data (R² = 0.45).
- Federated learning came close to training from scratch on sandstone (R² 0.87 vs 0.93) in a fraction of the time, without pooling raw data.
- On carbonate, fine-tuning and federated learning beat training from scratch, probably because the foundation model had already seen carbonates.
- Retraining on high-permeability samples alone made predictions worse, so training data need to cover a representative range of permeabilities and rock types.

## Repository Structure

```
CVEN4953-Thesis/
├── code/
│   ├── fine_tune.py          # Fine-tune the pretrained foundation model
│   └── from_scratch.py       # Train the 3D CNN from scratch
├── results/
│   ├── final_models/         # Final trained model weights
│   ├── images/               # Figures
│   ├── model_comparison/     # Model comparison outputs
│   └── CVEN4953 Final Presentation.*
└── README.md
```

The final trained weights are in `results/final_models/`. Fine-tuning starts from the pretrained model released by [Elmorsy (2022)](https://github.com/elmorsym1/Permeability-Prediction-Via-3D-CNN), which also provides the network architecture.

## Data

The micro-CT images were collected at the Australian Synchrotron and accessed privately through UNSW. They are not publicly available and are not included in this repository.

## Reference

This work builds on:

Elmorsy, M., El-Dakhakhni, W., & Zhao, B. (2022). _Generalizable Permeability Prediction of Digital Porous Media via a Novel Multi-Scale 3D Convolutional Neural Network_. Water Resources Research, 58(3).  
Code: https://github.com/elmorsym1/Permeability-Prediction-Via-3D-CNN
