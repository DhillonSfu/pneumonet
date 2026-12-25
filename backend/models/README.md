# Model weights

Trained weights are not included in this repository. Put them here:

| Model | File name |
| :--- | :--- |
| Baseline CNN | `baseline_model.h5` or `baseline_model.keras` |
| ResNet50 | `resnet_model.h5` or `resnet_model.keras` |

To create them, run `training/train.py`. See [model development](../../docs/model-development.md).

A Git LFS pointer (a text file of about 130 bytes) is not a model. The API detects one and reports `lfs_pointer` instead of loading it.
