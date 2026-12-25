# Model development

## Data

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle, from Kermany et al. (2018). The images are of children aged one to five from one medical centre in Guangzhou, China.

| Split | Normal | Pneumonia | Total |
| :--- | ---: | ---: | ---: |
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

The dataset is not included here.

## Input preparation

Both models take 224 × 224 RGB images. The scaling differs:

| Model | Scaling |
| :--- | :--- |
| Baseline CNN | Pixels divided by 255, giving 0 to 1 |
| ResNet50 | RGB changed to BGR, then ImageNet channel means subtracted, giving about −124 to 151 |

The course version sent 0-to-1 pixels to both. ResNet50 therefore saw a nearly constant input, unlike anything in its training. How much that hurt predictions is not known, because the weights were not available to measure it.

Training images also get small random rotations, zooms and shifts. They are not flipped, because that would put the heart on the wrong side.

## Models

**Baseline CNN**, 6,663,873 parameters: convolution layers with 32, 64, 128 and 128 filters, each followed by max pooling. Then a 256-unit dense layer, 50% dropout and one sigmoid output.

**ResNet50**, 23,850,113 parameters: the ImageNet network without its classifier, then average pooling, a 128-unit dense layer, 40% dropout and one sigmoid output. Transfer learning reuses general features, such as edges and textures, that would be hard to learn from 5,216 images.

## Training settings

These come from the original notebook and are the defaults in `training/train.py`.

| Setting | Baseline CNN | ResNet50 |
| :--- | :--- | :--- |
| Epochs | 12 | 8 with the base frozen, then 5 fine-tuning |
| Learning rate (Adam) | 0.001 | 0.0001, then 0.00001 |
| Batch size | 32 | 32 |
| Class weights | Balanced | Balanced |

Class weights make each normal image count about 2.9 times as much as a pneumonia image, because there are fewer of them.

### Was ResNet50 really fine-tuned?

The project notes were unclear, so I checked the size of the original weights file. Its Git LFS pointer records 169,368,680 bytes. I rebuilt the model both ways and saved each after one training step:

| Rebuilt model | File size |
| :--- | ---: |
| Base frozen | 97,901,696 bytes |
| Last 20 layers fine-tuned | 169,368,560 bytes |

The original is within 120 bytes of the fine-tuned version. The extra space is the optimizer's memory for the unfrozen layers.
