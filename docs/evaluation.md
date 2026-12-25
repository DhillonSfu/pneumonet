# Evaluation

Three kinds of numbers exist for this project. They should not be mixed.

## 1. Recorded test run

The original notebook tested both models on the full Kaggle test split in July 2026, with a threshold of 0.5.

| Model | True normal | False alarm | Missed | True pneumonia |
| :--- | ---: | ---: | ---: | ---: |
| Baseline CNN | 185 | 49 | 16 | 374 |
| ResNet50 | 180 | 54 | 12 | 378 |

The scores in the README are calculated from these counts.

**How far to trust them:** the counts were written down when the notebook ran, but the notebook's output was not kept. They do pass two checks. Each matrix adds up to 234 normal and 390 pneumonia images, exactly the test split. Their F1 scores also match the ones noted at the time (0.92 and 0.9197).

## 2. Earlier placeholder numbers

Earlier project material showed 88.7% accuracy for the CNN and 94.1% for ResNet50. Those were placeholders from before training, not model results, so this repository does not use them.

They also contradict themselves. These are the stated scores next to the scores calculated from the matrices shown with them:

| Model | | Accuracy | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Baseline CNN | Stated | 88.7% | 86.2% | 84.9% | 85.5% |
| | Calculated | 88.6% | 89.4% | 88.2% | 88.8% |
| ResNet50 | Stated | 94.1% | 93.2% | 92.1% | 92.6% |
| | Calculated | 96.1% | 96.4% | 96.0% | 96.2% |

Those matrices add up to 876 images, but the test split has 624.

## 3. Independent reproduction

**Not done.** The trained weights are not in this repository. With weights and the dataset in place, this command tests a model through the same preprocessing the API uses:

```bash
python training/evaluate.py resnet --data data/chest_xray
```

## Reading the scores

- **Accuracy:** (TP + TN) / all images
- **Recall:** TP / (TP + FN), the share of pneumonia images caught
- **Specificity:** TN / (TN + FP), the share of normal images cleared
- **Precision:** TP / (TP + FP), the share of pneumonia answers that were right
- **F1:** the balance of precision and recall

The intervals are 95% Wilson intervals. The two accuracy intervals overlap almost completely, so this test cannot say which model is better. The interval treats images as independent, but some patients have several, so the real uncertainty is somewhat larger.

To print every number on this page:

```bash
cd backend && python -m pneumonet.metrics
```
