# PneumoNet

**Deep learning for chest X-ray classification**

[![CI](https://github.com/DhillonSfu/pneumonet/actions/workflows/ci.yml/badge.svg)](https://github.com/DhillonSfu/pneumonet/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-0b1f3a)
![TensorFlow 2.17](https://img.shields.io/badge/TensorFlow-2.17-0b1f3a)
![Flask 3](https://img.shields.io/badge/Flask-3.0-0b1f3a)
![TypeScript](https://img.shields.io/badge/TypeScript-Vite-0b1f3a)

A web app that classifies chest X-rays as normal or pneumonia with two models, a CNN trained from scratch and a fine-tuned ResNet50, and shows what influenced each answer with Grad-CAM.

> **For education only.** This is not a medical device. Do not use it for health decisions.

![PneumoNet home page: image upload and model selection](assets/screenshots/home.png)

## Result: ResNet50 did not beat the simple CNN

On the 624 images of the Kaggle test split, the CNN got 559 right and ResNet50 got 558.

| Model | Accuracy (95% CI) | Recall | Specificity | Precision | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | 89.6% (86.9–91.7) | 95.9% | 79.1% | 88.4% | 92.0% |
| ResNet50 | 89.4% (86.8–91.6) | 96.9% | 76.9% | 87.5% | 92.0% |

- **Both models catch most pneumonia cases.** The CNN missed 16 of 390, and ResNet50 missed 12.
- **Both raise many false alarms.** They wrongly flagged 49 and 54 of the 234 normal X-rays.
- **Always answering "pneumonia" would score 62.5%,** because the test set is unbalanced.

![Scores with confidence intervals, and both confusion matrices](assets/screenshots/results.png)

These counts come from the original July 2026 test run. They have not been reproduced here, because the trained weights are not in this repository. [Evaluation](docs/evaluation.md) explains how they were checked.

## My contributions

PneumoNet began as a four-person project for CMPT 310 (Artificial Intelligence) at Simon Fraser University. The team's report credits me, Parmvir Singh Dhillon, with:

- the baseline CNN
- the ResNet50 transfer-learning model
- the evaluation dashboard, shared with Matthew Yu

| Teammate | Credited work |
| :--- | :--- |
| Matthew Yu | Image upload and validation, prediction screen, evaluation dashboard (shared) |
| Damon Yiu | Image preprocessing |
| Thiet Quang Vo | Grad-CAM |
| Whole team | Flask API |

**This repository is a new version, not a copy of the team's code.** I rebuilt the app in December 2026 with AI coding assistance. The model designs and training settings come from my part of the original project.

## What changed from the course version

| Problem in the course version | Now |
| :--- | :--- |
| With no trained weights, the app showed a mock prediction that looked real | It says the weights are missing and predicts nothing |
| A text file renamed to `.png` was called "PNEUMONIA, 92%" | Files are decoded and checked first |
| ResNet50 was trained on ImageNet-style inputs but served pixels scaled to 0–1 | Each model gets its training preprocessing, checked by a test |
| Images were resized differently in training and in the app | Both use nearest-neighbour resizing |
| Bacterial and viral percentages were shown, but no model produced them | Removed |
| `npm run build` failed | Type checks, tests and build run in CI |

## How it works

```mermaid
flowchart LR
    A[Upload in browser] --> B[Check type and size]
    B --> C[Flask API<br/>decode and verify]
    C --> D{Weights<br/>installed?}
    D -- No --> E[503 error<br/>no prediction]
    D -- Yes --> F[Resize to 224 × 224<br/>scale for chosen model]
    F --> G[CNN or ResNet50]
    G --> H[Score ≥ 0.5?<br/>Pneumonia or normal]
    H --> I[Grad-CAM heatmap]
    I --> J[Result and overlay]
```

- **Baseline CNN:** four convolution blocks and a dense layer, 6.7M parameters, trained from scratch.
- **ResNet50:** pretrained on ImageNet, with a new classification head and its last 20 layers fine-tuned.
- **Grad-CAM:** finds the regions that pushed the model towards its answer. It explains the model, not the disease.

More detail: [architecture](docs/architecture.md) · [model development](docs/model-development.md) · [evaluation](docs/evaluation.md) · [limitations](docs/limitations.md)

## Run it

You need Python 3.12 and Node.js 22.

```bash
git clone https://github.com/DhillonSfu/pneumonet.git
cd pneumonet

# API, at http://127.0.0.1:5000
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
python backend/app.py
```

```bash
# Web app, in a second terminal, at http://localhost:5173
cd frontend
npm ci
npm run dev
```

The results dashboard works right away. Predictions need trained weights.

### Add trained weights

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) into `data/chest_xray`, then train. A GPU is strongly recommended.

```bash
pip install -r training/requirements.txt
python training/train.py baseline --data data/chest_xray
python training/train.py resnet --data data/chest_xray
python training/evaluate.py baseline --data data/chest_xray
```

Weights are saved to `backend/models/`, where the API finds them. New training runs will not match the scores above exactly.

## API

| Request | Purpose |
| :--- | :--- |
| `GET /api/health` | Shows whether each model is ready, missing, an LFS pointer or broken |
| `POST /api/predict` | Form fields: `image` (JPG or PNG, up to 10 MB) and `model` (`baseline` or `resnet`) |

A prediction returns `label`, `confidence`, `pneumonia_probability`, `threshold`, `heatmap` and `heatmap_error`. Errors have a `code` and a `message`. [Architecture](docs/architecture.md#errors) lists them.

## Tests

```bash
pip install -r backend/requirements-dev.txt
pytest                           # 48 tests; 2 skip without trained weights
cd frontend && npm test          # 12 tests
```

The tests use random pixels and untrained networks, never patient images. They check that the software works, not how accurate the models are.

## Repository

```text
backend/     Flask API, preprocessing, Grad-CAM, metrics and tests
frontend/    Vite and TypeScript web app and tests
training/    Model definitions, training and evaluation scripts
results/     Confusion matrices used by the dashboard and the tests
docs/        Architecture, model development, evaluation, limitations
```

## Limitations and next steps

- The images are of children aged one to five from one hospital, so results may not carry over to anyone else.
- The dataset's validation split has only 16 images, too few to tune on.
- The app will score any picture, even one that is not an X-ray.

Next, I would retrain with a larger validation split grouped by patient, choose the threshold on that split, and test on data from another hospital.

## References

- Kermany et al. (2018). [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010). *Cell*.
- Kermany, Zhang and Goldbaum (2018). [Chest X-ray images dataset](https://data.mendeley.com/datasets/rscbjbr9sj/2). Mendeley Data, CC BY 4.0.
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
- Selvaraju et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391). ICCV.

No open-source licence is granted. The original course project belongs to its four authors.
