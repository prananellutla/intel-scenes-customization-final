# Intel Scenes: Practical Customization in PyTorch

## Project Overview

A six-class image classification project using PyTorch and the Intel Image Classification dataset.

**Classes:** Buildings, Forest, Glacier, Mountain, Sea and Street.

The project compares six model configurations, including custom CNNs and ResNet18 transfer learning.


## Dataset
Download Intel Image Classification from Kaggle and extract:
```
data/seg_train/<class>/*.jpg
data/seg_test/<class>/*.jpg
```
`seg_pred` is unlabeled and is not used. Keep data out of Git.

## Environment

| Component | Configuration |
|---|---|
| Language | Python |
| Deep Learning Framework | PyTorch |
| Image Processing | Torchvision |
| Execution Environment | Google Colab |
| Input Image Size | 224 × 224 |
| Batch Size | 64 |
| Optimizer | Adam |
| Main Loss Function | Cross Entropy Loss |

## Accessing the Notebook (Use this notebook to run all the commands)

The project notebook is available as [`Project8_Nellutla_Prana.ipynb`](https://github.com/prananellutla/intel-scenes-customization-final/blob/main/artifacts/notebook_files/Project8_Nellutla_Prana.ipynb.)")

1. Open the GitHub repository.
2. Copy the repository URL.
3. Open [Google Colab](https://colab.research.google.com/).
4. Select **File → Open notebook → GitHub**.
5. Paste the repository URL and select `Project8_Nellutla_Prana.ipynb`.
6. Connect to a runtime (GPU recommended).
7. Ensure the dataset is available in the expected `data/` directory.
8. Execute the notebook cells in sequence.

The notebook contains the data preparation, model training, evaluation and ablation workflows.

## Model Performance

Test results on 3,000 images:

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| ResNet18 Fine-tuned | **92.97%** | **93.05%** |
| ResNet18 Frozen | 90.77% | 90.90% |
| Baseline CNN | 75.37% | 75.39% |
| Custom CNN - Swish | 74.20% | 74.11% |
| Custom CNN - HardSwish | 71.93% | 71.98% |
| Augmented CNN | 71.77% | 71.77% |

## Ablation Study

Validation results:

| Ablation | Configuration | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Activation | ReLU | 77.78% | 78.00% |
| Activation | Swish | 75.71% | 75.90% |
| Activation | HardSwish | 76.14% | 76.32% |
| Loss | Cross Entropy | 75.71% | 75.90% |
| Loss | Label Smoothing | 76.00% | 76.13% |
| Loss | Focal Loss | 75.64% | 75.79% |
| Architecture | Without ResidualConv + SE | 76.28% | 76.30% |
| Architecture | With ResidualConv + SE | 75.71% | 75.90% |

## Artifact Locations

| Location | Contents |
|---|---|
| `src/` | Python implementation |
| `artifacts/checkpoints/` | Model checkpoints and training histories |
| `artifacts/ablation/` | Ablation results |
| `artifacts/final_evaluation/` | Test metrics, confusion matrices and classification reports |
| `artifacts/visualizations/` | Model comparison charts and training curves |
| `artifacts/error_analysis/` | Class-wise metrics and misclassification analysis |
| `artifacts/training_comparision.csv` | Csv file with training comparision values |

_Note:Dataset and model checkpoints are not stored here because of their size. They must be made available before reproducing the experiments._

## Submission Information

- **GitHub Repository:** [[Add repository URL]](https://github.com/prananellutla/intel-scenes-customization-final)
- **Submission Tag:** `v1.0-submission`
- **Commit Hash:** [Add final commit hash]
- **Final Report:** [report.md](report.md)

See `report.md` for the detailed methodology, ablation discussion, class-wise performance, error analysis and practical recommendations.
