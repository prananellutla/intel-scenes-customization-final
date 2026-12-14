# Intel Scene Classification Using PyTorch
## Final Project Report

### 1. Objective and Dataset

This project develops a six-class scene image classifier using the Intel Image Classification dataset. The classes are **buildings, forest, glacier, mountain, sea, and street**. The training data was split into 90% training and 10% validation data using stratification; the separate test set was reserved for final evaluation.

Images were processed at **224 × 224** resolution and normalized using ImageNet statistics. Training augmentation included random resized cropping, horizontal flipping, and color jitter. The experiments used a batch size of **64**, the **Adam** optimizer, and **five training epochs** for each main model. Cross Entropy Loss was used for the main model comparison.

### 2. Model Design and Selection

Six configurations were compared: Baseline CNN, Augmented CNN, Custom CNN with Swish, Custom CNN with HardSwish, ResNet18 with a frozen backbone, and ResNet18 with a fine-tuned backbone.

The custom CNN experiments investigated alternative activation functions and additional architectural components. The transfer-learning experiments used ResNet18 pretrained weights. In the frozen configuration, the backbone weights were kept fixed and only the classification head was trained. In the fine-tuned configuration, the backbone was also updated. The learning rate was **0.001** for the five other model configurations and **0.0001** for fine-tuned ResNet18 to support smaller updates to pretrained weights.

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| ResNet18 Fine-tuned | **92.97%** | **93.05%** |
| ResNet18 Frozen | 90.77% | 90.90% |
| Baseline CNN | 75.37% | 75.39% |
| Custom CNN – Swish | 74.20% | 74.11% |
| Custom CNN – HardSwish | 71.93% | 71.98% |
| Augmented CNN | 71.77% | 71.77% |

**Best model: fine-tuned ResNet18.** It achieved the highest test accuracy and Macro-F1, outperforming the frozen ResNet18 by approximately 2.20 percentage points in accuracy. This indicates that adapting the pretrained feature extractor to the scene dataset was beneficial. The baseline CNN is much smaller, with **94,246 parameters**, compared with approximately **11.18 million** parameters for ResNet18, but its test accuracy was substantially lower. Therefore, fine-tuned ResNet18 is the preferred model when predictive performance is the priority.

### 3. Ablation Study

The ablation experiments used five epochs and a learning rate of 0.001. They compared activation functions, loss functions, and the inclusion of ResidualConv and Squeeze-and-Excitation (SE) components. The following are **validation** results, not test results.

| Ablation Group | Configuration | Validation Accuracy | Validation Macro-F1 |
|---|---|---:|---:|
| Activation | ReLU | **77.78%** | **78.00%** |
| Activation | Swish | 75.71% | 75.90% |
| Activation | HardSwish | 76.14% | 76.32% |
| Loss | Cross Entropy | 75.71% | 75.90% |
| Loss | Label Smoothing | **76.00%** | **76.13%** |
| Loss | Focal Loss | 75.64% | 75.79% |
| Architecture | Without ResidualConv + SE | **76.28%** | **76.30%** |
| Architecture | With ResidualConv + SE | 75.71% | 75.90% |

**Ablation observations:**

- **Activation:** ReLU gave the best validation result among the three tested activations. HardSwish performed slightly better than Swish, but neither exceeded ReLU in this experiment.
- **Loss:** Label Smoothing produced a small improvement over standard Cross Entropy. Focal Loss did not improve Macro-F1 in the tested configuration.
- **Architecture:** The model without the combined ResidualConv and SE components performed slightly better than the version containing both. This suggests that the added components did not provide a benefit under the tested setup. Since the two components were tested together, their individual effects cannot be separated from this experiment.

These results show that additional complexity does not automatically improve validation performance; the effect depends on the complete model and training configuration.

### 4. Error Analysis

The fine-tuned ResNet18 was evaluated on **3,000 test images** and misclassified **211 images**. Its overall Macro Precision was **93.00%**, Macro Recall was **93.18%**, and Macro-F1 was **93.05%**.

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Buildings | 90.85% | 93.14% | 91.98% |
| Forest | 98.14% | 100.00% | 99.06% |
| Glacier | 92.34% | 84.99% | 88.51% |
| Mountain | 88.35% | 89.52% | 88.93% |
| Sea | 94.39% | 99.02% | 96.65% |
| Street | 93.91% | 92.42% | 93.16% |

Forest had the highest recall (100%), followed by sea (99.02%). Glacier had the lowest recall (84.99%), making it the most challenging class.

The most frequent confusion pairs were:

| Actual Class | Predicted Class | Images |
|---|---|---:|
| Glacier | Mountain | 59 |
| Mountain | Glacier | 38 |
| Street | Buildings | 35 |
| Buildings | Street | 27 |

The glacier–mountain confusion is consistent with visual similarity between landscape scenes. Buildings and street scenes also share urban structures, which can make the dominant scene category difficult to distinguish. The misclassified-image samples provide concrete examples of these errors and show that some images contain visual characteristics associated with more than one class.

### 5. Practical Recommendations and Conclusion

- **Desktop/server use:** Fine-tuned ResNet18 is recommended when classification quality is the main requirement. It achieved 92.97% test accuracy and 93.05% Macro-F1.
- **Mobile or resource-constrained use:** The Baseline CNN is a candidate for deployment evaluation because it has only 94,246 parameters and a much smaller checkpoint than ResNet18. Its lower test accuracy (75.37%) is an important trade-off. The available inference measurements were collected in Colab, not on a mobile device; therefore, mobile latency, memory use, and power consumption must be benchmarked on the target device before deployment.

Overall, fine-tuning ResNet18 provided the strongest test performance. The ablation study found ReLU and Label Smoothing to be the strongest tested choices in their respective comparisons, while adding ResidualConv and SE together did not improve the tested validation result. Further work could focus on reducing glacier–mountain confusion through targeted data augmentation and evaluating model compression or quantization for mobile deployment.
