# Evaluation & Analysis

Full experimental results for the coarse-to-fine image classification study. See [README.md](README.md) for the project overview and methodology summary.

**Contents**
- [Evaluation Protocol](#evaluation-protocol)
- [Task 1 - Coarse-Grained Results](#task-1---coarse-grained-results)
- [Task 2 - Fine-Grained Results](#task-2---fine-grained-results)
- [Held-Out Test Results](#held-out-test-results)
- [Feature Analysis](#feature-analysis)
- [Model Analysis](#model-analysis)
- [Linear Separability (t-SNE)](#linear-separability-t-sne)
- [Error Analysis](#error-analysis)
- [Coarse-to-Fine Reflection](#coarse-to-fine-reflection)
- [Conclusions](#conclusions)
- [References](#references)

---

## Evaluation Protocol

- **Metric**: accuracy (classes are roughly balanced in both datasets).
- **Model selection**: for model selection as well as hyperparameter tuning, the training set was split into a train and validation set, to prevent the idea of "p-hacking" where model/hyperparameter selection would lead to training on the test set. 5-fold cross-validation was used with the metric of accuracy, to ensure the training and validation of every item in the dataset. Each fold was also stratified, to keep the class distributions consistent between the training data and test data, reducing model and evaluation bias.
- **Leakage prevention**: through the pipeline function, all features were normalised prior to training, as all three models heavily benefit from the features being at similar relative scales. `Pipeline` was specifically used to prevent leakage from the scaler seeing the test fold's μ and σ, which would cause an inflation in cross-validation scores.
- **Hyperparameter tuning**: each model was trained/evaluated using the baseline and hyperparameter tuning, comparing the significant impacts of tuning on the accuracy of the models. SVM's tuned hyperparameter was the penalty term `C`, while K-NN's tuned hyperparameter was its `K` nearest neighbours. Neural networks on the other hand have two hyperparameters to be tuned: the hidden layer size and the L2 regularisation term `α`. It was decided to use Randomized Search instead of Grid Search, for the sake of efficiency over iterating over all the hyperparameter combinations.
- **Final test evaluation**: predictions on the unlabelled held-out test sets, scored externally via Kaggle (private leaderboard = 100% of test data).

Throughout, **Accuracy** refers to model accuracy with no hyperparameter tuning and **Accuracy (T)** is with hyperparameter tuning.

---

## Task 1 - Coarse-Grained Results

### Combined handcrafted features (baseline)

All three provided feature sets (HOG-PCA, colour histograms, additional low-level features) combined, ~221 dimensions.

| Model | Accuracy | Accuracy (T) |
|---|---|---|
| SVM (linear kernel) | 0.5376 | 0.5421 |
| Neural Network | 0.4981 | 0.5474 |
| K-NN | 0.2600 | 0.2616 |

Tuned parameters: SVM `C = 100`; NN hidden layers `(400, 200)`, `α = 0.1`; K-NN `K = 11`.

### Individual handcrafted feature sets (untuned)

| Feature Set | SVM | NN | K-NN |
|---|---|---|---|
| HOG-PCA | 0.4256 | 0.3797 | 0.1973 |
| Colour histogram | 0.2077 | 0.2213 | 0.2037 |
| Additional features | 0.4544 | 0.4432 | 0.3259 |

### ViT-B/16 embeddings (768-dim)

| Model | Accuracy | Accuracy (T) |
|---|---|---|
| SVM (linear kernel) | 0.9443 | 0.9624 |
| Neural Network | **0.9629** | **0.9632** |
| K-NN | 0.9517 | 0.9530 |

Tuned parameters: SVM `C = 0.1`; NN hidden layers `(519, 259)`, `α = 0.01`; K-NN `K = 11`.

---

## Task 2 - Fine-Grained Results

Task 2 follows the same routine as Task 1 for the sake of comparison. A notable extension was using a different feature extractor (RegNet), experimenting whether a typical CNN can produce a more accurate output compared to the transformer network of ViT, considering the smaller dataset.

### Combined handcrafted features (baseline)

| Model | Accuracy | Accuracy (T) |
|---|---|---|
| SVM (linear kernel) | 0.2134 | 0.2733 |
| Neural Network | **0.2614** | 0.2637 |
| K-NN | 0.1294 | 0.1487 |

Tuned parameters: SVM `C = 0.1`; NN hidden layers `(400, 200)`, `α = 0.1`; K-NN `K = 25`.

### Individual handcrafted feature sets (untuned)

| Feature Set | SVM | NN | K-NN |
|---|---|---|---|
| HOG-PCA | 0.1726 | 0.1679 | 0.1127 |
| Colour histogram | 0.2086 | 0.1798 | 0.1390 |
| Additional features | 0.2806 | 0.2255 | 0.1704 |

### ViT-B/16 embeddings

| Model | Accuracy | Accuracy (T) |
|---|---|---|
| SVM (linear kernel) | 0.9496 | 0.9496 |
| Neural Network | **0.9497** | **0.9568** |
| K-NN | 0.8970 | 0.9112 |

Tuned parameters: SVM `C ∈ {1, 10, 100}` (tied - see [Coarse-to-Fine Reflection](#coarse-to-fine-reflection)); NN hidden layer `(100,)`, `α = 0.1`; K-NN `K = 21`.

### RegNet-Y-16GF embeddings (untuned)

| Model | Accuracy |
|---|---|
| SVM (linear kernel) | **0.9713** |
| Neural Network | 0.9640 |
| K-NN | 0.9353 |

---

## Held-Out Test Results

Kaggle-scored accuracy on the unseen test sets.

### Task 1 (ViT features)

| Model | Test Accuracy |
|---|---|
| SVM (linear kernel) | 0.9710 |
| Neural Network | **0.9758** |
| K-NN | 0.9548 |

### Task 2 (ViT + RegNet features)

| Model | Test Accuracy |
|---|---|
| SVM (ViT) | 0.9222 |
| Neural Network (ViT) | 0.9333 |
| K-NN (ViT) | 0.8777 |
| **SVM (RegNet)** | **0.9444** |
| Neural Network (RegNet) | 0.9333 |

---

## Feature Analysis

The combination of the provided features - HOG-PCA, colour histogram, and additional features - has subpar accuracies for Task 1, wherein the maximum accuracy is seen with SVM (0.5376) and the minimum with K-NN (0.2600), with only small improvements upon fine-tuning the parameters. When analysing the accuracies of these features separately, the accuracies are notably worse for SVM and NN, while better for K-NN - reflective of how K-NN suffers from the curse of dimensionality [1]. Accuracies worsen for Task 2: the maximum accuracy comes from Neural Networks (0.2614) and the minimum from K-NN (0.1294).

The reason why these features perform badly can be explained by looking at what exactly these features represent. HOG aims to capture shapes and structures of images by first converting them to grayscale. Although this works when image classes have significantly different shapes, when classes become finer - such as Task 2, where birds are classified - this method of classification suffers heavily. Colour histograms follow a similar issue, relying on the uniqueness of the colour distributions of the classes to be accurate. They are also subject to the noise of the background, making it difficult to classify the same animal in front of a different background. The additional features, comprised of edge density, texture variance and average colour channels, perform the best individually out of the three provided datasets, as they combine low-level features such as colour and shape.

The low accuracies for Task 1, combined with the sharper decline in Task 2, emphasise a fundamental limitation shared by all three feature sets: **the spatial information of the image is lost**. The feature sets discard the location of the features relative to the image, which is detrimental for fine-grained classification where information such as claw position relative to branch, or beak shape relative to body, is lost.

This led to the choice of using the ViT feature extractor from the images as a replacement for the three provided feature sets. A Vision Transformer "leverages self-attention to effectively capture both local and global patterns within images" [2], allowing for superior extraction of meaningful features from the images. Similarly to traditional ResNet models which use convolutional layers, ViT uses positional embeddings and self-attention as a means to preserve spatial relations in the data. Given a larger dataset, pretrained ViT models reign superior over classical ResNet-based models [3], which is why ImageNet-1k with SWAG weights was used. The model first gets trained using the SWAG dataset comprising 3.6B Instagram images and associated hashtags, and is then fine-tuned on ImageNet-1k, providing richer visual representations than standard ImageNet pretraining alone. The specific model used was ViT-B/16 with ImageNet SWAG weights, with the classification head removed to extract the 768-dimensional embeddings.

The results are highly reflective of this: using ViT features brings a significant improvement in accuracy, with a minimum accuracy of 0.9443 by SVM and a maximum of 0.9629 with Neural Networks on Task 1; and a minimum of 0.8970 by K-NN and a maximum of 0.9497 by Neural Networks on Task 2.

---

## Model Analysis

As discussed above, the curse of dimensionality has a large impact on K-NN models, leading to decreased accuracy compared to SVM and NN, which perform well with large feature sets. This is directly the reason why K-NN is the worst performer across both tasks. However, the biggest improvement can be seen as K-NN moves from the baseline (0.2600) to ViT features (0.9517) - from a 221-dimensional feature space to a 768-dimensional feature space. Through this, it can be concluded that **the quality of features can override the curse of dimensionality** in this case. ViT ensures that these 768-dimensional embeddings encode semantically rich representations of data, which are related to each other, while the combined dataset comprises three merged independent sets of data, which are of varying relevance.

SVMs overall score significantly better than K-NN. This is due to SVMs considering the importance of each attribute, compared to geometric methods that assume each attribute is equally important, allowing them to capture relationships between different features without explicit feature engineering. The discrepancy in the performance of SVM for Task 2 is notably significant, scoring 0.2733 on baseline features against 0.9496 on ViT features. This significant difference is due to the main assumption of the Linear SVM model chosen, which uses the One-Versus-All model: each group must be separated by a line from every other group (see [t-SNE analysis](#linear-separability-t-sne) below).

Neural Networks also score better than K-NN and similarly to SVMs for both tasks. Neural networks are directly designed for representation learning, wherein training performs automatic feature engineering, each layer learning new combinations as well as simple and abstract patterns relevant to the classification. This is what allows them to also perform better than K-NN in the baseline comparison.

Although Neural Networks are highly generalisable and make limited assumptions about the underlying data, their issue lies in the performance hit as well as hyperparameter tuning. Neural Networks require heavy compute compared to the other two models, and during analysis it was concluded that the true optimal solution for the hidden layer and `α` sizes was unable to be met due to hardware limitations. Certain hidden-layer guidelines were followed [5], however some adjustments were made due to the execution time taking too long. It was also found through Task 1 that the tuned hyperparameters that yielded the highest cross-validation accuracy actually led to a lower accuracy during held-out testing, compared to the baseline model. This hints at the idea that the tuning that occurred in this scenario may have overfitted to the validation folds, leading to a worse generalisable result when it came to testing time.

For Task 2, to compare the performance of a transformer model such as ViT with a traditional convolutional neural network, the model RegNet was used - similar to ResNet but with certain optimisations, and trained on the same ImageNet-1k + SWAG weights, to allow for a closer comparison. The accuracy of the SVM linear kernel with RegNet features (0.9713) exceeds that of the ViT Neural Network (0.9568), and performed the best in the Task 2 held-out test (0.9444).

---

## Linear Separability (t-SNE)

To visualise whether there is linear separability in the data, t-SNE was used, which "visualises high-dimensional data by giving each datapoint a location in a two-dimensional map" [4]. Plots are generated in the notebooks:

| Representation | Structure |
|---|---|
| Baseline, Task 1 (`task1.ipynb`) | No visible cluster structure |
| ViT, Task 1 (`task1.ipynb`) | Distinct, linearly separable groups |
| Baseline, Task 2 (`task2.ipynb`) | No signs of any separate clusters being formed |
| ViT, Task 2 (`task2.ipynb`) | Relatively significant groups picked up |
| RegNet, Task 2 (`task2.ipynb`) | Clusters with more separation than the ViT features |

The baseline plot for Task 2 exemplifies the poor performance of SVM, as the combined features dataset does not show any signs of separate clusters being formed. On the other hand, with the ViT features, the t-SNE picks up on some relatively significant groups, explaining the sharp increase in classification accuracy. A similar result can be seen for Task 1, wherein ViT is able to create distinct linearly separable groups. Compared to Task 2, the Task 1 groups are a lot more separated - due to the nature of the data, as differences between bird classes are a lot finer than between animal classes. Finally, RegNet is able to cluster the Task 2 data into groups with more separation than the ViT features, mirroring its accuracy edge.

---

## Error Analysis

For Task 1, with the neural network on ViT features, **cats are the most confused class** at 0.90 accuracy. The lack of accuracy in cats can be explained by the high intra-class variation, where the training data has a large range of cat breeds and poses which can confuse the model as to what traits to learn. As dogs also share this issue of breeds and poses, this leads to cats being misclassified the most as dogs and vice versa (cat→dog 6.7%, dog→cat 6.1%).

Task 2, using the neural network with ViT features, has two groups of birds that get misclassified the most: the Herring Gull (0.86), the Ring-Billed Gull (0.88), the Wilson's Warbler (0.90), and the Yellow Warbler (0.83). As suggested by the names, the model is struggling to differentiate between the two species of Gulls and Warblers, which is expected given the subtle visual differences between the pairs. However, the SVM with RegNet features has higher classification accuracies (0.90, 0.88, 1.00, 0.90 respectively), showing it has picked up more strongly on the differentiation between these bird species.

| Confused Pair | Recall (ViT + MLP) | Recall (RegNet + SVM) |
|---|---|---|
| Herring Gull ↔ Ring-Billed Gull | 0.86 / 0.88 | 0.90 / 0.88 |
| Wilson's Warbler ↔ Yellow Warbler | 0.90 / 0.83 | 1.00 / 0.90 |

---

## Coarse-to-Fine Reflection

As discussed in the feature analysis, accuracy in Task 2 for the baseline features tanked compared to Task 1, as the features are weak in distinguishing between fine-grained classes. Even with the high-quality features from ViT, accuracy still decreases from Task 1 to Task 2 - explained by not only the fine-grained classification, but also the lack of data provided for training. However, the steeper drop in best-model accuracy from Task 1 to Task 2 on baseline features (0.54 to 0.26), compared to ViT features (0.96 to 0.95), highlights that **learned representations generalise better across classification granularities**.

An important point to observe is that tuning the `C` value is insensitive in Task 2 compared to Task 1 (identical cross-validation accuracy across `C ∈ {1, 10, 100}` on ViT features). This represents another limitation of a small dataset, wherein there is less ambiguity as to which side the data should fall - not because the classes are necessarily well separated, but due to the lack of data points.

---

## Conclusions

In summary, it was found that for both classification problems, **the factor that mattered the most was the features used for training**. ViT and RegNet greatly outperformed the provided features as they extract embeddings using pretrained weights trained on billions of images. Across both tasks, Neural Networks and SVM outperformed K-NN consistently, due to their abilities to do their own respective forms of feature selection. For the fine-grained classification case, the classical CNN RegNet outperformed ViT, showing that a transformer-based model, although newer, is not always superior.

---

## References

1. N. Kouiroukidis and G. Evangelidis, "The effects of dimensionality curse in high dimensional kNN search," *15th Panhellenic Conference on Informatics*, IEEE, 2011, pp. 41–45. doi:[10.1109/PCI.2011.45](https://doi.org/10.1109/PCI.2011.45)
2. O. Elharrouss et al., "ViTs as backbones: Leveraging vision transformers for feature extraction," *Information Fusion* 118 (2025), 102951. doi:[10.1016/j.inffus.2025.102951](https://doi.org/10.1016/j.inffus.2025.102951)
3. Z. Awofeso, "An explanation of the Vision Transformer (ViT) paper," 2024. [medium.com](https://medium.com/codex/an-explanation-of-the-vision-transformer-vit-paper-8cdd399741aa)
4. L. van der Maaten and G. Hinton, "Visualizing Data using t-SNE," *Journal of Machine Learning Research* 9 (2008), pp. 2579–2605. [jmlr.org](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf)
5. S. Krishnan, "How to Determine the Number of Layers and Neurons in the Hidden Layer?" Medium, 2021. [medium.com](https://medium.com/geekculture/introduction-to-neural-network-2f8b8221fbd3)
