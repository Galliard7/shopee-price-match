# Shopee Price Match Guarantee -- Kaggle Competition

![Competition Header](assets/header.png)

## Overview

The [Shopee Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching) competition (2021) challenged participants to identify which products in Shopee's catalog are the same, using product images and titles. Given ~34,000 training postings with images and Indonesian/English product titles, the task was to predict groups of matching products -- a large-scale product retrieval and matching problem.

**Result: CV 0.738**

Kaggle profile: [illidan7](https://www.kaggle.com/illidan7)

## Approach

### 1. Exploration and Baseline (RAPIDS-Accelerated)

Started with GPU-accelerated EDA using RAPIDS cuML for TF-IDF vectorization and KNN on product titles, alongside TensorFlow EfficientNetB0 for image embeddings. Established a three-signal baseline: image similarity (EfficientNetB0 KNN), text similarity (TF-IDF cosine), and perceptual hash matching. This baseline used static distance thresholds tuned via CV.

### 2. Image Embedding Models (ArcFace Metric Learning)

Explored multiple CNN backbones trained with ArcFace margin loss to learn discriminative product embeddings:

- **DenseNet-121 + ArcFace** -- adapted from a RANZCR competition solution, trained with GroupKFold validation and cosine similarity threshold search
- **EfficientNet-B4 + ArcFace** -- PyTorch + timm, trained externally and used for inference with distance-thresholded KNN
- **ResNeXt-50 + ArcFace** -- PyTorch Lightning implementation with cosine annealing LR, automated F1-based threshold finder during validation
- **NFNet-L0 + EfficientNet-B5 ensemble** -- averaged embeddings from two strong models (Mish activation for NFNet) to create robust image representations

### 3. Self-Supervised Pretraining (SwAV)

Implemented SwAV (Swapping Assignments between Views) self-supervised learning on Shopee images using both TensorFlow and PyTorch Lightning. Used multi-crop data augmentation with Sinkhorn-Knopp cluster assignment. The hypothesis was that contrastive learning would produce embeddings better suited for product matching than standard supervised pretraining.

### 4. Text Embedding Models

Beyond TF-IDF, explored learned text representations:

- **Sentence Transformer** (paraphrase-xlm-r-multilingual-v1) with ArcFace -- multilingual model suited for Indonesian product titles
- **Deep TF-IDF** -- two-layer neural network with ArcFace trained on TF-IDF features, producing 512-dim text embeddings

### 5. Postprocessing: Numeric Unmatching

Built a postprocessing step that extracts numeric specifications from product titles (e.g., "500g", "32GB") and removes false-positive matches where the numeric specs disagree. Phash-based matches were protected from removal as a safety net.

### 6. Dynamic Threshold with LightGBM

Replaced static distance thresholds with a learned match classifier. For each candidate pair, computed pairwise cosine similarity and Euclidean distance features across all embedding models (6 image + 3 text = 18 features). Trained a LightGBM binary classifier to predict match/no-match, with undersampling of negatives and hard-negative mining.

### 7. Final Ensemble Submission

The best submission combined:
- NFNet-L0 + EfficientNet-B5 ensemble image embeddings
- Sentence Transformer text embeddings
- LASSO logistic regression on pairwise cosine/Euclidean features for match prediction
- Phash matching as a safety net
- Top-k limiting to constrain prediction group sizes

## Results

| Model | CV F1 | Notes |
|---|---|---|
| EfficientNetB0 + TF-IDF + phash baseline | — | Three-signal static threshold |
| DenseNet-121 + ArcFace | — | GroupKFold CV |
| EfficientNet-B4 + ArcFace | — | Distance-thresholded KNN |
| ResNeXt-50 + ArcFace | — | PyTorch Lightning, auto threshold |
| NFNet-L0 + EfficientNet-B5 | — | Averaged image embeddings |
| Sentence Transformer (XLM-R) | — | Multilingual text embeddings |
| LightGBM dynamic threshold | — | Pairwise classifier on 18 features |
| **Final LASSO ensemble** | **0.738** | Image + text + phash + top-k |

## Architecture

```mermaid
graph LR
    A["Product Listings<br>(images + titles)"] --> B1["Image Embeddings<br>NFNet-L0 + EffNet-B5<br>ArcFace metric learning"]
    A --> B2["Text Embeddings<br>Sentence Transformer<br>(XLM-R multilingual)"]
    A --> B3["Perceptual Hash"]
    B1 --> C["Pairwise Features<br>cosine + Euclidean distances"]
    B2 --> C
    B3 --> C
    C --> D["LASSO Logistic Regression<br>match prediction"]
    D --> E["Numeric Unmatch<br>spec disagreement filter"]
    E --> F["Product Groups"]
```

## Repository Structure

```
├── eda/
│   └── data-exploration-rapids.ipynb              # EDA + EfficientNetB0 + RAPIDS TF-IDF + KNN baseline
├── training/
│   ├── densenet-arcface-training.ipynb             # DenseNet-121 + ArcFace with GroupKFold CV
│   ├── resnet50-finetuning-experiments.ipynb       # ResNet50 pretrained/finetuned + PyTorch Lightning
│   ├── swav-self-supervised-pretraining.ipynb      # SwAV contrastive learning (TensorFlow)
│   ├── swav-lightning-finetuning.ipynb             # SwAV + PyTorch Lightning finetuning
│   └── resnext50-arcface-lightning.ipynb           # ResNeXt50 + ArcFace + cosine threshold finder
├── inference/
│   ├── effnetb0-tfidf-phash-baseline.ipynb         # Three-signal baseline (image + text + phash)
│   ├── multi-model-static-threshold.ipynb          # EffNetB0 + ResNet18 + TF-IDF + phash + unmatch
│   ├── effnetb4-arcface-tfidf-inference.ipynb      # EfficientNet-B4 ArcFace + TF-IDF inference
│   ├── numeric-unmatch-postprocessing.ipynb        # Numeric spec extraction and false-positive removal
│   ├── nfnet-effnetb5-image-embeddings.ipynb       # NFNet-L0 + EffNet-B5 ensemble embedding extraction
│   └── sentence-transformer-text-embeddings.ipynb  # XLM-R multilingual sentence transformer embeddings
└── ensemble/
    ├── lgbm-dynamic-threshold-matching.ipynb       # LightGBM pairwise classifier on multi-model features
    └── final-submission-lasso-ensemble.ipynb       # Final submission: LASSO ensemble + phash
```


## Tech Stack

- **Image Models**: EfficientNet (B0/B3/B4/B5/B6), NFNet-L0, DenseNet-121, ResNet18/50, ResNeXt-50 (timm, torchvision)
- **Text Models**: TF-IDF (RAPIDS cuML), Sentence Transformers (paraphrase-xlm-r-multilingual-v1), Deep TF-IDF with ArcFace
- **Self-Supervised**: SwAV (TensorFlow + PyTorch Lightning)
- **Metric Learning**: ArcFace / ArcMarginProduct loss
- **Matching**: RAPIDS cuML KNN, FAISS GPU, cosine similarity, perceptual hashing
- **ML Classifiers**: LightGBM, Logistic Regression (LASSO)
- **Training Framework**: PyTorch Lightning, Albumentations
- **GPU Acceleration**: RAPIDS (cuDF, cuML, CuPy), FAISS-GPU
- **Infrastructure**: Kaggle Notebooks (GPU T4/P100), Google Colab

## Competition

- **Name**: [Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching)
- **Type**: Product matching / Large-scale retrieval
- **Metric**: Mean F1 score (per-row F1 averaged across all products)
- **Timeline**: March -- May 2021
