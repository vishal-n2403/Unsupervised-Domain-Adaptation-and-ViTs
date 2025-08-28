# 🌍 SatViT-UDA: Unsupervised Domain Adaptation with Vision Transformers for Multimodal Land Cover Classification  

This repository contains the implementation of our paper:  

**Enhancing Land Cover Classification with Unsupervised Domain Adaptation and Vision Transformers for Multimodal Satellite Imagery**  


## 📖 Abstract  

Land cover classification using satellite imagery is often challenged by the domain discrepancy between different sensing modalities—particularly between **optical** and **Synthetic Aperture Radar (SAR)** imagery—as well as the lack of labeled data in one domain.  

We propose an **Unsupervised Domain Adaptation (UDA) framework** where:  

- **Source domain:** Labeled **Sentinel-2 (optical)** imagery  
- **Target domain:** Unlabeled **Sentinel-1 (SAR)** imagery  
- **Backbone:** Vision Transformers (ViTs) pretrained with **Masked Autoencoders (MAE)** for self-supervised learning  
- **Domain Adaptation Techniques:**  
  - 🔹 **Correlation Alignment (CORAL)** (statistical alignment)  
  - 🔹 **Domain-Adversarial Neural Networks (DANN)** (adversarial training)  

This framework significantly reduces domain shift and achieves **state-of-the-art performance** in multimodal land cover classification.  

---

## 🏗️ Architecture  

![SatViT-UDA Architecture](docs/architecture.png) 

### Training Pipeline  
1️⃣ **Stage 1:** Self-supervised pretraining with **MAE** on optical images  
2️⃣ **Stage 2:** Feature extraction with **ViTs**  
3️⃣ **Stage 3:** Domain adaptation using **CORAL** or **DANN**  
4️⃣ **Stage 4:** Evaluation with **Accuracy, Precision, Recall, F1, Kappa, and mIoU**  

---
## 📊 Results  

### Table 1: Performance Comparison  

| Model                         | Method                   | Accuracy |
|-------------------------------|--------------------------|----------|
| Hybrid Transformer Network [1]| Transformer + Fusion     | ![82.17%](https://img.shields.io/badge/Accuracy-82.17%25-yellow) |
| CDADA (VGG16) [4]             | CNN + Adversarial        | ![92.17%](https://img.shields.io/badge/Accuracy-92.17%25-brightgreen) |
| CycleGAN + SegNet [3]         | GAN-based                | ![76.16%](https://img.shields.io/badge/Accuracy-76.16%25-orange) |
| ViT (baseline)                | Vision Transformer       | ![78.2%](https://img.shields.io/badge/Accuracy-78.2%25-yellow) |
| **ViT + CORAL**               | ViT + Statistical DA     | ![90.5%](https://img.shields.io/badge/Accuracy-90.5%25-green) |
| **ViT + DANN**                | ViT + Adversarial DA     | ![93.2%](https://img.shields.io/badge/Accuracy-93.2%25-brightgreen) |

---

### Table 2: ViT-based Metrics  

| Model              | Accuracy | Precision | Recall | F1   | Kappa | mIoU |
|--------------------|----------|-----------|--------|------|-------|------|
| ViT (no adaptation)| ![78.2%](https://img.shields.io/badge/78.2%25-yellow) | ![0.75](https://img.shields.io/badge/0.75-yellow) | ![0.72](https://img.shields.io/badge/0.72-orange) | ![0.74](https://img.shields.io/badge/0.74-yellow) | ![0.71](https://img.shields.io/badge/0.71-orange) | ![0.62](https://img.shields.io/badge/0.62-red) |
| **ViT + CORAL**    | ![90.5%](https://img.shields.io/badge/90.5%25-green) | ![0.88](https://img.shields.io/badge/0.88-brightgreen) | ![0.85](https://img.shields.io/badge/0.85-green) | ![0.86](https://img.shields.io/badge/0.86-green) | ![0.80](https://img.shields.io/badge/0.80-green) | ![0.73](https://img.shields.io/badge/0.73-green) |
| **ViT + DANN**     | ![93.2%](https://img.shields.io/badge/93.2%25-brightgreen) | ![0.91](https://img.shields.io/badge/0.91-brightgreen) | ![0.88](https://img.shields.io/badge/0.88-green) | ![0.89](https://img.shields.io/badge/0.89-brightgreen) | ![0.85](https://img.shields.io/badge/0.85-brightgreen) | ![0.765](https://img.shields.io/badge/0.765-green) |

---

## 📈 Graphs  

### Accuracy vs Epochs  
![Accuracy vs Epochs](docs/accuracy_vs_epochs.png)  

### Loss vs Epochs  
![Loss vs Epochs](docs/loss_vs_epochs.png)  

---

## 🔑 Key Takeaways  

- 🟡 **Baseline ViT:** 78.2%  
- 🟢 **CORAL Adaptation:** 90.5%  
- 🏆 **DANN Adaptation:** 93.2% (Best)  

✅ Demonstrates the power of combining **Self-Supervised Learning (SSL)** + **Vision Transformers (ViTs)** + **Unsupervised Domain Adaptation (UDA)** for multimodal satellite imagery.  

