# CLIP-DSAN Fusion for Unsupervised Domain Adaptation

<p align="center">
  <b>A lightweight, interpretable, and reproducible fusion framework for UDA image classification</b>
</p>

<p align="center">
  <img alt="task" src="https://img.shields.io/badge/task-UDA%20Image%20Classification-blue">
  <img alt="framework" src="https://img.shields.io/badge/framework-CLIP%20%2B%20DSAN-purple">
  <img alt="method" src="https://img.shields.io/badge/method-Logits%20Fusion-green">
  <img alt="status" src="https://img.shields.io/badge/status-Research-orange">
</p>

---

## 中文简介

本项目面向**无监督领域自适应（UDA）图像分类**任务，提出一种基于 **CLIP** 与 **DSAN** 的轻量级融合方法。核心思想是：

- 使用 **CLIP** 提供跨模态预训练先验与更强的零样本泛化能力；
- 使用 **DSAN** 提供基于 **LMMD** 的细粒度子领域对齐能力；
- 在目标域上构造“**高置信一致伪标签**”，并学习一个 **softmax 约束的融合权重**；
- 在 **logits 空间**完成融合，从而获得更稳定、可解释的输出层集成结果。

该方法不依赖目标域真实标签，实现简单、计算开销低、复现成本小，适合在已有 CLIP / DSAN 推理结果基础上快速搭建实验流水线。

---

## English Summary

This repository presents a lightweight fusion strategy for **unsupervised domain adaptation (UDA)** in image classification. The method combines:

- **CLIP**, which provides strong multimodal priors and zero-shot transfer ability;
- **DSAN**, which improves adaptation through **LMMD-based subdomain alignment**.

Instead of naïvely averaging probabilities, the framework selects **high-confidence agreement pseudo-labels** on the target domain and learns a **softmax-normalized fusion weight** in **logits space**. The result is an interpretable, efficient, and reproducible fusion pipeline.

---

## Highlights

- **Label-free target-domain fusion**
- **Logits-space interpolation** instead of direct probability averaging
- **Only two learnable scalar parameters** per transfer task
- **High-confidence agreement pseudo-labeling** for self-supervision
- Works naturally with **offline CSV outputs** from CLIP and DSAN
- Designed for **Office-31**, **PACS**, and **ImageCLEF** style UDA benchmarks

---

## Method Overview

### Fusion pipeline

```text
CLIP probabilities (.csv)      DSAN probabilities (.csv)
             \                  /
              \                /
               \              /
            Read & Parse Prediction Files
                       |
     Select High-Confidence Agreement Samples
                       |
     Learn Softmax-Normalized Fusion Weights
                       |
           Fuse Predictions in Logits Space
                       |
            Evaluate Accuracy / Export Results
```

### Why logits-space fusion?

Direct probability averaging may be unstable because CLIP and DSAN can have different calibration behaviors. This project therefore maps probabilities into logits and performs linear interpolation there:

```text
l_c(x) = log(p_c(x) + eps)
l_d(x) = log(p_d(x) + eps)
l_f(x) = alpha * l_c(x) + (1 - alpha) * l_d(x)
p_f(x) = softmax(l_f(x))
```

where `alpha` is learned from pseudo-labeled target samples.

### Learnable fusion weight

```text
alpha = exp(w_c) / (exp(w_c) + exp(w_d))
```

This guarantees:

- `0 < alpha < 1`
- stable optimization
- a clear interpretation of the CLIP contribution ratio

---

## Benchmarks

This project focuses on standard UDA datasets:

- **Office-31**
- **PACS**
- **ImageCLEF**

These benchmarks cover multiple domain-shift types, including:

- device shift
- background variation
- style shift
- multi-domain transfer settings

---

## Key Findings

According to the associated PRP research report, the fusion model is **competitive with or better than** the individual CLIP or DSAN model on most transfer pairs across Office-31, PACS, and ImageCLEF. The observed gains suggest that:

- CLIP contributes stronger semantic priors and robustness;
- DSAN contributes better class-conditional domain alignment;
- the fusion mechanism can reduce negative transfer when one individual model becomes unstable.

The method also shows **reasonable robustness across threshold sweeps** such as `tau = 0.7 / 0.8 / 0.9`.

---

## Repository Structure

A suggested clean structure is:

```text
.
├── README.md
├── clip/
│   └── ...
├── dsan/
│   └── ...
├── fusion/
│   ├── fuse.py
│   ├── train_weight.py
│   ├── utils.py
│   └── metrics.py
├── data/
│   ├── office31/
│   ├── pacs/
│   └── imageclef/
├── outputs/
│   ├── clip_probs/
│   └── dsan_probs/
└── results/
    ├── figures/
    └── tables/
```

You can modify this to match your actual codebase.

---

## Data Format

The fusion module assumes that CLIP and DSAN have already produced prediction files for the same target-domain samples.

A typical prediction CSV may include:

- sample ID
- class probabilities for all classes
- predicted label
- confidence score

Before fusion, make sure that:

- class order is consistent between CLIP and DSAN outputs;
- sample order or sample IDs are aligned;
- both outputs correspond to the same label space.

---

## Quick Start

### 1. Run CLIP inference
Generate target-domain prediction probabilities using your CLIP pipeline.

### 2. Run DSAN inference
Generate target-domain prediction probabilities using your DSAN pipeline.

### 3. Save both outputs as CSV files
Example inputs:

```text
outputs/clip_probs/task_xxx.csv
outputs/dsan_probs/task_xxx.csv
```

### 4. Run fusion

```bash
python your_fusion_script.py \
  --clip_probs path/to/clip_probs.csv \
  --dsan_probs path/to/dsan_probs.csv \
  --threshold 0.8
```

> Replace `your_fusion_script.py` with the actual script name in this repository.

---

## Recommended Experiment Settings

Typical threshold sweep:

```text
tau in {0.7, 0.8, 0.9}
```

Typical outputs to report:

- accuracy for CLIP
- accuracy for DSAN
- fused accuracy under different thresholds
- learned fusion weight `alpha`
- average performance across datasets / transfer pairs

---

## Limitations

Current limitations include:

1. the learned weight is a **task-level global scalar**, not a sample-level dynamic weight;
2. pseudo-label quality depends on model confidence calibration;
3. fusion is performed only at the output level rather than through end-to-end joint optimization.

---

## Future Work

Possible extensions include:

- sample-level or class-level dynamic fusion weights
- confidence calibration or temperature scaling
- noise-robust pseudo-label learning
- end-to-end fusion with feature-level alignment
- prompt engineering or learnable prompts for CLIP

---

## Citation

If you use this repository, please cite the relevant background papers:

```bibtex
@article{zhu2021dsan,
  title={Deep Subdomain Adaptation Network for Image Classification},
  author={Zhu, Yongchun and Zhuang, Fuzhen and Wang, Jianxun and others},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  volume={32},
  number={4},
  pages={1713--1722},
  year={2021}
}

@inproceedings{radford2021clip,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and others},
  booktitle={Proceedings of the 38th International Conference on Machine Learning},
  year={2021}
}
```

---

## Acknowledgement

This repository is based on an undergraduate PRP research project at **Shanghai Jiao Tong University** on **CLIP-DSAN fusion for unsupervised domain adaptation**.

---
