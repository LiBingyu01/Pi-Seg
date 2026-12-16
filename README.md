<div align="center">

# Pi-Seg & GlobalRSOV95K (AAAI 2027)
### Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation

**Official PyTorch implementation of Pi-Seg and the GlobalRSOV95K / OVRSISBenchV2 benchmark**

<p align="center">
  <a href="https://arxiv.org/abs/2604.15652">
    <img src="https://img.shields.io/badge/AAAI%202027-Accepted-blue?style=for-the-badge">
  </a>
  <a href="https://arxiv.org/abs/2604.15652">
    <img src="https://img.shields.io/badge/Paper-arXiv%20(v3)-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white">
  </a>
  <a href="https://github.com/LiBingyu01/RSKT-Seg">
    <img src="https://img.shields.io/badge/Series%20V1-AAAI'26%20Oral%20(RSKT--Seg)-2ea44f?style=for-the-badge&logo=github">
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/kkk2026/OVRSIS95K">
    <img src="https://img.shields.io/badge/GlobalRSOV95K%20(OVRSIS95K)-Training%20Dataset-FFD21E?style=for-the-badge">
  </a>
  <a href="https://huggingface.co/datasets/kkk2026/OVRSISBenchtest">
    <img src="https://img.shields.io/badge/OVRSISBenchV2-OVRSIS%20Test-3776AB?style=for-the-badge">
  </a>
  <a href="https://huggingface.co/datasets/kkk2026/OVRSISBenchV2o3">
    <img src="https://img.shields.io/badge/OVRSISBenchV2-Downstream%20Tasks-3776AB?style=for-the-badge">
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/kkk2026/Pi-Seg_for_OVRSISBenchV1">
    <img src="https://img.shields.io/badge/Pi--Seg-Single--Source%20(V1)%20Weights-F28C28?style=for-the-badge">
  </a>
  <a href="https://huggingface.co/kkk2026/Pi-Seg_for_OVRSISBenchV2">
    <img src="https://img.shields.io/badge/Pi--Seg-Multi--Source%20(V2)%20Weights-F28C28?style=for-the-badge">
  </a>
</p>

</div>

---

> [!IMPORTANT]
> - 🎉 **Accepted to AAAI 2027!** Official repository for *"Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation"*.
> - 💡 **Note on Naming Compatibility:** In the latest paper (arXiv v3 / AAAI 2027), the foundational multi-source training dataset is formally named **`GlobalRSOV95K`** and the unified multi-domain evaluation suite corresponds to **`OVRSISBenchV2`**. To ensure backward compatibility, directory names, config files, and Hugging Face repositories retain the **`OVRSIS95K`** / **`OVRSISBenchV2`** identifiers.
> - 🔗 **Series Continuity:** This work builds upon our foundational single-source benchmark **OVRSISBench (V1) & RSKT-Seg (AAAI 2026 Oral)**. Feel free to also explore our V1 repository at **[LiBingyu01/RSKT-Seg](https://github.com/LiBingyu01/RSKT-Seg)**!

---

## 🔥 News

- **2026/12**: 🎉 **Pi-Seg** has been accepted to **AAAI 2027**! Paper title updated to *"Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation"*.
- **2026/10**: Updated arXiv preprint (v3) with the unified multi-source evaluation protocol and **`GlobalRSOV95K`** formulation.
- **2026/05**: Released OVRSISBenchV2 pretrained-model evaluation scripts (`eval_all_pretrained.sh` and `eval_all_pretrained_start.sh`).
- **2026/04**: Released **Pi-Seg** checkpoints for both single-source (V1) and multi-source (V2) protocols on Hugging Face, along with the CAT-Seg-based codebase.
- **2026/03**: Released the **GlobalRSOV95K (`OVRSIS95K`)** training dataset and multi-domain downstream evaluation sets on Hugging Face.

---

## 📖 Overview

Open-vocabulary remote sensing image segmentation (OVRSIS) aims to segment text-specified categories beyond a fixed label space under substantial appearance variation. Rather than performing deterministic matching between fixed text prototypes and individual visual features, we formulate OVRSIS as a **distributional pixel-text alignment** problem and propose **Pi-Seg**, a lightweight perturbation-regularized framework built upon CAT-Seg.

Pi-Seg introduces learnable variations into textual prototypes and dense visual features before alignment. Segmentation supervision encourages perturbations that enlarge the target-to-distractor margin while suppressing harmful feature shifts, consistently improving performance across both **single-source** (`OVRSISBench`) and **multi-source** (`GlobalRSOV95K` / `OVRSISBenchV2`) protocols.

### Key Features

- **Lightweight Architecture**: Achieves strong cross-domain transfer without heavy multi-encoder adaptation frameworks.
- **Distributional Pixel-Text Alignment**: Learnable perturbations in visual and textual spaces for smoother, margin-enlarged decision boundaries.
- **High-Resolution Support**: Memory-efficient design capable of handling large-scale remote sensing imagery.
- **Strong Multi-Domain Generalization**: Robust zero-shot transfer across standard OVRSIS benchmarks and practical geospatial tasks.

![](assets/pic_pi_seg_01.png)

---

## 🌍 Unified Multi-Domain Evaluation (`GlobalRSOV95K` & `OVRSISBenchV2`)

To evaluate OVRSIS beyond source-specific training settings, we introduce a unified **multi-source** protocol (`OVRSISBenchV2`) centered on **`GlobalRSOV95K`** (`OVRSIS95K`), extending evaluation from standard semantic segmentation to practical geospatial downstream applications.

### Benchmark Highlights

- **170K+ annotated images** across diverse satellite and UAV remote sensing scenes
- **122+ semantic categories** across the complete training and image-disjoint evaluation suite (10 downstream datasets)
- **Training on `GlobalRSOV95K` (`OVRSIS95K`)**: ~95K densely annotated, class-balanced image-mask pairs covering **35 semantic categories** across 5 scene domains (*town, industrial, forest, waterfront, wasteland*)
- **Multi-domain evaluation**: Standard OVRSIS datasets + 3 practical geospatial tasks:
  - Building Extraction
  - Road Extraction
  - Flood Detection

![](assets/pic_fig_2_dataset_01.png)

### Why Unified Multi-Domain Evaluation?

Remote sensing segmentation faces unique domain challenges:
- Large domain gaps from natural-image pretraining
- Arbitrary object orientations and severe scale variations
- Small targets with dense spatial layouts
- Scene heterogeneity across sensors and geographic regions

Our unified multi-domain benchmark provides a realistic, application-oriented foundation for evaluating transferable OVRSIS models.

![](assets/pic_ovrsis95k_01.png)

### Dataset Access

- **GlobalRSOV95K (`OVRSIS95K` Training Set)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSIS95K)
- **OVRSISBenchV2 (Standard OVRSIS Test Suite)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSISBenchtest)
- **OVRSISBenchV2 (3 Downstream Geospatial Tasks)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSISBenchV2o3)

---

## 🧠 Pi-Seg: Perturbation-Regularized Segmentation

Unlike approaches relying on multiple auxiliary pretrained encoders, **Pi-Seg** learns a transferable representation space through perturbation-regularized alignment:

1. **Visual Perturbation Network (VPN)**: Injects controlled, learnable variations into dense image features.
2. **Text Perturbation Network (TPN)**: Introduces semantic-aware perturbations into textual prototypes.
3. **Margin-Enlarging Supervision**: Encourages beneficial perturbations (positive-incentive regularization) that widen the target-to-distractor margin while penalizing harmful feature shifts.

### Advantages

- ✅ Lighter than multi-encoder transfer frameworks
- ✅ Lower GPU memory footprint and computational cost
- ✅ Better scalability to high-resolution aerial/satellite images
- ✅ Superior cross-dataset and cross-task generalization
- ✅ Seamless compatibility with both V1 (single-source) and V2 (multi-source) protocols

---

## ⚙️ Installation

### Requirements

- Linux or macOS with Python ≥ 3.8
- PyTorch ≥ 1.13 and matching `torchvision`
- CUDA 11.7 or higher (for GPU training/inference)
- Detectron2

### Step-by-step Installation

```bash
# 1. Clone repository
git clone https://github.com/LiBingyu01/Pi-Seg.git
cd Pi-Seg

# 2. Create and activate conda environment
conda create -n piseg python=3.8 -y
conda activate piseg

# 3. Install PyTorch (adjust CUDA version as needed)
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia

# 4. Install dependencies
pip install -r requirements.txt

# 5. Install Detectron2
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

For detailed installation instructions, see [INSTALL.md](INSTALL.md).

---

## 📂 Data Preparation

### 1. Download Datasets

1. **GlobalRSOV95K (`OVRSIS95K`, training)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSIS95K)
2. **OVRSISBenchV2 (standard OVRSIS test)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSISBenchtest)
3. **OVRSISBenchV2 (3 downstream tasks)**: [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSISBenchV2o3)

### 2. Directory Structure

Organize your downloaded datasets as follows:

```text
datasets/
├── OVRSIS95K/
│   ├── train/
│   │   ├── images/
│   │   └── annotations/
│   └── val/
│       ├── images/
│       └── annotations/
├── OVRSISBench_test/
│   ├── OpenEarthMap/
│   ├── Potsdam/
│   ├── WHU_Building/
│   └── ...
└── OVRSISBenchV2_other3task/
    ├── Building_Extraction/
    ├── Road_Extraction/
    └── Flood_Detection/
```

### 3. Configure Dataset Root Path

Update the dataset `root` path in the dataset registration scripts under `cat_seg/data/datasets/` (and corresponding `configs/*.yaml` files if needed) to point to your local `datasets/` directory:

```python
# In cat_seg/data/datasets/*.py, update `root` to your local dataset directory:
root = "/path/to/your/datasets"
```

---

## 🚀 Training

We provide configuration files for different CLIP backbones:

- `configs/vitb_384_OVRSIS95K.yaml`: ViT-B/16 backbone
- `configs/vitl_336_OVRSIS95K.yaml`: ViT-L/14@336px backbone

### Multi-Source Training (V2 / `GlobalRSOV95K`)

Scripts are located in `tools/key_run.sh` and `tools/run.sh`:

```bash
# Run main multi-GPU training script for V2
bash tools/key_run.sh

# Run ablation studies
bash tools/key_ablation_baseline_image_text.sh
bash tools/key_ablation_noise_parameter.sh
bash tools/key_ablation_parameter_l.sh
bash tools/key_ablation_parameter.sh
bash tools/key_ablation_pini_baseline_image_text_b.sh
bash tools/key_ablation_pini_baseline_image_text_l.sh
bash tools/key_ablation_student_t.sh
bash tools/key_run_seed_l.sh
bash tools/key_run_seed.sh
```

### Single-Source Training (V1 / `OVRSISBench`)

Scripts are located in `tools_V1/key_run.sh` and `tools_V1/run.sh`:

```bash
# Run main multi-GPU training script for V1
bash tools_V1/key_run.sh
```

---

## 📊 Evaluation

### Evaluate on Multi-Source Protocol (`OVRSISBenchV2`)

```bash
# Evaluate across all OVRSISBenchV2 datasets
bash tools/vis_all.sh

# Evaluate on individual task suites (see tools/run.sh)
sh tools/eval_OVRSIS.sh $config $gpus $output $opts
sh tools/eval_Building_Extraction.sh $config $gpus $output $opts
sh tools/eval_Flood_Detection.sh $config $gpus $output $opts
sh tools/eval_Road_Extraction.sh $config $gpus $output $opts

# Or evaluate on a specific dataset directly
python train_net.py \
    --config-file configs/vitl_336_OVRSIS95K.yaml \
    --eval-only \
    MODEL.WEIGHTS output/piseg_vitl/model_final.pth \
    DATASETS.TEST '("OpenEarthMap_sem_seg",)'

# Export aggregated metrics to Excel
python tools/get_results.py
```

### Evaluate on Single-Source Protocol (`OVRSISBench` V1)

```bash
# Evaluate on V1 datasets (see tools_V1/run.sh)
sh tools_V1/eval_v1.sh $config $gpus $output $opts
sh tools_V1/eval_v1_slide.sh $config $gpus $output $opts

# Export V1 metrics to Excel
python tools_V1/get_results.py
```

### Supported Evaluation Suites

- **Standard OVRSIS**: OpenEarthMap, Potsdam, WHU Building Dataset, WHU Satellite Dataset, Inria Aerial, xBD (Disaster Assessment), etc.
- **Practical Geospatial Tasks**: Building Extraction, Road Extraction, Flood Detection.

---

## 🎨 Visualization

Visualize segmentation masks and perturbation maps on test imagery:

```bash
# Batch visualization across test sets
bash tools/vis_all.sh

# Visualize perturbation / noise cost maps
bash tools/key_vis_noise.sh

# Run standalone demo on custom images
python demo/demo.py \
    --config-file configs/vitl_336_OVRSIS95K.yaml \
    --input path/to/images/*.jpg \
    --output vis_output/ \
    --opts MODEL.WEIGHTS output/piseg_vitl/model_final.pth

# Visualize training dynamics
python tools/vis_delta.py
```

More qualitative examples can be found in `vis_examples/`.

---

## 📦 Model Zoo

We release pretrained **Pi-Seg** weights trained under both single-source (DLRSD, iSAID, etc.) and multi-source (`GlobalRSOV95K` / `OVRSIS95K`) settings:

- 🤗 **[Pi-Seg Weights for OVRSISBench V1 (Single-Source)](https://huggingface.co/kkk2026/Pi-Seg_for_OVRSISBenchV1)**
- 🤗 **[Pi-Seg Weights for OVRSISBench V2 (Multi-Source)](https://huggingface.co/kkk2026/Pi-Seg_for_OVRSISBenchV2)**

*(Note: Released checkpoints have been re-verified and yield slightly higher performance than the numbers reported in the paper.)*

---

## 🔧 Configuration & Project Structure

Key options in `configs/vitl_336_OVRSIS95K.yaml`:

```yaml
MODEL:
  META_ARCHITECTURE: "CATSeg"
  SEM_SEG_HEAD:
    NUM_CLASSES: 35  # GlobalRSOV95K (OVRSIS95K) categories
    CLIP_PRETRAINED: "ViT-L/14@336px"
  PINI:  # Pi-Seg perturbation settings
    ENABLED: True
    IMAGE_VPN_ENABLED: True  # Visual perturbation
    TEXT_VPN_ENABLED: True   # Text perturbation
    TEXT_NOISE_STD: 0.02     # Perturbation scale

DATASETS:
  TRAIN: ("OVRSIS95K_train_sem_seg",)
  TEST: ("OVRSIS95K_val_sem_seg",)

SOLVER:
  BASE_LR: 0.0002
  MAX_ITER: 40000
  IMS_PER_BATCH: 8
```

Repository layout:

```text
Pi-Seg/
├── cat_seg/              # Core model implementation
│   ├── clip/             # CLIP encoder with perturbation modules
│   ├── data/             # Dataset registration & loaders
│   └── modeling/         # Pi-Seg architecture & heads
├── configs/              # YAML configuration files
├── demo/                 # Inference & visualization demos
├── tools/                # Multi-source (V2) training & evaluation scripts
├── tools_V1/             # Single-source (V1) training & evaluation scripts
├── train_net.py          # Main training & evaluation entry point
└── requirements.txt      # Python dependencies
```

---

## 📖 Citation

If you find **Pi-Seg**, **GlobalRSOV95K (`OVRSIS95K`)**, or **OVRSISBench** useful in your research, please consider citing our **AAAI 2027** paper and our **AAAI 2026 (Oral)** foundational benchmark:

```bibtex
@article{li2026perturbation,
  title={Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation},
  author={Li, Bingyu and Huo, Tao and Dong, Haocheng and Zhang, Da and Zhao, Zhiyuan and Gao, Junyu and Li, Xuelong},
  journal={arXiv preprint arXiv:2604.15652},
  year={2026}
}

@inproceedings{li2026exploring,
  title={Exploring efficient open-vocabulary segmentation in the remote sensing},
  author={Li, Bingyu and Dong, Haocheng and Zhang, Da and Zhao, Zhiyuan and Sun, Hao and Gao, Junyu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={8},
  pages={5982--5991},
  year={2026}
}
```

---

## 🛠️ Troubleshooting (`detectron2` Installation)

If you encounter `ModuleNotFoundError: No module named 'torch'` while building `detectron2`, pass `--no-build-isolation` so `pip` builds against the PyTorch installed in your active Conda environment, or rebuild cleanly from a local clone:

```bash
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

# Or if building from a local detectron2 directory:
rm -rf build/ **/*.so
python setup.py build develop
```

---

## 🙏 Acknowledgements

This project builds upon several awesome open-source repositories:

- [RSKT-Seg & OVRSISBench (V1)](https://github.com/LiBingyu01/RSKT-Seg) — Our AAAI 2026 Oral foundational benchmark
- [CAT-Seg](https://github.com/KU-CVLAB/CAT-Seg) — Cost aggregation framework
- [Detectron2](https://github.com/facebookresearch/detectron2) — Modular segmentation/detection codebase
- [CLIP](https://github.com/openai/CLIP) — Vision-language pretraining
- [OVRS](https://github.com/caoql98/OVRS) & [GSNet](https://github.com/yecy749/GSNet) — Open-vocabulary remote sensing baselines

We thank the authors for their valuable contributions to the community.

---

## 📄 License & Contact

This project is released under the [MIT License](LICENSE).

For questions, issues, or collaboration:
- **Email**: `libingyu0205@mail.ustc.edu.cn`
- **GitHub Issues**: Please open an issue in this repository.

<div align="center">

**Star this repo if you find it useful! ⭐**

</div>