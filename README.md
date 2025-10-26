# Trustfit - High-Resolution Virtual Try-On System 👗✨

![Trustfit Pipeline](images/Screenshot%202025-10-26%20124723.png)

A state-of-the-art virtual try-on system that enables realistic clothing try-on using advanced computer vision and deep learning techniques. This project implements a modular pipeline for high-resolution virtual clothing try-on with pose-aware garment deformation and photorealistic synthesis.

## 🎯 Overview

Trustfit combines three key components to achieve realistic virtual try-on:
1. **Human Parsing & Pose Estimation** - Extract detailed body segmentation and pose information
2. **Geometric Matching Module (GMM)** - Warp clothing to match body pose and shape
3. **ALIAS Generator** - Synthesize photorealistic final try-on results

## 🎨 Features

- **High-Resolution Output**: Generate 512x384 resolution try-on results
- **Pose-Aware Deformation**: Intelligent clothing warping based on body pose
- **Photorealistic Synthesis**: Advanced ALIAS generator for realistic results
- **Modular Architecture**: Train and test each component independently
- **GPU Acceleration**: Optimized for CUDA-enabled systems

## 📊 Model Architecture

### Segmentation Generator
- **Input**: Agnostic person image, pose map, cloth mask
- **Architecture**: U-Net with instance normalization
- **Output**: Multi-class body/clothing segmentation

### GMM (Geometric Matching Module)
- **Input**: Agnostic person, pose, cloth image/mask
- **Architecture**: Feature extractors + TPS regression
- **Output**: Warped clothing aligned to body

### ALIAS Generator
- **Input**: Agnostic image, pose, warped cloth, segmentation
- **Architecture**: ALIASResBlocks with spatial awareness
- **Output**: Final synthesized try-on image

## 📁 Project Structure

```
Trustfit/
├── main-pipeline/          # Core training and inference pipeline
│   ├── checkpoints/       # Model checkpoints (.pth files)
│   ├── datasets/          # Training datasets
│   ├── train_seg.py       # Segmentation model training
│   ├── train_gmm.py       # GMM model training
│   ├── train_alias.py     # ALIAS generator training
│   └── test.py            # Inference script
├── openpose/              # OpenPose for pose estimation
├── seg-human-parse/       # Human parsing models
├── U2-net/               # U2-Net for cloth mask
└── images/               
```

## 🚀 Quick Start

### 1. Prerequisites

Ensure you have the following installed:
- Python 3.7+
- PyTorch 1.8+
- CUDA (recommended for GPU acceleration)
- OpenCV
- Other dependencies (see requirements.txt)

### 2. Data Preprocessing

#### Download Required Models

**OpenPose Models:**
```bash
# Download OpenPose models from Kaggle
# Visit: https://www.kaggle.com/datasets/jesherjoshua/openpose-models
# Extract models to openpose/models/ directory
```

**Human Parsing Models:**
```bash
# Set up human parsing models in seg-human-parse/ folder
# Follow the setup instructions in seg-human-parse/README.md
```

**U2-Net Models:**
```bash
# Set up U2-Net models in U2-net/ folder
# Follow the setup instructions in U2-net/README.md
```

#### Download Dataset

```bash
# Download the training dataset
# Link: https://drive.google.com/file/d/1tLx8LRp-sxDp0EcYmYoV_vXdSc-jJ79w/view
# Extract to main-pipeline/datasets/ directory
```

### 3. Training Pipeline

Navigate to the main-pipeline directory:

```bash
cd main-pipeline
```

#### Step 1: Train Segmentation Model
```bash
python train_seg.py --dataset_dir ./datasets --batch_size 8 --n_epochs 50
```

#### Step 2: Train GMM Model
```bash
python train_gmm.py --dataset_dir ./datasets --batch_size 8 --n_epochs 40
```

#### Step 3: Train ALIAS Generator
```bash
python train_alias.py --dataset_dir ./datasets --batch_size 6 --n_epochs 60
```

### 4. Model Checkpoints

After training, your model checkpoints will be saved in the `checkpoints/` folder:
- `seg_final.pth` - Segmentation model
- `gmm_final.pth` - GMM model  
- `alias_final.pth` - ALIAS generator

### 5. Testing/Inference

```bash
python test.py --dataset_dir ./datasets --checkpoint_dir ./checkpoints --results_dir ./results
```

## 🔧 Configuration

### Training Parameters

| Model | Batch Size | Epochs | Learning Rate |
|-------|------------|--------|---------------|
| Segmentation | 8 | 50 | 0.0001 |
| GMM | 8 | 40 | 0.0001 |
| ALIAS | 6 | 60 | 0.0001 |

### Dataset Structure

Your dataset should be organized as follows:
```
datasets/
├── agnostic-mask/         # Person agnostic masks
├── cloth/                 # Clothing images
├── cloth-mask/           # Clothing masks
├── gt_cloth_warped_mask/ # Ground truth warped masks
├── image/                # Person images
├── image-densepose/      # DensePose representations
├── image-parse-agnostic-v3.2/ # Agnostic parsing
├── image-parse-v3/       # Human parsing
├── openpose_img/         # OpenPose visualizations
├── openpose_json/        # OpenPose keypoints
├── train_pairs.txt       # Training pairs
└── test_pairs.txt        # Test pairs
```


## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size in training scripts
2. **Model Loading Errors**: Ensure checkpoints are in the correct directory
3. **Dataset Path Issues**: Verify dataset structure matches requirements

### Performance Tips

- Use GPU acceleration for faster training
- Adjust batch size based on available memory
- Monitor training loss for convergence

**Note**: This project requires significant computational resources for training. Ensure you have adequate GPU memory and processing power for optimal results.