**Note: This repo is my portion of a team capstone project. We were able to get results by the end of the semester, but there is a good amount of unpolished work.**

[Link to our paper](DepthFace.pdf) 

# DepthFace: Illumination-Adaptive RGB+Depth Face Recognition

A robust face recognition system that combines RGB and depth information with intelligent illumination-aware fusion for accurate identification across varying lighting conditions.

## Usage

to run:
1) Get sample dataset by running tools/make_tiny_faceset.py
2) python tools/make_pairs_for_tiny.py
3) Run lists.py to create txt files required by congif
python tools/make_lists.py --data-root "data_lfw_tiny" --out-dir "." --val-perc 0.2

## Overview

This project implements a multi-modal face recognition system that adapts to different lighting conditions by dynamically adjusting how it combines RGB and depth information. The key insight is that RGB features work great in good lighting but struggle in the dark, while depth features remain consistent regardless of illumination. By learning when to trust each modality, we achieve robust performance across all lighting scenarios.

## System Architecture

The system consists of four main components:

1. **RGB Backbone** (ResNet-100): Extracts 512-dimensional embeddings from RGB images
2. **Depth Backbone** (ResNet-18): Extracts 512-dimensional embeddings from depth images  
3. **Illumination Classifier**: Categorizes lighting into Low/Medium/High
4. **Learned Fusion Weights**: Optimally combines RGB and depth embeddings based on illumination

### How It Works

```
Input: RGB Image + Depth Image
   ↓
Illumination Classifier → [Low, Medium, or High]
   ↓
┌─────────────────┴─────────────────┐
│                                   │
RGB Backbone              Depth Backbone
(ResNet-100)              (ResNet-18)
   ↓                          ↓
RGB Embedding            Depth Embedding
(512-dim)                (512-dim)
   └─────────────┬─────────────┘
                 ↓
    Weighted Fusion (based on illumination)
                 ↓
         Final Embedding (512-dim)
                 ↓
    Compare with Database (Cosine Similarity)
                 ↓
          Identity Result
```

## Why This Approach?

### The Problem
Traditional face recognition systems struggle in challenging lighting conditions. RGB-only systems fail in darkness, while depth-only systems miss important texture information. Fixed fusion approaches can't adapt to different scenarios.

### Our Solution
We use an illumination-aware adaptive fusion strategy:

- **Bright lighting**: Trust RGB more (α_rgb=0.7, α_depth=0.3)
  - RGB captures rich detail and texture
  - Depth provides geometric structure as backup

- **Medium lighting**: Balanced trust (α_rgb=0.5, α_depth=0.5)  
  - Both modalities contribute equally
  - Complementary information from each

- **Low lighting**: Trust depth more (α_rgb=0.3, α_depth=0.7)
  - Depth maintains consistency in darkness
  - RGB provides minimal supplementary info

This adaptive approach gives us the best of both worlds across all lighting conditions.

## Training Strategy

We use a 4-phase training approach to maximize each component's quality:

### Phase 1: Train RGB Backbone
Train ResNet-100 on RGB images with ArcFace loss to learn discriminative RGB features.

**What happens:**
- Input: RGB images (3 channels, 128×128)
- Model: ResNet-100 with Squeeze-and-Excitation blocks
- Loss: ArcFace (angular margin loss) + Focal Loss
- Output: RGB backbone weights

**Why ArcFace?**
- Angular margin helps maintain consistent embeddings and separation despite lighting changes
- Helps align RGB and depth feature spaces for smoother fusion
- More robust than softmax when dealing with varying illumination levels

### Phase 2: Train Depth Backbone  
Train ResNet-18 on depth images with ArcFace loss to learn discriminative depth features.

**What happens:**
- Input: Depth images (1 channel, 128×128)
- Model: ResNet-18 (smaller, efficient for depth)
- Loss: ArcFace + Focal Loss
- Output: Depth backbone weights

**Why smaller model?** Depth images have less complexity than RGB, so ResNet-18 is sufficient and much faster.

### Phase 3: Train Illumination Classifier
Train a small CNN to categorize lighting conditions.

**What happens:**
- Input: RGB images
- Model: Lightweight classifier
- Output: Illumination level (0=Low, 1=Medium, 2=High)

**Purpose:** This classifier tells our system which modality to trust more in the current lighting scenario.

### Phase 4: Learn Optimal Fusion Weights
With frozen backbones and classifier, learn the optimal fusion weights for each illumination level.

**What happens:**
- Freeze: RGB backbone, Depth backbone, Illumination classifier
- Learn: 6 fusion weights (2 weights × 3 illumination levels)
- Loss: ArcFace on fused embeddings + Focal Loss


## Key Design Decisions

### Why train backbones independently?
This maximizes the quality of each modality. If we trained them jointly with a fixed fusion strategy, they might learn to rely on each other in suboptimal ways. Independent training ensures each backbone is the best it can be at its specific task.

### Why learn fusion weights instead of hand-tuning?
Human intuition about optimal fusion weights is often wrong. Letting the model learn these weights through gradient descent on actual data produces better results. Plus, it adapts to the specific characteristics of our cameras and dataset.

## Expected Performance

Based on similar multi-modal face recognition systems:

| Lighting Condition | RGB Only | Depth Only | Our Fusion |
|-------------------|----------|------------|------------|
| Bright (outdoor)  | ~NA%     | ~NA%       | **NA**   |
| Medium (indoor)   | ~NA%     | ~NA%       | **NA**   |
| Dim (low light)   | ~NA%     | ~NA%       | **NA**   |
| Very dark         | ~NA%     | ~NA%       | **NA**   |
| **Overall**       | ~NA%     | ~NA%       | **NA**   |


## Dataset

Training on UMD_FACES:
- **290,964** training images
- **76,924** validation images  
- **8,277** unique identities
- Images per person: 5-162 (avg: 35)

## Model Statistics

**RGB Backbone (ResNet-100):**
- Parameters: 67,133,719
- Input: 3×128×128 RGB images
- Output: 512-dim embeddings

**Depth Backbone (ResNet-18):**
- Parameters: ~11M (estimated)
- Input: 1×128×128 depth images
- Output: 512-dim embeddings

**Total inference parameters:** ~78M (both backbones + classifier + 6 fusion weights)

## Technical Details

### Loss Functions
- **ArcFace Loss**: Adds angular margin to improve inter-class separation
- **Focal Loss**: Focuses training on hard examples, handles class imbalance


The key techniques used in this project:

- **ArcFace**: 
- **ResNet**: 
- **Focal Loss**: 
- **Multi-modal fusion**: 


# DepthFace
## License
The code of DepthFace is released under the MIT License. There is no limitation for both academic and commercial usage for the code.

The training data containing the annotation (and the models trained with these data) are available for non-commercial research purposes only.
