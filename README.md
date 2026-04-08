# LoRA Trainer

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Minimal **LoRA (Low-Rank Adaptation)** fine-tuning script for Stable Diffusion. Train custom concepts with just 5-20 images.

## Features

- **DreamBooth + LoRA** training pipeline
- Mixed precision training (FP16/BF16)
- **Gradient checkpointing** for low VRAM usage
- Configurable LoRA rank (1-64)
- Checkpoint saving and resumption
- Weights & Biases logging (optional)

## Installation

```bash
git clone https://github.com/gansrahman/lora-trainer.git
cd lora-trainer
pip install -r requirements.txt
```

## Training

```bash
# Basic training
python train.py --data ./my_images/ --output ./output --steps 1000

# Advanced options
python train.py     --data ./images/     --output ./my_lora/     --steps 2000     --lr 1e-4     --rank 8     --batch_size 2     --model stabilityai/stable-diffusion-2-1
```

## Dataset Preparation

Organize your images:
```
my_images/
  ├── image1.png
  ├── image2.jpg
  └── image3.png
```

For best results:
- Use 5-20 high-quality images
- Consistent style/subject
- 512x512 or higher resolution
- Remove watermarks and text

## LoRA Rank Guide

| Rank | Parameters | Quality | VRAM |
|------|-----------|---------|------|
| 1 | ~1M | Basic | 4GB |
| 4 | ~4M | Good | 6GB |
| 8 | ~8M | Better | 8GB |
| 16 | ~16M | Best | 12GB |

## Using Trained LoRA

```python
from diffusers import StableDiffusionPipeline
from peft import PeftModel

pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1")
pipe.unet = PeftModel.from_pretrained(pipe.unet, "./my_lora/")
image = pipe("your trigger word, detailed description").images[0]
```

## License

MIT
