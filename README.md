# Shrekification: Transform Images into Shrek Style

A machine learning project that uses **LoRA fine-tuning** and **IP-Adapter** technology to transform photographs into Shrek-style artwork. Combining efficient parameter adaptation with image-prompt conditioning, Shrekification demonstrates how domain-specific personalization can be achieved with limited computational resources.

![Shrekified example](assets/friends_output.png)

## Quick Overview

- **What it does**: Transforms input images to embody Shrek's aesthetic (green skin, characteristic facial features, expression style)
- **How small it is**: Only ~20MB of adapter weights needed
- **How fast it is**: Inference in 5-7 seconds with minimal GPU memory
- **Why it matters**: Proof-of-concept for efficient, scalable character personalization in generative AI

## Key Technologies

- **Stable Diffusion XL** (`stabilityai/stable-diffusion-xl-base-1.0`) - Base generative model
- **LoRA** - Parameter-efficient fine-tuning (2.1M trainable params instead of 7.6B)
- **IP-Adapter** - Image-prompt conditioning for precise visual control
- **Dataset**: ~3,000 Shrek images collected via automated web scraping

## Project Structure

```
/Users/danielnickas/Downloads/Shrek/
├── README.md                           # This file
├── PROJECT_PAPER.md                    # Comprehensive technical paper
├── requirements.txt                    # Python dependencies
├── Google-Image-Scraper/               # Image collection tool
├── notebooks/
│   └── Shrekification.ipynb           # Training & inference notebook
├── assets/                             # Example outputs & media
│   ├── Friend_photo_original.png
│   ├── friends_output.png
│   ├── Fred_Durst.png
│   └── Shrekified_durst.png
└── data/                               # Training dataset storage
```

## Getting Started

### 1. Environment Setup
```bash
cd /Users/danielnickas/Downloads/Shrek
pip install -r requirements.txt
```

## Using in Google Colab

For a quick start without local setup, use this Google Colab workflow:

### 1. Clone the Repository
```python
!git clone https://github.com/Daniel2814/Shrek.git
%cd Shrek
```

### 2. Install Dependencies
```python
!pip install -r requirements.txt
```

### 3. Mount Google Drive (Optional - for persistent storage)
```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4. Download Pre-trained Weights
```python
# Download LoRA weights and IP-Adapter
!wget -P ./models/ https://your-model-url/shrek_lora.safetensors
!wget -P ./models/ https://your-model-url/ip_adapter_weights.bin
```

### 5. Run Inference
```python
import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline
# Load your models and generate shrekified images
# See notebooks/Shrekification.ipynb for full example
```

### 6. Upload & Download Results
```python
# Download generated images
from google.colab import files
files.download('shrekified.png')
```

**Note**: Google Colab provides free GPU access (T4) which is sufficient for inference. For training, consider using a Colab Pro account or local machine for better performance.

### Example Colab Notebook
Open the [Shrekification.ipynb](notebooks/Shrekification.ipynb) notebook - it's pre-configured for Colab execution with all necessary cells for environment setup and inference.

## Getting Started (Local)

### 2. Prepare Dataset
```bash
# Option A: Use existing dataset
unzip assets/all_combined_flat.zip -d data/

# Option B: Collect your own
cd Google-Image-Scraper
python GoogleImageScraper.py
```

### 3. Fine-tune with LoRA
```bash
python train_lora.py \
  --model stabilityai/stable-diffusion-xl-base-1.0 \
  --dataset ./data/shrek_images \
  --output ./shrek_lora \
  --epochs 10 \
  --batch_size 4
```

### 4. Generate Shrekified Images
```bash
python generate.py \
  --lora ./shrek_lora \
  --ip-adapter ./ip_adapter_weights \
  --prompt "Make this into Shrek" \
  --image reference.jpg \
  --output shrekified.png
```

## Results

Successfully transformed diverse portrait inputs into Shrek-style artwork while:
- Maintaining facial identity and pose
- Preserving semantic content
- Applying consistent green aesthetic and Shrek characteristics

**Example transformations:**
- Original friend photo → Shrekified version
- Fred Durst portrait → Shrek-styled version

See [PROJECT_PAPER.md](PROJECT_PAPER.md) for detailed results and metrics.

## Performance

| Metric | Value |
|--------|-------|
| Trainable Parameters | 2.1M (60x smaller) |
| VRAM Required | 8-10 GB |
| Training Time | ~45 min (100 steps) |
| Checkpoint Size | 4-12 MB |
| Inference Speed | 5-7 seconds |

## Architecture

### Why This Approach?

**LoRA (Low-Rank Adaptation)**
- Enables 60-80% memory savings vs. full fine-tuning
- Creates portable, shareable adapter weights
- 3-5x faster training

**IP-Adapter (Image Prompt)**
- Decoupled image conditioning system
- Works with any text-conditioned diffusion model
- Provides precise visual guidance

Combined: Style (from LoRA) + Structure (from IP-Adapter) = Controlled personalization

See [PROJECT_PAPER.md](PROJECT_PAPER.md) for full technical architecture and diagrams.

## Use Cases

This project demonstrates techniques applicable to:
- **Fashion & E-commerce**: Virtual try-on and lifestyle photography
- **Entertainment**: Character style transfer and content generation
- **Interior Design**: Room visualization and redesign
- **Game Development**: Asset generation with consistent aesthetics
- **Medical Imaging**: Synthetic data augmentation
- **Architectural Visualization**: Building integration into environments

## Limitations

- Current model produces stylized results rather than photorealistic outputs
- Quality depends significantly on training dataset diversity
- Performance varies with input image quality and composition
- Would benefit from larger datasets and extended training

## Future Improvements

- Multi-adapter stacking for complex guidance
- Video generation with temporal consistency
- Interactive refinement loops
- Domain transfer across different characters/styles
- Community-shared adapter marketplace

## Technical Details

For comprehensive information including:
- Detailed architecture diagrams
- Mathematical formulations (LoRA equations)
- Full implementation details
- Performance comparisons
- Broader applications of IP-Adapters

→ See [PROJECT_PAPER.md](PROJECT_PAPER.md)

## References

- **LoRA**: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
- **IP-Adapter**: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion (Ye et al., 2023)
- **Stable Diffusion**: High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2022)

## Project Info

- **Status**: Active Research/Prototype
- **Last Updated**: May 2026
- **Framework**: PyTorch + Diffusers
- **Base Model**: Stable Diffusion XL 1.0
- **License**: TBD

## Authors

Daniel Nickas
with assistance from Claude Haiku 4.5

---

**Want to learn more?** Check out [PROJECT_PAPER.md](PROJECT_PAPER.md) for the full academic paper with architecture diagrams, implementation details, and broader applications of this technology.
