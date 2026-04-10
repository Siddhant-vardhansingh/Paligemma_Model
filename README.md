# PaliGemma: Multimodal Vision-Language Model

A PyTorch implementation inspired by PaliGemma, Google's multimodal vision-language model that combines SigLIP vision encoder with Gemma language model for understanding and generating text about images. This repository includes the core architecture, vision encoder, language model, and processing utilities to enable multimodal capabilities. This model is capable of generating text based on visual inputs, making it suitable for tasks like image captioning, visual question answering, and more.

## 🏗️ Architecture

PaliGemma consists of three main components:

1. **SigLIP Vision Encoder** (`Modelling_SigLip.py`) - Processes images into vector representations
2. **Gemma Language Model** (`modelling_gemma.py`) - Generates text based on vision and text inputs
3. **Multimodal Processor** (`Processing_File.py`) - Handles image preprocessing and text tokenization

## 📁 Project Structure

```
MultiModal/
├── modelling_gemma.py      # Gemma language model implementation
├── Modelling_SigLip.py     # SigLIP vision encoder
├── Processing_File.py      # Image and text processing utilities
└── README.md              # This file
```

## ⚠️ Current Status & Known Issues

### ✅ What's Implemented

- **Core Architecture**: Complete PaliGemma model structure
- **SigLIP Vision Encoder**: Image processing and feature extraction
- **Gemma Language Model**: Transformer architecture with RoPE, RMSNorm, and GQA
- **Attention Mechanisms**: Self-attention with rotary position embeddings
- **KV Cache**: Efficient generation caching system
- **Image Processing**: Resize, rescale, normalize utilities
- **Multimodal Integration**: Basic framework for combining vision and text

## 📊 Model Specifications

### Gemma Language Model

- **Parameters**: Configurable (can scale to billions depending on settings)
- **Architecture**: Transformer decoder with RMSNorm
- **Attention**: Grouped Query Attention (GQA)
- **Position Encoding**: Rotary Position Embeddings (RoPE)
- **Vocabulary**: 257,216 tokens

### SigLIP Vision Encoder

- **Input**: 224×224 RGB images
- **Patches**: 16×16 pixel patches (196 total)
- **Architecture**: Vision Transformer
- **Output**: 768-dimensional image features

## 📚 References

- [PaliGemma Paper](https://arxiv.org/abs/2407.07726)
- [SigLIP Paper](https://arxiv.org/abs/2303.15343)
- [Gemma Paper](https://arxiv.org/abs/2403.08295)
- [PyTorch Documentation](https://pytorch.org/docs/)

### ⚠️ Known Limitations

- KV Cache implementation may require refinement for long-sequence generation
- No pretrained weights included (training required)
- Limited optimization (no Flash Attention / fused kernels yet)
- Multimodal fusion is basic (can be improved with cross-attention)
