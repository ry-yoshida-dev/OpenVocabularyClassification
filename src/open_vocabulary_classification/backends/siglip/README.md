# siglip

## Overview

SigLIP and SigLIP 2 through `transformers` (`ClassifierBackend.SIGLIP`): `siglip` covers SigLIP and fixed-resolution SigLIP 2, and `siglip2` SigLIP 2 NaFlex, which keeps the aspect ratio of every image. Images are pooled by the attention pooling head or the patch mean, and scored with an independent sigmoid per class. Fixed-resolution checkpoints export to ONNX; NaFlex runs on PyTorch only.

## Components

| Component | Description |
| --------- | ----------- |
| [architecture.py](./architecture.py) | `SiglipArchitecture`: the architecture of a checkpoint, the loading of its towers and processor, and its classifier. |
| [core.py](./core.py) | `SiglipFamilyClassifier`, the shared base of SigLIP-family classifiers. |
| [classifier/](./classifier/README.md) | `SiglipClassifier` (`siglip`) and `Siglip2NaFlexClassifier` (`siglip2`). |
| [image_encoder.py](./image_encoder.py) | `SiglipImageEncoder`, the fixed-resolution vision tower with its pooling. |
| [naflex_image_encoder.py](./naflex_image_encoder.py) | `Siglip2NaFlexImageEncoder`, the NaFlex vision tower with its pooling. |
| [text_encoder.py](./text_encoder.py) | `SiglipTextEncoder`, the text tower. |
| [vision_tokens.py](./vision_tokens.py) | `SiglipVisionTokens`, the outputs of a vision tower run and their pooling. |
| [uniform_attention_pooling.py](./uniform_attention_pooling.py) | `UniformAttentionPooling`, the patch mean carried into the joint space. |
