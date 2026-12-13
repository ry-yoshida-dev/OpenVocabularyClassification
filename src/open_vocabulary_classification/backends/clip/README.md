# clip

## Overview

CLIP-architecture models through `transformers` (`ClassifierBackend.CLIP`): OpenAI CLIP, OpenCLIP weights converted to `transformers` (LAION, DataComp, Apple DFN) and MetaCLIP (`model_type` `clip`), and MetaCLIP 2 (`metaclip_2`). Images are pooled by the class token or the patch mean, and scored with a softmax over the classes. Both architectures export to ONNX.

## Components

| Component | Description |
| --------- | ----------- |
| [architecture.py](./architecture.py) | `ClipArchitecture`: the architecture of a checkpoint, the loading of its towers and processor, and its classifier. |
| [classifier.py](./classifier.py) | `ClipClassifier`, the classifier of every CLIP architecture. |
| [image_encoder.py](./image_encoder.py) | `ClipImageEncoder`, the vision tower with its pooling and projection. |
| [text_encoder.py](./text_encoder.py) | `ClipTextEncoder`, the text tower with its projection. |
