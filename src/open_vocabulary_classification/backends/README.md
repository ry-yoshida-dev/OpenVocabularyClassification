# backends

## Overview

Concrete `OpenVocabularyClassifier` implementations, one per `ClassifierBackend`. Images and texts are embedded by [ImageEncoding](https://github.com/ry-yoshida-dev/ImageEncoding), on PyTorch, ONNX Runtime or Triton; the classifiers here cache the embeddings of prompts and score them. `ClassifierSettings.build()` imports this folder, so importing `open_vocabulary_classification` does not load `transformers`.

## Components

| Component | Description |
| --------- | ----------- |
| [dual_encoder.py](./dual_encoder.py) | `DualEncoderClassifier`, the shared base, running an `image_encoding.ImageEncoder` with a text encoder. |
| [clip.py](./clip.py) | `ClipClassifier`, of CLIP, OpenCLIP, MetaCLIP, MetaCLIP 2 and DFN CLIP. |
| [siglip/](./siglip/README.md) | Classifiers of SigLIP, SigLIP 2 and SigLIP 2 NaFlex. |
