# backends

## Overview

Concrete `OpenVocabularyClassifier` implementations, one sub-package per `ClassifierBackend`; the checkpoint's `model_type` selects the architecture within a backend. Every classifier runs its image and text towers as `inference_engine.GraphRuntime` objects, so one classifier serves PyTorch, ONNX Runtime and Triton; an architecture loads the PyTorch towers of a checkpoint and creates the classifier on towers from either runtime. `ClassifierSettings.build()` imports only the sub-package of the requested backend, so importing `open_vocabulary_classification` does not load `transformers`.

## Components

| Component | Description |
| --------- | ----------- |
| [dual_encoder.py](./dual_encoder.py) | `DualEncoderClassifier`, the shared base of image-text dual encoders, running towers of any runtime. |
| [dual_encoder_towers.py](./dual_encoder_towers.py) | `DualEncoderTowers`, the runnable towers, processor, logit scale and bias, and text length. |
| [tower_modules.py](./tower_modules.py) | `TowerModules`, the PyTorch towers of a checkpoint, run by PyTorch or exported to ONNX. |
| [architecture.py](./architecture.py) | `DualEncoderArchitecture`, what every architecture provides. |
| [architectures.py](./architectures.py) | `DualEncoderArchitectures`, the architecture of a checkpoint or `model_type`. |
| [checkpoint_config.py](./checkpoint_config.py) | `CheckpointConfig`, which reads a checkpoint's configuration without loading its weights. |
| [clip/](./clip/README.md) | CLIP, OpenCLIP, MetaCLIP, MetaCLIP 2 and DFN CLIP. |
| [siglip/](./siglip/README.md) | SigLIP, SigLIP 2 and SigLIP 2 NaFlex. |
