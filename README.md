# OpenVocabularyClassification

## Overview

`open_vocabulary_classification` puts CLIP-family and SigLIP-family image classifiers behind one interface, so that models can be swapped and compared by changing configuration only. Application code builds a `Prompt` that maps each class name to text phrases (`TextQuery`), reference images (`VisualQuery`) or both, calls one `OpenVocabularyClassifier`, and reads one `ClassificationResult` type. Which model runs is decided by a `ClassifierSettings`, normally loaded from `CLASSIFIER_PRESETS`, the packaged YAML [presets](src/open_vocabulary_classification/config/README.md).

The image and text encoders are those of [ImageEncoding](https://github.com/ry-yoshida-dev/ImageEncoding). They run on PyTorch, or, once exported by its `EncoderExporter`, on ONNX Runtime or a Triton Inference Server (CLIP family and fixed-resolution SigLIP; not SigLIP 2 NaFlex), with the same classifier code and results.

The classifier also returns the embeddings it scores, for text-to-image search or for classifying stored embeddings without running the image encoder again. The `open-vocabulary-classify` [command](src/open_vocabulary_classification/cli/README.md) classifies files and directories.

| Backend | Models | Trained image pooling | Scores | Presets |
| ------- | ------ | --------------------- | ------ | ------- |
| `clip` | OpenAI CLIP, OpenCLIP (LAION), MetaCLIP, MetaCLIP 2, Apple DFN CLIP | Class token | Softmax over classes | `openai_vit_b32` ... `openai_vit_l14_336`, `laion_vit_b32` ... `laion_vit_bigg14`, `metaclip_vit_b16` ... `metaclip_vit_h14`, `metaclip2_vit_h14_*`, `dfn2b_vit_l14*`, `dfn5b_vit_h14*` |
| `siglip` | SigLIP, SigLIP 2, SigLIP 2 NaFlex | Attention | Independent sigmoid per class | `v1_*`, `v2_*_224` ... `v2_giant_opt_patch16_384`, `v2_*_naflex` |

With `encoder.features.is_patch_mean_embedded`, every model embeds the mean of its patch tokens instead.

## Installation

```bash
uv pip install open-vocabulary-classification --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install "open-vocabulary-classification[onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # ONNX export and ONNX Runtime; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
uv pip install "open-vocabulary-classification[onnx,triton]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # also the Triton Inference Server client
```

## Usage

Load a packaged preset (or any YAML file in the same format with `CLASSIFIER_PRESETS.load_file`), then run any model with the same code:

```python
from open_vocabulary_classification import CLASSIFIER_PRESETS, ClassifierLoader, Prompt

classifier = ClassifierLoader.load(CLASSIFIER_PRESETS.load("siglip/v2_base_patch16_naflex"))

results = classifier.classify_images(images, Prompt.from_class_names(("cat", "dog", "bus")))
for classification in results[0].top_k(3):
    print(classification.class_name, classification.score, classification.logit)
```

Embed once, then search by text and classify with several prompts without running the image encoder again:

```python
embeddings = classifier.embed_images(images)
similarities = embeddings @ classifier.embed_texts(["a dog on a beach"]).T
scenes = classifier.classify_embeddings(embeddings, Prompt.from_class_names(("indoor", "outdoor")))
```

Several phrases and reference images for one class; `matched_query` tells which query matched:

```python
from open_vocabulary_classification import Prompt, TextQuery, VisualQuery, VisualReference

prompt = Prompt(
    {
        "dog": (TextQuery("dog"), TextQuery("puppy")),
        "my dog": (VisualQuery((VisualReference(my_dog_photo_1), VisualReference(my_dog_photo_2))),),
    }
)
result = classifier.classify(image, prompt)
print(result.top.class_name, result.top.matched_query)
```

Export the encoders to ONNX once, then run them with ONNX Runtime; the export bakes in the image pooling:

```python
from dataclasses import replace
from pathlib import Path

from image_encoding import EncoderExporter
from inference_engine import OnnxAccelerator, OnnxRuntimeOptions, RuntimeKind, RuntimeSettings, TensorRTOptions
from model_downloader import WeightsSettings

settings = CLASSIFIER_PRESETS.load("clip/openai_vit_b16")
EncoderExporter().export(settings.encoder, Path("exports/clip_b16"))
exported = replace(
    settings.encoder,
    weights=WeightsSettings(name="exports/clip_b16"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
classifier = ClassifierLoader.load(replace(settings, encoder=exported))

# TensorRT through ONNX Runtime, falling back to CUDA and the CPU, with FP16 kernels and cached engines
execution = RuntimeSettings(
    runtime=RuntimeKind.ONNX,
    onnx_runtime=OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="exports/clip_b16/trt_engines"),
    ),
)
```

Or export them as a Triton model repository, serve it, and classify through the server; the export directory keeps the processor the client needs:

```python
from inference_engine import OnnxExportSettings, Precision, TritonModelConfig, TritonProtocol

EncoderExporter().export(
    settings.encoder,
    Path("exports/clip_b16_triton"),
    OnnxExportSettings(
        runtime=RuntimeKind.TRITON,
        triton_model_name_prefix="clip_b16",
        triton_model=TritonModelConfig(tensorrt_precision=Precision.FLOAT16),
    ),
)
# tritonserver --model-repository=exports/clip_b16_triton/model_repository
execution = RuntimeSettings(
    runtime=RuntimeKind.TRITON, triton_url="localhost:8001", triton_protocol=TritonProtocol.GRPC
)
```

A `UsePolicy` refuses weights whose license does not permit the intended use before they are downloaded:

```python
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=False,
)
downloader = ModelDownloader(use_policy=UsePolicy(intended_use=use))
ClassifierLoader.load(CLASSIFIER_PRESETS.load("clip/metaclip_vit_b16"), downloader)  # raises: CC-BY-NC-4.0
```

From the command line:

```bash
open-vocabulary-classify images/ --preset clip/openai_vit_b16 --classes cat "dog:dog,puppy" bus
```

## Development

Tests use tiny random checkpoints by default; `--run-pretrained` also compares real CLIP and SigLIP weights with `transformers`:

```bash
pytest --run-pretrained
```
