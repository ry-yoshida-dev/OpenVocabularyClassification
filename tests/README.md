# tests

## Overview

Unit tests that run without downloading model weights. Tests marked `pretrained` download real weights and are skipped unless `--run-pretrained` is given.

## Components

| Component | Description |
| --------- | ----------- |
| [settings_builder.py](./settings_builder.py) | Settings of tiny checkpoints and exports. |
| [conftest.py](./conftest.py) | Tiny randomly initialized checkpoints and the `--run-pretrained` option. |
| [test_backends.py](./test_backends.py) | Backends compared with the `transformers` models on tiny checkpoints. |
| [test_pretrained.py](./test_pretrained.py) | Backends with real weights. |
| [test_cli.py](./test_cli.py) | Command-line prompt parsing, images read from files and directories, text and JSON lines output, aggregation steps, preset listing, argument errors and the ONNX runtime. |
| [test_image_tiler.py](./test_image_tiler.py) | Tile sizes, overlap, order and validation. |
| [test_square_padder.py](./test_square_padder.py) | Centered square padding, room for a center crop, long images, square images unchanged and validation. |
| [test_classifier.py](./test_classifier.py) | Shared classifier behavior: batching, streaming, tiling, image conversion, replaced settings and scoring. |
| [test_classification_result.py](./test_classification_result.py) | `ClassificationResult`, aggregation steps and scores. |
| [test_query_embedder.py](./test_query_embedder.py) | `QueryEmbedder` caching and assembly. |
| [test_least_recently_used.py](./test_least_recently_used.py) | Bounded mapping eviction order, refresh on access and capacity validation. |
| [test_prompt.py](./test_prompt.py) | Prompts with text, visual and mixed queries: validation and query-to-class mapping. |
| [test_text_templates.py](./test_text_templates.py) | Template filling and placeholder validation. |
| [test_configuration.py](./test_configuration.py) | Presets loaded by `CLASSIFIER_PRESETS`, all of pinned weights, settings built from configuration sections and their validation. |
| [test_onnx_export.py](./test_onnx_export.py) | Exported encoders in ONNX Runtime matching the PyTorch classifier, an accelerator, and rejected exports. |
| [test_triton_export.py](./test_triton_export.py) | The export as a Triton model repository, and classifiers and the command line on `InProcessTritonServer` of InferenceEngine serving that repository matching PyTorch over HTTP and gRPC, and runtime mismatches. |
