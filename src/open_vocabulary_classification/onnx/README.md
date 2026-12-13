# onnx

## Overview

Export of dual encoder towers to ONNX graphs and creation of classifiers on them, run by ONNX Runtime. Reached through `ClassifierSettings.export_onnx` and `ClassifierSettings.build` with `runtime: onnx`, so importing the package loads neither `transformers` nor ONNX Runtime.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `ClassifierOnnxExporter`, which traces the PyTorch towers of a checkpoint and saves the graphs, processor and manifest. |
| [loader.py](./loader.py) | `OnnxClassifierLoader`, which creates the classifier of an export directory on `OnnxGraphRuntime` towers. |
| [manifest.py](./manifest.py) | `OnnxExportManifest`, the architecture, pooling, logit scale and bias, and text length of an export. |

## Examples

```python
settings.export_onnx(Path("exports/clip_b16"))
onnx_settings = dataclasses.replace(settings, weights_path="exports/clip_b16", runtime=RuntimeKind.ONNX)
classifier = onnx_settings.build()
```
