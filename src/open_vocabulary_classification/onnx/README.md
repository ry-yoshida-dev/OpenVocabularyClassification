# onnx

## Overview

Export of dual encoder towers to ONNX graphs and creation of classifiers on them, run in-process by ONNX Runtime or by a Triton Inference Server. Reached through `ClassifierSettings.export_onnx`, `ClassifierSettings.export_triton` and `ClassifierSettings.build` with `runtime: onnx` or `runtime: triton`, so importing the package loads neither `transformers`, ONNX Runtime nor `tritonclient`.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `ClassifierOnnxExporter`, which traces the PyTorch towers of a checkpoint and saves the graphs, as files or as a Triton model repository, with the processor and manifest. |
| [loader.py](./loader.py) | `OnnxClassifierLoader`, which creates the classifier of an export directory on `OnnxGraphRuntime` or `TritonGraphRuntime` towers. |
| [manifest.py](./manifest.py) | `OnnxExportManifest`, the architecture, pooling, logit scale and bias, text length, runtime and graph names of an export. |

## Examples

```python
settings.export_onnx(Path("exports/clip_b16"))
onnx_settings = dataclasses.replace(settings, weights_path="exports/clip_b16", runtime=RuntimeKind.ONNX)
classifier = onnx_settings.build()

settings.export_triton(Path("exports/clip_b16_triton"), "clip_b16")  # serve exports/clip_b16_triton/model_repository
triton_settings = dataclasses.replace(
    settings, weights_path="exports/clip_b16_triton", runtime=RuntimeKind.TRITON, triton_url="localhost:8000"
)
classifier = triton_settings.build()
```
