# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break the API.

## [Unreleased]

### Changed

- **Breaking:** how a classifier runs is in a section of its own, `execution`, which is the `RuntimeSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.4.0, also importable from the package:
  `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`, `triton_url` and `triton_protocol` move there, in YAML
  files and Hydra overrides too (`classifier.device` is `classifier.execution.device`). `ClassifierSettings(device=...)`
  is `ClassifierSettings(execution=RuntimeSettings(device=...))`. The presets keep their batch sizes; settings that give
  none run 16 images per forward pass instead of 8, as `open-vocabulary-classify --weights` does without `--batch-size`.
- **Breaking:** `ClassifierSettings.export` takes the `OnnxExportSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.3.0, the new name of `GraphExportSettings`,
  which is also importable from `open_vocabulary_classification` under the new name only.
- **Breaking:** the encoders are those of the ImageEncoding after 0.1.0. `ClassifierSettings.encoder_settings()` returns
  its new `EncoderSettings`, which `image_encoding.EncoderLoader.load` loads instead of a `build` method.
- **Breaking:** exports made before no longer load; export every checkpoint again.
- Images are resized and normalized on the device of the model instead of the CPU. On a GPU, scores differ slightly from
  those of a CPU, because resized pixels are rounded differently.

### Fixed

- An `execution.batch_size` larger than the one a classifier was loaded with reaches the image model when `settings` is
  replaced after loading; the encoder split the images by the size it was loaded with.

## [0.1.0] - 2026-12-27

### Added

- `ClassifierSettings.encoder_settings()`: the settings of the
  [ImageEncoding](https://github.com/ry-yoshida-dev/ImageEncoding) encoder a classifier runs.
- `ClassifierSettings.export(directory, export_settings=None)`: exports for ONNX Runtime or Triton, as the
  `GraphExportSettings` of [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) say.

### Changed

- **Breaking:** images and texts are embedded by ImageEncoding, and the encoders this package held are removed. Preset
  names, the YAML layout, the fields of `ClassifierSettings`, `from_mapping`, `PresetCatalog`, `build`, the classifier
  classes and the options of `open-vocabulary-classify` stay, and scores are the same.
- **Breaking:** an export is an export of ImageEncoding, so directories exported before no longer load
  (`FileNotFoundError: no image encoder export in ...`). Export every checkpoint again. File names of the graphs, names of
  the Triton models and their inputs are unchanged; the output `embeddings` is now `embedding`, beside `global_feature`.
- **Breaking:** classifiers are built by hand from an `image_encoding.ImageEncoder` instead of `DualEncoderTowers`.
- The weights ImageEncoding pins (OpenAI CLIP and four SigLIP checkpoints, by their repository id) are downloaded at a fixed
  commit and verified against their digests; other checkpoints are loaded from the Hub as before.
- Images are resized by torchvision, which ImageEncoding installs. Where torchvision was missing, Pillow resized them, so
  scores there may differ slightly.
- `transformers` 5.9 or later is needed.
- Images are read and converted to RGB by [ImageContainer](https://github.com/ry-yoshida-dev/ImageContainer).

### Removed

- **Breaking:** the names below. Everything else `open_vocabulary_classification` exports keeps its name.

### Migration

| Before | Now |
| ------ | --- |
| `settings.export_onnx(directory)` | `settings.export(directory)` |
| `settings.export_triton(directory, prefix, config)` | `settings.export(directory, GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=prefix, triton_model=config))` |
| `onnx.ClassifierOnnxExporter(OnnxExporter(opset_version=...)).export(settings, directory)` | `settings.export(directory, GraphExportSettings(opset_version=...))` |
| `onnx.OnnxClassifierLoader.load(settings)` | `settings.build()` |
| `onnx.OnnxExportManifest.read(directory)` | `image_encoding.exports.ImageEncoderManifest.read(directory)`, and `TextEncoderManifest` for the logit scale and bias |
| `ClipClassifier(settings, towers)`, and the SigLIP classifiers | `ClipClassifier(settings, settings.encoder_settings().build())` |
| `backends.dual_encoder_towers.DualEncoderTowers`, `backends.tower_modules.TowerModules` | `image_encoding.ImageEncoder` and its `text_encoder` |
| `ClipArchitecture`, `SiglipArchitecture`, `backends.architectures`, `backends.architecture` | `settings.build()`; `image_encoding.ClipParameters` and `SiglipParameters` choose the architecture of a checkpoint |
| `ClipImageEncoder`, `ClipTextEncoder`, `SiglipImageEncoder`, `Siglip2NaFlexImageEncoder`, `SiglipTextEncoder`, `SiglipVisionTokens` | `settings.encoder_settings().build()`, whose `encode_tensors(images).embedding` and `text_encoder.encode_tensors(texts)` return the embeddings |
| `UniformAttentionPooling.pool(head, tokens, mask)` | `image_encoding.backends.siglip.uniform_attention_pooling.UniformAttentionPooling(head)(tokens, mask)` |
| `backends.checkpoint_config.CheckpointConfig` | `image_encoding.pretrained.transformers.TransformersCheckpoint` |
| `backends.siglip.core`, `backends.siglip.classifier` | `backends.siglip` |
| `settings.core`, `cache.core`, `prompt.core`, `prompt.queries.core` | `settings`, `cache`, `prompt`, `prompt.queries` |
| `cli.ImageFiles.find(paths, is_recursive)` | `image_container.ImageIterator.find_paths(paths, is_recursive=...)` |
| `cli.ImageFiles.load(path)`, `cli.ImageFileStream(paths, warnings)` | `image_container.PILImageContainer.from_path(path).value`, `image_container.ImageIterator(...)` |
| `OpenVocabularyClassifier.HIGH_BIT_DEPTH_MODES` | None: ImageContainer decides which modes are stretched |
| `result.classification_result`, `result.classification_record` | `result` |
