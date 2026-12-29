# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break the API.

## [Unreleased]

## [0.4.1] - 2026-12-29

### Changed

- **Breaking**, since 0.4.0: with `is_letterboxed: false`, CLIP raises `ValueError` for images thousands of times longer than
  wide, such as 4000 x 1 pixels, as ImageEncoding 0.6.0 does; resizing them took gigabytes.

### Fixed

- `Prompt.from_class_names` takes generators and other iterables again, which 0.4.0 refused.
- `classify_images` and `embed_images` read each image of a sequence that loads them on access once; 0.4.0 read them twice.

## [0.4.0] - 2026-12-29

### Changed

- Needs ImageEncoding 0.6.0, ImageContainer 0.5.1, InferenceEngine 0.8.0, DictConfigHandler 0.3.1 and ModelDownloader 0.6.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** `Prompt.from_class_names` raises `ValueError` for a repeated class name, which it dropped without a word, so
  that the ids of the classes after it no longer matched the names given.
- **Breaking:** `Prompt.from_class_names`, `Prompt.from_texts` and `OpenVocabularyClassifier.embed_texts` raise `TypeError`
  for one string where they take several; its characters were read as classes, phrases or texts.
- **Breaking:** `OpenVocabularyClassifier.settings` raises `ValueError` when anything of the encoder but its batch size is
  replaced. The loaded model kept running, but was scored as the new `backend` says.
- **Breaking:** images without pixels raise `ValueError`; some were padded and classified as a plain square.
- **Breaking:** `Prompt` raises `TypeError` for a query that is neither a `TextQuery` nor a `VisualQuery`. A plain string was
  accepted and left out, so that its class got the scores of the class after it.
- **Breaking:** `cache.QueryEmbedder.embed` takes `is_letterboxed` and `batch_size`, which it hands to `embed_references` with
  the references; `cache.EmbeddingCache.get` takes `compute`, which was a field.
- **Breaking:** `OpenVocabularyClassifier` raises `ValueError` for an encoder loaded from other settings than
  `settings.encoder`, the batch size aside. A CLIP encoder given with SigLIP settings was scored with a sigmoid.
- **Breaking:** `classify_images` and `embed_images` raise `TypeError` for a generator or other iterator, which
  `classify_images` used up and returned no results for; `iter_classify_images` and `iter_embed_images` take those.
- `VisualReference` holds a copy of its image, so a picture edited or closed afterwards no longer changes or breaks the query.
- Images longer than 4096 pixels are shrunk by a whole factor before they are padded to a square, so their scores change
  slightly.
- `ImageEmbedder` converts, pads and embeds images, which `OpenVocabularyClassifier` did itself.

### Fixed

- Classes are ranked by their logits where their scores round to the same value. SigLIP scores every class of a visual query
  that is similar enough 1.0, so `top`, `top_k` and the filters put the first class of the prompt first.
- Sigmoid scores of logits below about -37 are no longer 0.0.
- Visual references are embedded again when `is_letterboxed` is replaced; the earlier embeddings were kept.
- A batch size raised after loading is used; images still ran in mini-batches of the size the encoder was loaded with.
- Visual references are converted and padded one mini-batch at a time instead of all at once.
- Visual references of all queries of a prompt share mini-batches, of the batch size set last. Every query ran its own, so 50
  classes of one reference each took 50 forward passes.
- Views of an `ImageTiler` fill every mini-batch; 5 views per image ran as 4 and 1 with a batch size of 4.
- Images without pixels are refused before any image is embedded, instead of when their mini-batch is reached.
- `open-vocabulary-classify` reports a reference image that is too large to read instead of showing a traceback.
- A long, thin image no longer takes the memory of a square of its length: one of 20000 x 100 pixels took 1.2 GB, now 48 MB.
- `is_letterboxed` shows images whole with checkpoints whose center crop is smaller than what they resize images to, too.
- Streams hold one mini-batch of images at once, as documented, instead of two; so do visual references being converted.
- `open-vocabulary-classify` refuses the query `@` without a path, which took the images of the working directory.
- `open-vocabulary-classify` escapes file and class names the output cannot encode instead of ending the run at the first.
- The model is freed with its classifier instead of at a later run of the garbage collector.
- `open-vocabulary-classify` names the file it cannot read; it printed the number of the error, such as `2`.

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0 and ImageEncoding 0.3.0.

### Changed

- **Breaking:** classifiers are loaded by a function, and the presets module says what it does.

  | Before | After |
  | ------ | ----- |
  | `ClassifierLoader.load(settings, model_downloader)` | `load_classifier(settings, model_downloader)` |
  | `presets.CLASSIFIER_PRESETS` | `preset_loader.CLASSIFIER_PRESETS`, still importable from `open_vocabulary_classification` |

## [0.2.0] - 2026-12-28

### Added

- `ClassifierLoader.load(settings, model_downloader=None)` loads a classifier, checking the license of its weights against the
  use policy of the downloader. Every preset names weights ImageEncoding pins and declares the license of.

### Changed

- **Breaking:** `ClassifierSettings` is `encoder`, the `EncoderSettings` of ImageEncoding as they are, and what only classifying
  needs: `is_letterboxed`, `text_templates` and `aggregation`. YAML files follow, and are built by DataclassInitializer: a
  missing or unknown field raises `ValueError` instead of `KeyError`.
- **Breaking:** settings that give no `batch_size` run 16 images at once instead of 8; the presets keep theirs.
- **Breaking:** importing the package loads PyTorch and `transformers`, which takes about two seconds.
- **Breaking:** `OpenVocabularyClassifier` is the one classifier, of every model and runtime, instead of a base class.
- **Breaking:** `ClassificationResult` holds the `ClassScores` of the image as `class_scores` instead of repeating them.
- **Breaking:** `EmbeddingLayout.entries` are `EntryLabel`, and `cells` are the sentences and visual queries they embed.
- **Breaking:** `open-vocabulary-classify` refuses `--tile-overlap` without `--tile-grid` instead of ignoring it.
- **Breaking:** exports made with an earlier version no longer load, since ImageEncoding records other settings in them.
  Export every checkpoint again.
- Images are resized on the device of the model instead of always on the CPU, so scores on a GPU change slightly.
- **Breaking:** classes are named after what they do; what they compute is unchanged. `is_letterboxed` and the options of
  `open-vocabulary-classify` keep their names.

  | Before | Now |
  | ------ | --- |
  | `ImageTiling`, `image_tiling` | `ImageTiler`, `image_tiler` |
  | `tiling=` of the methods of `OpenVocabularyClassifier` | `tiler=` |
  | `Letterbox`, `letterbox` | `SquarePadder`, `square_padder` |
  | `LogitAggregation` | `LogitAggregator`, in `scoring.logit_aggregator` |
  | `PreparedPrompt.aggregation` | `PreparedPrompt.aggregator` |
  | `cache.QueryEmbeddingStore`, `cache.store` | `cache.QueryEmbedder`, `cache.query_embedder` |

### Fixed

- `open-vocabulary-classify` no longer prints `<None reference images>` for a class whose prompts were merged before they were
  compared with the image.

### Removed

- **Breaking:** the names below, and the folders `options` and `backends`.

### Migration

| Before | Now |
| ------ | --- |
| `settings.build()` | `ClassifierLoader.load(settings)` |
| `settings.export(directory, export_settings)` | `image_encoding.EncoderExporter().export(settings.encoder, directory, export_settings)` |
| `settings.encoder_settings()` | `settings.encoder` |
| `ClassifierSettings.from_mapping(values)`, `AggregationStep.from_mapping(values)` | `DataclassInitializer.build(ClassifierSettings, values)`, `DataclassInitializer.build(AggregationStep, values)` |
| `step.to_mapping()` | `dataclasses.asdict(step)` |
| `ClassifierBackend.CLIP`, `ClassifierBackend.SIGLIP` | `image_encoding.EncoderBackend.CLIP`, `EncoderBackend.SIGLIP` |
| `backend`, `weights_path` | `encoder.backend`, `encoder.weights.name` |
| `device`, `precision`, `batch_size`, `runtime` and the other runtime fields | `encoder.execution.device`, and so on |
| `PresetCatalog.load(ClassifierBackend.CLIP, "openai_vit_b16")`, `PresetCatalog.load_file(path)` | `CLASSIFIER_PRESETS.load("clip/openai_vit_b16")`, `CLASSIFIER_PRESETS.load_file(path)` |
| `PresetCatalog.names(backend)` | `CLASSIFIER_PRESETS.names()`, each as `<backend>/<name>` |
| `image_pooling: patch_mean`, any other `image_pooling` | `encoder.features.is_patch_mean_embedded: true`, `false` (the default) |
| `image_fit: letterbox`, `image_fit: native` | `is_letterboxed: true` (the default), `false` |
| `aggregation: [...]` in YAML, `PromptAggregation.of(steps)` | `aggregation: {steps: [...]}`, `PromptAggregation(tuple(steps))` |
| `--pooling patch_mean`, `--image-fit native` | `--patch-mean`, `--no-letterbox` |
| `ImagePooling`, `ImageFit`, `backend.supported_image_poolings`, `backend.trained_image_pooling` | The two booleans; every backend takes both |
| `ClipClassifier`, `SiglipClassifier`, `Siglip2NaFlexClassifier`, and their bases | `OpenVocabularyClassifier`; `settings.encoder.backend` tells the family |
| `classifier.batch_size`, `classifier.image_pooling`, `classifier.score_activation` | `classifier.settings.encoder.execution.batch_size`, `classifier.settings.encoder.features.is_patch_mean_embedded`, `ScoreActivation.of(classifier.settings.encoder.backend)` |
| `result.scores`, `result.class_logits`, `result.matched_entry_ids` | `result.class_scores.scores`, `result.class_scores.class_logits`, `result.class_scores.matched_entry_ids` |
| `result.aggregation`, `result.score_activation` | `result.layout.aggregation`, `ScoreActivation.of(classifier.settings.encoder.backend)` |
| `ClassScores.of(aggregation, logits, activation)` | `aggregator.score(logits, activation)` |
| `LogitAggregation.of(layout)` | `LogitAggregator(layout.entries, layout.aggregation)` |
| `EmbeddingLayout.of(prompt, templates, aggregation)`, `layout.entry_labels` | `EmbeddingLayout(prompt, templates, aggregation)`, `layout.entries` |
| `EmbeddingEntry` | `EntryLabel`; `layout.cells` and `layout.embedding_group_ids` tell its members |
| `PromptKind`, `query.kind`, `prompt.kinds`, `matched_query_kind` in records | The class of the query, `TextQuery` or `VisualQuery`; in records, `matched_query_text` or `matched_query_reference_count` is given |
| `Device`, `Precision`, `RuntimeKind`, `GraphExportSettings` and the ONNX Runtime and Triton types | The same names in `inference_engine`; `GraphExportSettings` is `OnnxExportSettings` |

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
