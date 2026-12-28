# open_vocabulary_classification

## Overview

Classifier, prompt, settings and result types for open-vocabulary image classification, and the YAML
presets of every supported model.

## Components

| Component | Description |
| --------- | ----------- |
| [classifier.py](./classifier.py) | `OpenVocabularyClassifier`, which classifies images and embeddings and embeds images, texts and prompts. |
| [classifier_loader.py](./classifier_loader.py) | `load_classifier`, which loads the classifier of its settings. |
| [image_embedder.py](./image_embedder.py) | `ImageEmbedder`, which converts, pads and embeds images and visual references in mini-batches. |
| [square_padder.py](./square_padder.py) | `SquarePadder`, which pads images to a centered square that the preprocessing of the model shows whole. |
| [image_tiler.py](./image_tiler.py) | `ImageTiler`, which cuts images into overlapping tiles for finding small objects. |
| [settings.py](./settings.py) | `ClassifierSettings`: the encoder, as ImageEncoding describes it, and how classes are scored. |
| [preset_loader.py](./preset_loader.py) | `CLASSIFIER_PRESETS`, which loads the presets of `config/` by `<backend>/<name>`. |
| [aggregation/](./aggregation/README.md) | `PromptAggregation`, the steps merging the embeddings of a class. |
| [prompt/](./prompt/README.md) | `Prompt`, its query types, and text templates. |
| [scoring/](./scoring/README.md) | From the logits of the prompt embeddings to class scores. |
| [results/](./results/README.md) | `ClassificationResult`, which classifiers return. |
| [cache/](./cache/README.md) | Prompt embedding caches. |
| [config/](./config/README.md) | YAML presets of every backend, loaded by `CLASSIFIER_PRESETS`. |
| [cli/](./cli/README.md) | The `open-vocabulary-classify` command. |

## Examples

```python
classifier = load_classifier(CLASSIFIER_PRESETS.load("clip/openai_vit_b16"))

result = classifier.classify(image, Prompt.from_class_names(("cat", "dog")))
tiled_results = classifier.classify_images(images, prompt, ImageTiler(grid_size=3))
for result in classifier.iter_classify_images(lazily_loaded_images, prompt):
    ...
```
