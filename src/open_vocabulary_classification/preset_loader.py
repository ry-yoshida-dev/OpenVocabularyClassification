"""Loading of the packaged presets, each naming weights with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .settings import ClassifierSettings

CLASSIFIER_PRESETS: PresetCatalog[ClassifierSettings] = PresetCatalog(
    ClassifierSettings, package="open_vocabulary_classification", section="classifier"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``load_classifier(CLASSIFIER_PRESETS.load("clip/openai_vit_b16"))`` is the shortest way to a classifier, and
``load_file`` reads an edited copy of a preset.
"""
