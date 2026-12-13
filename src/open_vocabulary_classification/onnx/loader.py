from pathlib import Path
from typing import cast

from inference_engine import GraphRuntime, OnnxGraphRuntime
from transformers import AutoProcessor, ProcessorMixin

from ..backends.architecture import DualEncoderArchitecture
from ..backends.architectures import DualEncoderArchitectures
from ..backends.dual_encoder import DualEncoderClassifier
from ..backends.dual_encoder_towers import DualEncoderTowers
from ..settings import ClassifierSettings
from .manifest import OnnxExportManifest


class OnnxClassifierLoader:
    """
    Creates a classifier on the graphs of an ONNX export directory, run by ONNX Runtime.
    """

    @staticmethod
    def load(settings: ClassifierSettings) -> DualEncoderClassifier:
        """
        Load the classifier of an export directory.

        Parameters
        ----------
        settings : ClassifierSettings
            Export directory as ``weights_path``, with the backend and pooling it was exported with; ``onnx_providers``
            or else the providers of ``device`` run the graphs.

        Returns
        -------
        DualEncoderClassifier
            Classifier of the exported architecture.

        Raises
        ------
        ValueError
            If the export was made for another backend or pooling.
        TypeError
            If the saved processor cannot be loaded as a processor.
        """
        directory: Path = Path(settings.weights_path)
        manifest: OnnxExportManifest = OnnxExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        if manifest.image_pooling is not settings.image_pooling:
            raise ValueError(
                f"{directory} bakes in {manifest.image_pooling} pooling, not {settings.image_pooling}; "
                + "export the checkpoint again with this pooling."
            )
        processor: object = cast(object, AutoProcessor.from_pretrained(directory))
        if not isinstance(processor, ProcessorMixin):
            raise TypeError(f"{directory} holds no processor. got {type(processor)}")
        architecture: DualEncoderArchitecture = DualEncoderArchitectures.of_model_type(
            manifest.backend, manifest.model_type
        )
        towers: DualEncoderTowers = DualEncoderTowers(
            processor=processor,
            image_encoder=OnnxClassifierLoader._graph(settings, directory / manifest.IMAGE_ENCODER_FILE),
            text_encoder=OnnxClassifierLoader._graph(settings, directory / manifest.TEXT_ENCODER_FILE),
            logit_scale=manifest.logit_scale,
            logit_bias=manifest.logit_bias,
            text_token_limit=manifest.text_token_limit,
        )
        return architecture.create(settings, towers)

    @staticmethod
    def _graph(settings: ClassifierSettings, path: Path) -> GraphRuntime:
        if settings.onnx_providers:
            return OnnxGraphRuntime(path, settings.onnx_providers)
        return OnnxGraphRuntime.on_device(path, settings.device)
