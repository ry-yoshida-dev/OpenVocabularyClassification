from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ..backends.architecture import DualEncoderArchitecture
from ..backends.architectures import DualEncoderArchitectures
from ..backends.dual_encoder_towers import DualEncoderTowers
from ..backends.tower_modules import TowerModules
from ..settings import ClassifierSettings
from .manifest import OnnxExportManifest


class ClassifierOnnxExporter:
    """
    Exports the image and text towers of a dual encoder checkpoint to ONNX graphs with a dynamic batch size, as files
    for ONNX Runtime or as a Triton model repository.

    The towers are the same modules PyTorch runs, traced on a mini-batch the processor builds from blank images and
    short sentences, so the graphs take exactly the arrays the processor produces at inference. The processor and an
    ``OnnxExportManifest`` are saved in the export directory, which the client keeps in either case.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_SENTENCES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    TEXT_ENCODER_ROLE: ClassVar[str] = "text_encoder"

    def export(
        self, settings: ClassifierSettings, directory: Path, export_settings: GraphExportSettings
    ) -> OnnxExportManifest:
        """
        Export the towers of the checkpoint of ``settings``.

        ``directory``, with the processor and manifest, is what a client loads. For Triton, the towers are two models of
        the repository in its ``TRITON_REPOSITORY_DIRECTORY``, which the server serves; give each export served by one
        server its own model name prefix, and a positive ``max_batch_size`` of at least the classifier ``batch_size``
        and the number of texts embedded at once.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint, backend and pooling; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : GraphExportSettings
            ONNX files or a Triton model repository, with the names and serving options of its models.

        Returns
        -------
        OnnxExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the architecture cannot be exported, or the Triton model names
            are not valid directory names.
        """
        architecture: DualEncoderArchitecture = self._architecture(settings)
        return self._export(
            settings, architecture, directory, export_settings.exporter(directory, settings.weights_path)
        )

    @staticmethod
    def _architecture(settings: ClassifierSettings) -> DualEncoderArchitecture:
        settings.check_exportable()
        architecture: DualEncoderArchitecture = DualEncoderArchitectures.of_checkpoint(
            settings.backend, settings.weights_path
        )
        if not architecture.is_onnx_exportable:
            raise ValueError(f"{architecture.value} checkpoints cannot be exported to ONNX.")
        return architecture

    def _export(
        self,
        settings: ClassifierSettings,
        architecture: DualEncoderArchitecture,
        directory: Path,
        exporter: GraphExporter,
    ) -> OnnxExportManifest:
        modules: TowerModules = architecture.load_modules(settings)
        image_features: BatchFeature = modules.processor.image_processor(
            images=[Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES], return_tensors="pt"
        )
        text_features: BatchEncoding = modules.processor.tokenizer(
            list(self.EXAMPLE_SENTENCES),
            padding="max_length",
            max_length=modules.text_token_limit,
            return_tensors="pt",
        )
        image_graph: str = exporter.export(
            self.IMAGE_ENCODER_ROLE,
            modules.image_encoder,
            self._example_inputs(image_features, modules.image_input_names),
            (DualEncoderTowers.EMBEDDING_OUTPUT,),
        )
        text_graph: str = exporter.export(
            self.TEXT_ENCODER_ROLE,
            modules.text_encoder,
            self._example_inputs(text_features, modules.text_input_names),
            (DualEncoderTowers.EMBEDDING_OUTPUT,),
        )
        modules.processor.save_pretrained(directory)
        manifest: OnnxExportManifest = OnnxExportManifest(
            backend=settings.backend,
            model_type=architecture.value,
            image_pooling=settings.image_pooling,
            logit_scale=modules.logit_scale,
            logit_bias=modules.logit_bias,
            text_token_limit=modules.text_token_limit,
            source_weights_path=settings.weights_path,
            runtime=exporter.runtime,
            image_encoder=image_graph,
            text_encoder=text_graph,
        )
        manifest.write(directory)
        return manifest

    @staticmethod
    def _example_inputs(features: Mapping[str, object], input_names: Sequence[str]) -> dict[str, torch.Tensor]:
        example_inputs: dict[str, torch.Tensor] = {}
        for name in input_names:
            values: object = features[name]
            if not isinstance(values, torch.Tensor):
                raise TypeError(f"the processor returned {type(values)} for {name!r}, not a tensor.")
            example_inputs[name] = values
        return example_inputs
