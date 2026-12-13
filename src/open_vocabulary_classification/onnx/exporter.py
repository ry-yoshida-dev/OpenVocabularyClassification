from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import OnnxExporter, RuntimeKind
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ..backends.architecture import DualEncoderArchitecture
from ..backends.architectures import DualEncoderArchitectures
from ..backends.dual_encoder_towers import DualEncoderTowers
from ..backends.tower_modules import TowerModules
from ..settings import ClassifierSettings
from .manifest import OnnxExportManifest


@dataclass(frozen=True)
class ClassifierOnnxExporter:
    """
    Exports the image and text towers of a dual encoder checkpoint to ONNX graphs with a dynamic batch size.

    The towers are the same modules PyTorch runs, traced on a mini-batch the processor builds from blank images and
    short sentences, so the graphs take exactly the arrays the processor produces at inference. The processor and an
    ``OnnxExportManifest`` are saved next to the graphs.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_SENTENCES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    BATCH_AXIS: ClassVar[str] = "batch"

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    def export(self, settings: ClassifierSettings, directory: Path) -> OnnxExportManifest:
        """
        Export the towers of the checkpoint of ``settings``.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint, backend and pooling; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.

        Returns
        -------
        OnnxExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH`` or the architecture cannot be exported.
        """
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")
        architecture: DualEncoderArchitecture = DualEncoderArchitectures.of_checkpoint(
            settings.backend, settings.weights_path
        )
        if not architecture.is_onnx_exportable:
            raise ValueError(f"{architecture.value} checkpoints cannot be exported to ONNX.")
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
        self._export_tower(
            modules.image_encoder,
            image_features,
            modules.image_input_names,
            directory / OnnxExportManifest.IMAGE_ENCODER_FILE,
        )
        self._export_tower(
            modules.text_encoder,
            text_features,
            modules.text_input_names,
            directory / OnnxExportManifest.TEXT_ENCODER_FILE,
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
        )
        manifest.write(directory)
        return manifest

    def _export_tower(
        self,
        tower: torch.nn.Module,
        features: Mapping[str, object],
        input_names: Sequence[str],
        path: Path,
    ) -> None:
        example_inputs: dict[str, torch.Tensor] = {}
        for name in input_names:
            values: object = features[name]
            if not isinstance(values, torch.Tensor):
                raise TypeError(f"the processor returned {type(values)} for {name!r}, not a tensor.")
            example_inputs[name] = values
        self.exporter.export(
            tower.eval(),
            example_inputs,
            (DualEncoderTowers.EMBEDDING_OUTPUT,),
            {name: {0: self.BATCH_AXIS} for name in input_names},
            path,
        )
