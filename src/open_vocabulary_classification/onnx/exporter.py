from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import OnnxExporter, RuntimeKind, TritonModelConfig, TritonModelRepository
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
    Exports the image and text towers of a dual encoder checkpoint to ONNX graphs with a dynamic batch size, as files
    for ONNX Runtime or as a Triton model repository.

    The towers are the same modules PyTorch runs, traced on a mini-batch the processor builds from blank images and
    short sentences, so the graphs take exactly the arrays the processor produces at inference. The processor and an
    ``OnnxExportManifest`` are saved in the export directory, which the client keeps in either case.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_SENTENCES: ClassVar[tuple[str, ...]] = ("a photo", "a cat")
    BATCH_AXIS: ClassVar[str] = "batch"

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    IMAGE_MODEL_SUFFIX: ClassVar[str] = "_image_encoder"
    TEXT_MODEL_SUFFIX: ClassVar[str] = "_text_encoder"

    def export(self, settings: ClassifierSettings, directory: Path) -> OnnxExportManifest:
        """
        Export the towers of the checkpoint of ``settings`` as graph files that ONNX Runtime runs.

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
        architecture: DualEncoderArchitecture = self._architecture(settings)
        image_file: str = OnnxExportManifest.IMAGE_ENCODER_FILE
        text_file: str = OnnxExportManifest.TEXT_ENCODER_FILE
        return self._export(
            settings,
            architecture,
            directory,
            RuntimeKind.ONNX,
            (image_file, directory / image_file),
            (text_file, directory / text_file),
        )

    def export_triton(
        self,
        settings: ClassifierSettings,
        directory: Path,
        model_name_prefix: str | None = None,
        config: TritonModelConfig | None = None,
    ) -> OnnxExportManifest:
        """
        Export the towers of the checkpoint of ``settings`` as two models of a Triton model repository.

        The repository is written to the ``TRITON_REPOSITORY_DIRECTORY`` of ``directory``, to be served by Triton;
        ``directory`` itself, with the processor and manifest, is what a client loads with ``runtime`` ``TRITON``.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint, backend and pooling; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.
        model_name_prefix : str | None
            Prefix of the model names, followed by ``IMAGE_MODEL_SUFFIX`` and ``TEXT_MODEL_SUFFIX``; None takes the
            last component of ``settings.weights_path``. Give each export served by one server its own prefix.
        config : TritonModelConfig | None
            Serving options of both models; None takes the defaults, which run every request as sent. A positive
            ``max_batch_size`` must be at least the classifier ``batch_size`` and the number of texts embedded at once.

        Returns
        -------
        OnnxExportManifest
            Manifest saved with the processor, naming the models.

        Raises
        ------
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the architecture cannot be exported, or the model names are not
            valid directory names.
        """
        architecture: DualEncoderArchitecture = self._architecture(settings)
        prefix: str = Path(settings.weights_path).name if model_name_prefix is None else model_name_prefix
        image_model: str = prefix + self.IMAGE_MODEL_SUFFIX
        text_model: str = prefix + self.TEXT_MODEL_SUFFIX
        repository: TritonModelRepository = TritonModelRepository(
            directory / OnnxExportManifest.TRITON_REPOSITORY_DIRECTORY
        )
        model_config: TritonModelConfig = TritonModelConfig() if config is None else config
        return self._export(
            settings,
            architecture,
            directory,
            RuntimeKind.TRITON,
            (image_model, repository.add_model(image_model, model_config)),
            (text_model, repository.add_model(text_model, model_config)),
        )

    @staticmethod
    def _architecture(settings: ClassifierSettings) -> DualEncoderArchitecture:
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")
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
        runtime: RuntimeKind,
        image_graph: tuple[str, Path],
        text_graph: tuple[str, Path],
    ) -> OnnxExportManifest:
        image_name, image_path = image_graph
        text_name, text_path = text_graph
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
        self._export_tower(modules.image_encoder, image_features, modules.image_input_names, image_path)
        self._export_tower(modules.text_encoder, text_features, modules.text_input_names, text_path)
        modules.processor.save_pretrained(directory)
        manifest: OnnxExportManifest = OnnxExportManifest(
            backend=settings.backend,
            model_type=architecture.value,
            image_pooling=settings.image_pooling,
            logit_scale=modules.logit_scale,
            logit_bias=modules.logit_bias,
            text_token_limit=modules.text_token_limit,
            source_weights_path=settings.weights_path,
            runtime=runtime,
            image_encoder=image_name,
            text_encoder=text_name,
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
