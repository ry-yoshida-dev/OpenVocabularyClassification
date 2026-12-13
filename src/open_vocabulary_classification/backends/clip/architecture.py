from enum import StrEnum
from typing import cast

from inference_engine import TorchRuntime
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    MetaClip2Model,
    PreTrainedTokenizerBase,
)

from ...settings import ClassifierSettings
from ..checkpoint_config import CheckpointConfig
from ..dual_encoder import DualEncoderClassifier
from ..dual_encoder_towers import DualEncoderTowers
from ..tower_modules import TowerModules
from .classifier import ClipClassifier
from .image_encoder import ClipImageEncoder
from .text_encoder import ClipTextEncoder


class ClipArchitecture(StrEnum):
    """
    CLIP-family architecture, identified by the ``model_type`` of a checkpoint.

    A checkpoint without ``preprocessor_config.json`` (e.g. most Apple DFN CLIP weights) is preprocessed as OpenAI
    CLIP was: bicubic resize of the shorter side and a center crop to the vision tower's resolution, normalized by the
    OpenAI CLIP mean and standard deviation.

    Attributes
    ----------
    CLIP : str
        CLIP: OpenAI CLIP, OpenCLIP, MetaCLIP and DFN CLIP weights.
    METACLIP_2 : str
        MetaCLIP 2, trained on worldwide, multilingual data with an XLM-RoBERTa tokenizer.
    """

    CLIP = "clip"
    METACLIP_2 = "metaclip_2"

    @classmethod
    def of_checkpoint(cls, weights_path: str) -> "ClipArchitecture":
        """
        Read the architecture of a checkpoint from its configuration.

        Parameters
        ----------
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.

        Returns
        -------
        ClipArchitecture
            Architecture of the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint is not a CLIP-family model.
        """
        model_type: str = CheckpointConfig.read_model_type(weights_path)
        model_types: list[str] = sorted(architecture.value for architecture in cls)
        if model_type not in model_types:
            raise ValueError(f"{weights_path} is a {model_type!r} model, not one of {model_types}.")
        return cls(model_type)

    @property
    def is_onnx_exportable(self) -> bool:
        """
        Whether the towers of this architecture can be exported to ONNX.

        Returns
        -------
        bool
            True for every CLIP-family architecture.
        """
        return True

    def load_modules(self, settings: ClassifierSettings) -> TowerModules:
        """
        Load the PyTorch towers of a checkpoint of this architecture.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint and pooling.

        Returns
        -------
        TowerModules
            Towers in float32 on the CPU, with the logit scale of the model.
        """
        model: CLIPModel | MetaClip2Model = self._load_model(settings.weights_path)
        return TowerModules(
            processor=self._load_processor(settings.weights_path),
            image_encoder=ClipImageEncoder(model, settings.image_pooling),
            text_encoder=ClipTextEncoder(model),
            image_input_names=("pixel_values",),
            text_input_names=("input_ids", "attention_mask"),
            logit_scale=float(model.logit_scale.exp().item()),
            logit_bias=0.0,
            text_token_limit=model.text_model.embeddings.position_embedding.num_embeddings,
        )

    def create(self, settings: ClassifierSettings, towers: DualEncoderTowers) -> DualEncoderClassifier:
        """
        Create the classifier of this architecture on towers run by any runtime.

        Parameters
        ----------
        settings : ClassifierSettings
            Pooling, text templates and batching.
        towers : DualEncoderTowers
            Towers of a checkpoint of this architecture.

        Returns
        -------
        DualEncoderClassifier
            ``ClipClassifier``.
        """
        return ClipClassifier(settings, towers)

    def build(self, settings: ClassifierSettings) -> DualEncoderClassifier:
        """
        Load the classifier of this architecture, run by PyTorch.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint of this architecture, pooling, text templates, batching, device and precision.

        Returns
        -------
        DualEncoderClassifier
            Loaded ``ClipClassifier``.
        """
        runtime: TorchRuntime = TorchRuntime(settings.device, settings.precision)
        return self.create(settings, self.load_modules(settings).to_towers(runtime))

    def _load_model(self, weights_path: str) -> CLIPModel | MetaClip2Model:
        match self:
            case ClipArchitecture.CLIP:
                return CLIPModel.from_pretrained(weights_path)
            case ClipArchitecture.METACLIP_2:
                return MetaClip2Model.from_pretrained(weights_path)

    @staticmethod
    def _load_processor(weights_path: str) -> CLIPProcessor:
        if CheckpointConfig.has_image_processor_config(weights_path):
            return CLIPProcessor.from_pretrained(weights_path)
        image_size: int = CheckpointConfig.read_image_size(weights_path)
        tokenizer: object = cast(object, AutoTokenizer.from_pretrained(weights_path))
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError(f"expected a tokenizer for {weights_path}. got {type(tokenizer)}")
        return CLIPProcessor(
            image_processor=CLIPImageProcessor(
                size={"shortest_edge": image_size}, crop_size={"height": image_size, "width": image_size}
            ),
            tokenizer=tokenizer,
        )
