from enum import StrEnum

import torch
from inference_engine import TorchRuntime
from transformers import Siglip2Model, Siglip2Processor, SiglipModel, SiglipProcessor

from ...settings import ClassifierSettings
from ..checkpoint_config import CheckpointConfig
from ..dual_encoder import DualEncoderClassifier
from ..dual_encoder_towers import DualEncoderTowers
from ..tower_modules import TowerModules
from .classifier import Siglip2NaFlexClassifier, SiglipClassifier
from .image_encoder import SiglipImageEncoder
from .naflex_image_encoder import Siglip2NaFlexImageEncoder
from .text_encoder import SiglipTextEncoder


class SiglipArchitecture(StrEnum):
    """
    SigLIP-family architecture, identified by the ``model_type`` of a checkpoint.

    Attributes
    ----------
    FIXED_RESOLUTION : str
        SigLIP and the fixed-resolution SigLIP 2 weights, e.g. ``google/siglip2-base-patch16-224``.
    NAFLEX : str
        SigLIP 2 NaFlex weights keeping the aspect ratio, e.g. ``google/siglip2-base-patch16-naflex``.
    """

    FIXED_RESOLUTION = "siglip"
    NAFLEX = "siglip2"

    @classmethod
    def of_checkpoint(cls, weights_path: str) -> "SiglipArchitecture":
        """
        Read the architecture of a checkpoint from its configuration.

        Parameters
        ----------
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.

        Returns
        -------
        SiglipArchitecture
            Architecture of the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint is not a SigLIP-family model.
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
            False for ``NAFLEX``, whose position embeddings are resized from data-dependent grid sizes.
        """
        match self:
            case SiglipArchitecture.FIXED_RESOLUTION:
                return True
            case SiglipArchitecture.NAFLEX:
                return False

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
            Towers in float32 on the CPU, with the logit scale and bias of the model.

        Raises
        ------
        ValueError
            If the vision tower of the checkpoint has no attention pooling head.
        """
        match self:
            case SiglipArchitecture.FIXED_RESOLUTION:
                model: SiglipModel | Siglip2Model = SiglipModel.from_pretrained(settings.weights_path)
                processor: SiglipProcessor | Siglip2Processor = SiglipProcessor.from_pretrained(settings.weights_path)
            case SiglipArchitecture.NAFLEX:
                model = Siglip2Model.from_pretrained(settings.weights_path)
                processor = Siglip2Processor.from_pretrained(settings.weights_path)
        if not model.vision_model.use_head:
            raise ValueError(f"{settings.weights_path} has no attention pooling head to embed images with.")
        image_encoder: torch.nn.Module
        image_input_names: tuple[str, ...]
        if isinstance(model, Siglip2Model):
            image_encoder = Siglip2NaFlexImageEncoder(model, settings.image_pooling)
            image_input_names = ("pixel_values", "pixel_attention_mask", "spatial_shapes")
        else:
            image_encoder = SiglipImageEncoder(model, settings.image_pooling)
            image_input_names = ("pixel_values",)
        return TowerModules(
            processor=processor,
            image_encoder=image_encoder,
            text_encoder=SiglipTextEncoder(model),
            image_input_names=image_input_names,
            text_input_names=("input_ids",),
            logit_scale=float(model.logit_scale.exp().item()),
            logit_bias=float(model.logit_bias.item()),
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
            ``SiglipClassifier`` or ``Siglip2NaFlexClassifier``.
        """
        match self:
            case SiglipArchitecture.FIXED_RESOLUTION:
                return SiglipClassifier(settings, towers)
            case SiglipArchitecture.NAFLEX:
                return Siglip2NaFlexClassifier(settings, towers)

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
            Loaded ``SiglipClassifier`` or ``Siglip2NaFlexClassifier``.
        """
        runtime: TorchRuntime = TorchRuntime(settings.device, settings.precision)
        return self.create(settings, self.load_modules(settings).to_towers(runtime))
