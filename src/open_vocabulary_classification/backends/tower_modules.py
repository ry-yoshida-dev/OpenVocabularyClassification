from dataclasses import dataclass

import torch
from inference_engine import TorchGraphRuntime, TorchRuntime
from transformers import ProcessorMixin

from .dual_encoder_towers import DualEncoderTowers


@dataclass(frozen=True, eq=False)
class TowerModules:
    """
    PyTorch towers of a dual encoder checkpoint, loaded in float32 on the CPU, before they are run or exported.

    Each tower is a module whose ``forward`` takes its inputs as keyword arguments named as in ``image_input_names``
    or ``text_input_names`` and returns the unnormalized embedding, so the same modules are run by PyTorch and exported
    to ONNX.

    Attributes
    ----------
    processor : ProcessorMixin
        Processor of the checkpoint.
    image_encoder : torch.nn.Module
        Image tower and pooling.
    text_encoder : torch.nn.Module
        Text tower.
    image_input_names : tuple[str, ...]
        Arrays of the image processor the image tower takes.
    text_input_names : tuple[str, ...]
        Arrays of the tokenizer the text tower takes.
    logit_scale : float
        Factor turning cosine similarities into logits, read before any cast of the weights.
    logit_bias : float
        Offset added to the scaled similarities, read before any cast of the weights.
    text_token_limit : int
        Number of tokens the text tower reads, padding included.
    """

    processor: ProcessorMixin
    image_encoder: torch.nn.Module
    text_encoder: torch.nn.Module
    image_input_names: tuple[str, ...]
    text_input_names: tuple[str, ...]
    logit_scale: float
    logit_bias: float
    text_token_limit: int

    def to_towers(self, runtime: TorchRuntime) -> DualEncoderTowers:
        """
        Run the towers with PyTorch, moving and casting the modules in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        DualEncoderTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        embedding_output: tuple[str, ...] = (DualEncoderTowers.EMBEDDING_OUTPUT,)
        return DualEncoderTowers(
            processor=self.processor,
            image_encoder=TorchGraphRuntime(self.image_encoder, runtime, self.image_input_names, embedding_output),
            text_encoder=TorchGraphRuntime(self.text_encoder, runtime, self.text_input_names, embedding_output),
            logit_scale=self.logit_scale,
            logit_bias=self.logit_bias,
            text_token_limit=self.text_token_limit,
        )
