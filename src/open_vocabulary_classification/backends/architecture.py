from typing import Protocol

from ..settings import ClassifierSettings
from .dual_encoder import DualEncoderClassifier
from .dual_encoder_towers import DualEncoderTowers
from .tower_modules import TowerModules


class DualEncoderArchitecture(Protocol):
    """
    Architecture of a dual encoder checkpoint: how its PyTorch towers load and which classifier runs them.

    ``ClipArchitecture`` and ``SiglipArchitecture`` provide it, so loading, exporting and creating a classifier from
    exported graphs are written once for every family.
    """

    @property
    def value(self) -> str:
        """
        ``model_type`` of the checkpoints of this architecture.

        Returns
        -------
        str
            Checkpoint ``model_type``.
        """
        ...

    @property
    def is_onnx_exportable(self) -> bool:
        """
        Whether the towers of this architecture can be exported to ONNX.

        Returns
        -------
        bool
            True when ``load_modules`` returns traceable towers.
        """
        ...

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
            Towers in float32 on the CPU.
        """
        ...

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
            Classifier of this architecture.
        """
        ...

    def build(self, settings: ClassifierSettings) -> DualEncoderClassifier:
        """
        Load the classifier of this architecture, run by PyTorch.

        Parameters
        ----------
        settings : ClassifierSettings
            Checkpoint, pooling, text templates, batching, device and precision.

        Returns
        -------
        DualEncoderClassifier
            Loaded classifier.
        """
        ...
