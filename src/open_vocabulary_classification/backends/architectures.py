from ..options import ClassifierBackend
from .architecture import DualEncoderArchitecture


class DualEncoderArchitectures:
    """
    Finds the architecture of a backend, importing only the sub-package of that backend.
    """

    @staticmethod
    def of_checkpoint(backend: ClassifierBackend, weights_path: str) -> DualEncoderArchitecture:
        """
        Read the architecture of a checkpoint from its configuration.

        Parameters
        ----------
        backend : ClassifierBackend
            Family the checkpoint must belong to.
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.

        Returns
        -------
        DualEncoderArchitecture
            Architecture of the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend.
        """
        match backend:
            case ClassifierBackend.CLIP:
                from .clip import ClipArchitecture

                return ClipArchitecture.of_checkpoint(weights_path)
            case ClassifierBackend.SIGLIP:
                from .siglip import SiglipArchitecture

                return SiglipArchitecture.of_checkpoint(weights_path)

    @staticmethod
    def of_model_type(backend: ClassifierBackend, model_type: str) -> DualEncoderArchitecture:
        """
        Find the architecture of a backend by checkpoint ``model_type``.

        Parameters
        ----------
        backend : ClassifierBackend
            Family of the architecture.
        model_type : str
            Checkpoint ``model_type`` of the architecture.

        Returns
        -------
        DualEncoderArchitecture
            Architecture of ``model_type``.

        Raises
        ------
        ValueError
            If ``backend`` has no architecture of ``model_type``.
        """
        match backend:
            case ClassifierBackend.CLIP:
                from .clip import ClipArchitecture

                return ClipArchitecture(model_type)
            case ClassifierBackend.SIGLIP:
                from .siglip import SiglipArchitecture

                return SiglipArchitecture(model_type)
