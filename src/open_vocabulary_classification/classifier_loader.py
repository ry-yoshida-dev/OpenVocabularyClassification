from image_encoding import EncoderLoader
from model_downloader import ModelDownloader

from .classifier import OpenVocabularyClassifier
from .settings import ClassifierSettings


class ClassifierLoader:
    """
    Loads the classifier of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: ClassifierSettings, model_downloader: ModelDownloader | None = None) -> OpenVocabularyClassifier:
        """
        Load a classifier.

        Parameters
        ----------
        settings : ClassifierSettings
            Encoder, how it runs, and how classes are scored.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy, as ``image_encoding.EncoderLoader`` takes; None for its
            default.

        Returns
        -------
        OpenVocabularyClassifier
            Loaded classifier.

        Raises
        ------
        ValueError
            If the weights are of another model series, or an export was made with other encoder settings.
        FileNotFoundError
            If ``encoder.execution.runtime`` is ``ONNX`` or ``TRITON`` and ``encoder.weights.name`` is not an export
            directory.
        license_kit.UseRestrictionError
            If the licensing of the weights does not permit the use the downloader states.
        """
        return OpenVocabularyClassifier(settings, EncoderLoader.load(settings.encoder, model_downloader))
