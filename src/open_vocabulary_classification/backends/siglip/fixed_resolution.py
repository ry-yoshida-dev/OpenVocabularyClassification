from .family import SiglipFamilyClassifier


class SiglipClassifier(SiglipFamilyClassifier):
    """
    Fixed-resolution SigLIP and SigLIP 2 classifier (``model_type`` ``siglip``).

    Images are resized to the square input of the checkpoint without keeping their aspect ratio, so every image has
    the same patch grid.
    """
