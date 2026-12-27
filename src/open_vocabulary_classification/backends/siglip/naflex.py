from typing import ClassVar

from .family import SiglipFamilyClassifier


class Siglip2NaFlexClassifier(SiglipFamilyClassifier):
    """
    SigLIP 2 NaFlex classifier (``model_type`` ``siglip2``).

    Each image is resized to the patch grid closest to its own aspect ratio within the patch budget of the processor,
    and shorter grids are padded within a mini-batch.
    """

    IS_ASPECT_RATIO_KEPT: ClassVar[bool] = True
