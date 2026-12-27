# siglip

## Overview

Classifiers of SigLIP and SigLIP 2 (`ClassifierBackend.SIGLIP`), scoring every class with a sigmoid of its own. The checkpoint decides which one `ClassifierSettings.build()` returns.

## Components

| Component | Description |
| --------- | ----------- |
| [family.py](./family.py) | `SiglipFamilyClassifier`, the shared base. |
| [fixed_resolution.py](./fixed_resolution.py) | `SiglipClassifier`, of SigLIP and fixed-resolution SigLIP 2. |
| [naflex.py](./naflex.py) | `Siglip2NaFlexClassifier`, of SigLIP 2 NaFlex, whose images keep their aspect ratio. |
