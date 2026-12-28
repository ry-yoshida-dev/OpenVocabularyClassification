# config

## Overview

Ready-made YAML presets of every supported model, one folder per backend, named by source, model size and input resolution (e.g. `openai_vit_l14_336`, `v2_so400m_patch16_naflex`). Each preset's `classifier` section maps onto the fields of [`ClassifierSettings`](../settings.py) and uses letterboxed images; copy a preset into an application config to change it.

The weights are those ImageEncoding pins with their license, downloaded from the Hugging Face Hub on first use. MetaCLIP and MetaCLIP 2 (CC BY-NC 4.0) and Apple DFN (Apple Machine Learning Research Model License) are for non-commercial research only; `dfn2b_vit_l14` was published with its untrained temperature, so its softmax scores are flat while its ranking is unaffected.

## Components

| Component | Presets |
| --------- | ------- |
| [clip/](./clip) | OpenAI CLIP `openai_vit_b32`, `openai_vit_b16`, `openai_vit_l14`, `openai_vit_l14_336`; OpenCLIP LAION-2B `laion_vit_b32`, `laion_vit_h14`, `laion_vit_bigg14`; MetaCLIP `metaclip_vit_b16`, `metaclip_vit_l14`, `metaclip_vit_h14`; MetaCLIP 2 `metaclip2_vit_h14_quickgelu`, `metaclip2_vit_h14_378`; Apple DFN `dfn2b_vit_l14`, `dfn2b_vit_l14_39b`, `dfn5b_vit_h14`, `dfn5b_vit_h14_378` |
| [siglip/](./siglip) | SigLIP `v1_base_patch16_224`, `v1_large_patch16_384`, `v1_so400m_patch14_384`; SigLIP 2 `v2_base_patch16_224`, `v2_large_patch16_384`, `v2_so400m_patch14_384`, `v2_giant_opt_patch16_384`; SigLIP 2 NaFlex `v2_base_patch16_naflex`, `v2_so400m_patch16_naflex` |

## Examples

```yaml
classifier:
  encoder:
    backend: clip
    weights:
      name: openai/clip-vit-base-patch16
      license: null
      revision: null
      is_pickle_allowed: true
    features:
      layers: []
      is_local_included: false
      is_layer_normalized: true
      is_patch_mean_embedded: false
    is_box_shown_whole: true
    execution:
      device: auto
      precision: float32
      batch_size: 32
      runtime: pytorch
      onnx_runtime:
        accelerator: auto
        tensorrt:
          is_fp16_enabled: false
          is_bf16_enabled: false
          engine_cache_directory: null
          timing_cache_directory: null
          max_workspace_bytes: null
          builder_optimization_level: 3
        cuda:
          memory_limit_bytes: null
          arena_extend_strategy: next_power_of_two
          convolution_algorithm_search: exhaustive
          is_tf32_enabled: true
        coreml:
          compute_units: all
          model_format: ml_program
          specialization_strategy: default
          is_low_precision_gpu_accumulation_allowed: false
          model_cache_directory: null
          fixed_batch_size: null
      triton_url: localhost:8000
      triton_protocol: http
  is_letterboxed: true
  text_templates:
    - "a photo of a {}."
    - "a blurry photo of a {}."
    - "a close-up photo of a {}."
  aggregation:
    steps:
      - {unit: template, timing: similarity, method: mean}
      - {unit: prompt, timing: similarity, method: max}
```

```python
settings = CLASSIFIER_PRESETS.load("clip/openai_vit_b16")
```
