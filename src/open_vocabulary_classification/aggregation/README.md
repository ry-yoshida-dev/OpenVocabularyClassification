# aggregation

## Overview

How the embeddings of a class, one per prompt and template, are merged into the candidates it is scored by: the `aggregation` of `ClassifierSettings`.

## Components

| Component | Description |
| --------- | ----------- |
| [prompt.py](./prompt.py) | `PromptAggregation`, the steps in the order they run. |
| [step.py](./step.py) | `AggregationStep`, the unit, timing and method of one step. |
| [unit.py](./unit.py) | `AggregationUnit`: `template`, `prompt` or `template_and_prompt`. |
| [timing.py](./timing.py) | `AggregationTiming`: `embedding` or `similarity`. |
| [method.py](./method.py) | `AggregationMethod`: `mean`, `max`, `median`, `min` or `logsumexp`. |

## Examples

```python
PromptAggregation()  # templates averaged at embedding, then the best prompt at similarity
PromptAggregation(
    (AggregationStep(AggregationUnit.TEMPLATE_AND_PROMPT, AggregationTiming.SIMILARITY, AggregationMethod.LOGSUMEXP),)
)
```
