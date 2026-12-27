# scoring

## Overview

Reduces the logits of every prompt embedding of one image to class scores, by the aggregation steps and the score activation of the backend. Logits stored with their labels can be scored again with other aggregation steps without the prompt or the model.

## Components

| Component | Description |
| --------- | ----------- |
| [prepared_prompt.py](./prepared_prompt.py) | `PreparedPrompt`, the embeddings and logit aggregation of a prompt, reused for every image. |
| [logit_aggregation.py](./logit_aggregation.py) | `LogitAggregation`, which scores the classes of one image from the logits of its embeddings. |
| [logit_groups.py](./logit_groups.py) | `LogitGroups`, groups of a logit vector combined into one logit each. |
| [activation.py](./activation.py) | `ScoreActivation`: softmax over classes (CLIP) or independent sigmoids (SigLIP). |
| [class_scores.py](./class_scores.py) | `ClassScores`, the score, logit and matched embedding of every class. |

## Examples

```python
median = PromptAggregation(
    (AggregationStep(AggregationUnit.PROMPT, AggregationTiming.SIMILARITY, AggregationMethod.MEDIAN),)
)
LogitAggregation(result.layout.entries, median).score(result.embedding_logits, ScoreActivation.SOFTMAX).scores
```
