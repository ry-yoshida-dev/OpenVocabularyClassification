# results

## Overview

What every classifier returns for one image: its class scores, with ranking, thresholds and plain records.

## Components

| Component | Description |
| --------- | ----------- |
| [per_image.py](./per_image.py) | `ClassificationResult`, the class scores of one image, with ranking, thresholds and records. |
| [classification.py](./classification.py) | `Classification`, one class, yielded by iterating a result. |
| [record.py](./record.py) | `ClassificationRecord`, the JSON-serializable form of a `Classification`. |

## Examples

```python
result = classifier.classify(image, Prompt.from_texts({"dog": ("dog", "puppy"), "cat": ("cat",)}))

print(result.top.class_name, result.top.score, result.top.matched_query, result.top.matched_template)
for classification in result.top_k(3):
    print(classification.class_name, classification.score)

present_labels = result.filter_by_score(0.5)
confident_labels = result.filter_by_logit(25.0)
result.score_of("dog")
json.dumps(result.to_records())
```
