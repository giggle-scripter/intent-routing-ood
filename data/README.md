# CLINC150 data

The loader reads the `clinc/clinc_oos` dataset and its `plus` configuration from
[`configs/baseline.yaml`](../configs/baseline.yaml). [Hugging Face dataset card](https://huggingface.co/datasets/clinc/clinc_oos)

The loader preserves the original train, validation, and test splits, including their row order.
The downloaded `plus` configuration contains 150 known intents and the out-of-scope (OOS)
label `oos`, whose original ID is 42 in the inspected version.

| Split | Known | OOS | Total |
| --- | ---: | ---: | ---: |
| Train | 15,000 | 250 | 15,250 |
| Validation | 3,000 | 100 | 3,100 |
| Test | 4,500 | 1,000 | 5,500 |
| Total | 22,500 | 1,350 | 23,850 |

Train the main intent classifier on the known-intent training subset only. Keep OOS examples
available for OOD experiments and exclude them as a supervised training class. Use validation
for model, hyperparameter, and OOD threshold selection. Reserve the test split for final
evaluation. Fit any model-specific preprocessing on the appropriate training subset.

## DataFrame schema

| Column | Type | Meaning |
| --- | --- | --- |
| `text` | string | Original utterance |
| `label` | integer | Original Hugging Face label ID |
| `label_name` | string | Intent name from the source label metadata |
| `is_ood` | boolean | Whether the label is `oos` |

## Loading data

```python
from src.data import get_known_split, get_ood_split, load_clinc150, summarize_dataset

data = load_clinc150()
train_known = get_known_split(data, "train")
train_ood = get_ood_split(data, "train")
validation = data["splits"]["validation"]
summary = summarize_dataset(data)

X_train = train_known["text"]
y_train = train_known["label"]

metadata = data["metadata"]
y_train_contiguous = y_train.map(metadata["known_label_id_to_classifier_id"])
example_classifier_id = int(y_train_contiguous.iloc[0])
original_id = metadata["classifier_id_to_label_id"][example_classifier_id]
intent_name = metadata["label_id_to_name"][original_id]
```

The subset functions return copies. `metadata` includes both name/ID mappings, the OOS
label ID, the known intent names and IDs, and both classifier mappings. The classifier
mapping assigns IDs 0–149 in ascending order of original label ID after excluding OOS.
Use the contiguous IDs for models such as DistilBERT and map predictions back before
looking up intent names. The DataFrames retain the original IDs.

## Validation and cache

From the project root with the virtual environment active, run `python -m src.data`.
The report includes counts, source split fingerprints, exact-text duplicates and
cross-split overlaps, and a few training examples. The inspected version has no repeated
text within a split and shares three distinct utterances between train and validation and
two between train and test. The loader preserves those rows.

The observed split fingerprints with `datasets` 5.2.0 were `856c9083ff5cc7f9` (train),
`d6f7ca8e5307b664` (validation), and `57ba29a2c365a450` (test). Each load exposes its
available fingerprints in `data["fingerprints"]`.

The loader accesses this public dataset anonymously. Hugging Face downloads it on first
use and reuses its cache on later runs.
On Windows the default caches are `%USERPROFILE%\.cache\huggingface\datasets` for
prepared data and `%USERPROFILE%\.cache\huggingface\hub` for Hub files. Pass an
external directory to `load_clinc150(cache_dir=...)` to override the prepared data cache.
The default run generates no dataset files inside the repository.

Use `data/raw/` for any manually stored raw files and `data/processed/` for locally
generated files. Git ignores dataset files in both directories. The tracked `.gitkeep`
files preserve the empty directory structure.
