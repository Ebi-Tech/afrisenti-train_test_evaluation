# Hidden Train-Test Overlap in AfriSenti

This repository holds the code and data lists for the paper *Hidden Train-Test Overlap in the AfriSenti Benchmark* (under review).

We check how many development and test tweets in the [AfriSenti](https://github.com/afrisenti-semeval/afrisent-semeval-2023) sentiment benchmark already appear in its training data, for the 12 languages that have a training split. We also measure how much this overlap changes model scores.

## Main findings

- In Nigerian Pidgin and Twi, about one test tweet in five is a copy of a training tweet.
- In Yoruba, Hausa and Igbo, a plain duplicate check finds no test copies, yet 5.8% to 12.8% of test tweets are copies. They are hidden because only the test text of these languages was cleaned (lower case, no punctuation, mentions, hashtags or links).
- A word and character logistic regression scores 0.11 to 0.22 macro-F1 higher on seen than on unseen test tweets. The full test score overstates the unseen score by up to 0.038.

## Files

| File | What it contains |
|---|---|
| `afrisenti_seen_lists.csv` | One row per development and test tweet, with a flag saying whether it was seen in training |
| `hidden-train-test-overlap-in-afrisenti.ipynb` | The full analysis: data loading, overlap checks, split formats, scores, copy removal and figures |

## Using the seen lists

`afrisenti_seen_lists.csv` has these columns:

| Column | Meaning |
|---|---|
| `language` | AfriSenti language code (`yor`, `hau`, `pcm`, ...) |
| `split` | `dev` or `test` |
| `row` | Position of the tweet in the official file, counting from 0 and not counting the header line |
| `seen` | `True` if any of the six overlap checks links the tweet to a training tweet |
| `plain_exact` | `True` if a plain exact match on the raw text finds it |
| `found_only_after_alignment` | `True` if it is found only after cleaning all splits the same way |

The row numbers refer to the official files at commit `5aec3cfcf87b59f885e98641f72e52182776429d`. Read the files with `quoting=csv.QUOTE_NONE`, because many tweets contain quote marks and the default setting merges lines.

Example: score a model on unseen Yoruba test tweets only.

```python
import csv
import pandas as pd

url = ("https://raw.githubusercontent.com/afrisenti-semeval/afrisent-semeval-2023/"
       "5aec3cfcf87b59f885e98641f72e52182776429d/data/yor/test.tsv")
test = pd.read_csv(url, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)

lists = pd.read_csv("afrisenti_seen_lists.csv")
seen = lists.query("language == 'yor' and split == 'test'").sort_values("row")["seen"].to_numpy()

unseen_test = test[~seen]
print(len(unseen_test))  # 3938
```

We suggest reporting macro-F1 on unseen test tweets next to the full test score, not in place of it.

## Reproducing the results

The notebook runs on a CPU (we used Kaggle) with internet access to download the official AfriSenti files. A full run takes about 20 to 30 minutes. The notebook prints `ok` or `FAILED` checks after every step, ending with `all checks passed`.

## License

The seen lists and code in this repository are released under CC BY 4.0. The tweets themselves are not included. They belong to the AfriSenti release and follow its terms.
