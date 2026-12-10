# Rain tomorrow: Australian weather classification

A Random Forest that predicts whether it will rain tomorrow from daily weather observations in Australia (the `weatherAUS` dataset).

**Result on the held-out test set (28,439 rows): 85.4% accuracy. On the rain class itself: precision 0.76, recall 0.51, F1 0.61.**

That number needs context. Predicting "no rain" every single time scores 77.7% accuracy on the same split, so the model buys about 8 points of accuracy over the majority class, and it still misses roughly half of the days it rains.

| Class | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| No rain | 0.87 | 0.95 | 0.91 | 22,098 |
| Rain | 0.76 | 0.51 | 0.61 | 6,341 |

## What the notebook does

1. Drop rows with a missing target, remove duplicates.
2. Fill missing feature values with the most frequent value in each column.
3. Label-encode the text columns, scale the numeric ones.
4. 80/20 train/test split, then a `RandomForestClassifier` with 150 trees.
5. Report accuracy, a classification report and a confusion matrix.

## Known limitations

- Imputation and encoding are fitted on the whole dataset before the split, so test information reaches training and the score is optimistic.
- `Date` and `Location` are label-encoded, which gives both a numeric order they do not have.
- Accuracy alone hides the class imbalance. The rain-class F1 of 0.61 is the number that matters here.
- One split, no cross-validation, and no baseline in the original run.

## What I would do next

- Move imputation and encoding into a `Pipeline` fitted on the training fold only.
- One-hot encode `Location`, and turn `Date` into month and season features instead of encoding it.
- Report precision, recall and F1 against the majority-class baseline, and try gradient boosting for comparison.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn.

This was a learning project, and the limitations above are the part I learned the most from.
