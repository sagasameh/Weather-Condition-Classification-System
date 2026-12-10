# Rain tomorrow: Australian weather classification

A Random Forest that predicts whether it will rain tomorrow from daily weather observations in Australia (the `weatherAUS` dataset).

**Live demo: https://huggingface.co/spaces/sagasameh/will-it-rain-tomorrow** — enter today's conditions, get tomorrow's rain prediction with a probability. Runs on a free Hugging Face Space, so the first load after a quiet spell can take about a minute.

**Result on the held-out test set (28,439 rows): 85.4% accuracy. On the rain class itself: precision 0.76, recall 0.51, F1 0.61.**

That number needs context. Predicting "no rain" every single time scores 77.7% accuracy on the same split, so the model buys about 8 points of accuracy over the majority class, and it still misses roughly half of the days it rains.

| Class | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| No rain | 0.87 | 0.95 | 0.91 | 22,098 |
| Rain | 0.76 | 0.51 | 0.61 | 6,341 |

## The deployed version

The app is not the notebook run. It was retrained on the same dataset with two fixes:

- `RISK_MM`, the millimetres of rain in the next 24 hours, is dropped. It gives the answer away: `RISK_MM > 0` is what `RainTomorrow` records. A run of the notebook code on a copy of the data that still had that column scored 1.00 accuracy, which is how the leak was found.
- Imputation, encoding and scaling are fitted on the training split only, inside a pipeline, and `Date` is dropped as a near-unique identifier.

The retrained model scores 85.4% accuracy, precision 0.76 and recall 0.51 on the rain class, ROC AUC 0.88, against the 77.7% majority-class baseline. In other words the honest score is the same as the optimistic one; the difference is that it now comes from a pipeline the test set never touched.

## What the notebook does

1. Drop rows with a missing target, remove duplicates.
2. Fill missing feature values with the most frequent value in each column.
3. Label-encode the text columns, scale the numeric ones.
4. 80/20 train/test split, then a `RandomForestClassifier` with 150 trees.
5. Report accuracy, a classification report and a confusion matrix.

## Known limitations

- In the notebook, imputation and encoding are fitted on the whole dataset before the split, so test information reaches training and the score is optimistic. The deployed version fixes this.
- `Date` and `Location` are label-encoded, which gives both a numeric order they do not have.
- Accuracy alone hides the class imbalance. The rain-class F1 of 0.61 is the number that matters here.
- One split, no cross-validation, and no baseline in the original run.

## What I would do next

- One-hot encode `Location`, and turn `Date` into month and season features instead of encoding it.
- Report precision, recall and F1 against the majority-class baseline, and try gradient boosting for comparison.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Gradio.

This was a learning project, and the limitations above are the part I learned the most from.
