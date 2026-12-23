# House price prediction (Ames, Iowa)

A small, complete machine-learning workflow: estimate the sale price of a house from
its description. Regression with scikit-learn, told step by step in
[`house_price_model.ipynb`](house_price_model.ipynb).

- **What it does:** learns from 2,344 past sales and predicts the price of a house it has not seen.
- **Who it helps:** anyone who wants a first price estimate, or a worked example of a regression project from raw data
  to a tested model.
- **Built with:** Python, scikit-learn, Pandas, Jupyter, Matplotlib.

## Results

How to read the tables:

| Term | Meaning |
|---|---|
| MAE | average miss in dollars; lower is better |
| RMSE | like MAE, but big misses count more; lower is better |
| R² | share of the price differences the model explains; 1 is perfect, 0 is no better than guessing the average |
| Median abs. % error | half of the estimates miss by less than this |
| Cross-validation | train on four fifths of the training houses, check on the last fifth, repeat five times |
| Ridge regression | a weighted sum of the features, kept simple on purpose |
| Gradient boosting | many small decision trees, each correcting the ones before it |

Cross-validation on the 2,344 training houses (5 folds, mean ± standard deviation):

| Model | MAE | RMSE | R² | Median abs. % error |
|---|---|---|---|---|
| Median of all sales | $55,722 ± 2,438 | $81,656 ± 1,769 | -0.066 ± 0.030 | 24.5 ± 1.5 |
| Neighbourhood median | $34,462 ± 1,219 | $52,429 ± 1,240 | 0.560 ± 0.022 | 13.7 ± 1.2 |
| Ridge regression | $13,995 ± 1,736 | $37,642 ± 21,679 | 0.711 ± 0.304 | 5.3 ± 0.3 |
| **Gradient boosting (chosen)** | $13,909 ± 934 | $25,413 ± 4,256 | 0.895 ± 0.033 | 5.4 ± 0.3 |

Final test on 586 held-out houses:

| Metric | Value | 95% bootstrap interval |
|---|---|---|
| MAE | $13,363 | $12,215 to $14,611 |
| RMSE | $20,120 | $17,620 to $22,706 |
| R² | 0.940 | 0.928 to 0.952 |
| Median absolute % error | 5.64% | 5.11% to 6.03% |

In plain words: the estimate misses the real price by about $13,400 on average, and
half of all estimates are within about 5.6% of it. This test set happens to contain no
house above 4,000 sq ft, so it says nothing about houses of that size.

**How the model was chosen.** The lower cross-validation MAE wins if the gap is more
than two standard errors; if the two are tied, the lower RMSE wins, because big misses
are what hurts with house prices. Ridge was as good as boosting on typical houses
(tied on MAE), but its error jumped in some folds, so boosting was chosen on RMSE.

![Predicted against actual price on the test set](reports/figures/predicted_vs_actual.png)

## Quick start

Python 3.12.

```bash
git clone https://github.com/nurlanbagishli10/task-2-first-ml-model.git
cd task-2-first-ml-model
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                # compare models, write models/ and reports/
python -m src.predict --example
python -m src.predict --csv data/example_houses.csv
pytest
jupyter notebook house_price_model.ipynb
```

A trained model is included, so `predict` works without training first. Training
(also repeated by one of the tests) takes a minute or two on an idle four-core
machine, and much longer on a busy one.

`predict` accepts any CSV that uses the column names of `data/ames.csv`. Missing
columns are filled with typical training values, and unknown categories or invalid
numbers are reported as warnings. A file with no known column is refused. Note the
difference: an **empty cell** in a column such as `Garage Type` means "no garage",
while a **column left out** means "not known".

## How it works

1. **Split** 80/20 with a fixed seed, before any statistic is computed.
2. **Drop** `Order`, `PID` and the row-number column: identifiers, not house properties.
3. **Clean** row by row, following the data dictionary: empty often means "the house
   has none" (garage, basement, alley, pool, fence, fireplace).
4. **Preprocess** inside one `Pipeline`: log of area columns, median or most-frequent
   imputation, ordered encoding for quality scales, one-hot encoding for categories,
   scaling.
5. **Model** `log(price)` through `TransformedTargetRegressor`; all metrics are in dollars.
6. **Choose** by cross-validation on the training part only, with light tuning.
7. **Evaluate** on the test set, with bootstrap intervals, error by price band,
   permutation importance and the worst five predictions.

**Very large houses.** The dataset's author advises removing sales above 4,000 sq ft.
They are removed from training rows only (5 houses); validation folds and the test set
keep them. For the chosen model the effect is small: CV MAE $13,909 with the rule and
$13,874 without, CV RMSE $25,413 against $23,114 (a tree model that never saw such
sizes cannot price them), test MAE $13,363 against $13,880.

**Prediction interval.** `predict` also gives a range, `price / 1.18` to
`price × 1.18`, derived from cross-validation errors. It aims at 90% and covered 91%
of test houses, but less for the cheapest (81%) and most expensive (77%) ones.

## Limitations

- One town, sales from 2006 to 2010, including the financial crisis. It cannot price
  a house today or anywhere else.
- Weak on rare houses. All five worst test misses are expensive houses priced too low
  (the largest: $491k for a $625k sale). The trees cannot extrapolate; `predict` warns
  above 4,000 sq ft.
- Above $350k (30 test houses) the median estimate is 6% too low; below $125k it is
  4% too high.
- `Sale Condition` and `Sale Type` are only known around the sale.
- One random split, and the settings were picked on the same folds that score them.
- The train/test split was redrawn after the design was fixed, and some of the new
  test houses had been in the earlier training part.

## Structure

```
house_price_model.ipynb   the workflow as a narrative, with outputs
src/data.py               loading and the train/test split
src/features.py           cleaning rules and the preprocessing pipeline
src/evaluate.py           metrics, cross-validation, intervals, importance
src/train.py              compare, choose, test, save
src/predict.py            input checks and prediction
src/plots.py              charts
data/                     ames.csv and three invented example houses
models/model.joblib       trained model
reports/                  metrics.json, tables, figures
tests/                    leakage guard, input handling, reproducibility
```

Load `models/model.joblib` only from a source you trust: joblib files can run code.

## Data and licence

Ames Housing: Dean De Cock, "Ames, Iowa: Alternative to the Boston Housing Data as an
End of Semester Regression Project", *Journal of Statistics Education* 19(3), 2011.
2,930 sales, published for educational use. This copy is `data/housing.csv` from
[github.com/wblakecannon/ames](https://github.com/wblakecannon/ames); it is also on
Kaggle as `prevek18/ames-housing-dataset`.

The code is under the MIT licence (see `LICENSE`). The licence does not cover the data.
