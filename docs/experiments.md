# Experiment log

Everything that was tried on the data and on the models, with its result and what was decided, including what did not work.
The project was made in the fall semester of 2026.
Each entry has an identifier: `D` for the data, `T` for the text of the descriptions, `C` for conflicts between sources and
`E` for models. Section 6.4 of the [report](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/notebooks/02_report.ipynb) summarizes this log.

All the figures come from the private dataset ([why it is not published](data_collection.md)). With the synthetic sample the
scripts run, but they give other numbers.

## How everything is measured

- **Main metric:** MAPE (mean absolute percentage error) of the price. Where a median is given, it is the median error.
- **Validation:** only the training set, with grouped cross-validation: 5 folds × 2 repetitions up to E21 and 10 × 10 from
  E22. The same home, or near-identical homes, never appear on both sides (`group_id`). All the attempts on one version of
  the dataset use the same partitions.
- **Rule to adopt a change:** it must lower the MAPE by at least 0.3 points against the control. It is a convention to avoid pieces
  that contribute little, not a test of significance: with 10 partitions, chance alone can move it more than that.
- **The test set of this version is not used to decide in any experiment.** The final model was fixed before
  opening it, and E30 read it again for information. Some cleaning rules come from the evaluation of the previous dataset,
  which shares 50 test homes with this one.
- **Selection bias:** the best of many attempts on the same partitions is optimistic. The number that counts is the one of the test
  set.

The results of E20 to E32 are in [`results/`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/tree/main/results), one JSON file per script.

## 1. Data

| ID | What | Result | Decision and reason |
|---|---|---|---|
| D1 | Collection of listings from three portals (A, B and C) | Two portals, B and C, later blocked the collection | Portal A became the main source. B and C were not visited again |
| D2 | First cleaning | 3 652 cards → 2 548 properties | Replaced: it had serious errors in areas and duplicates (D3) |
| D3 | Second cleaning: areas that had lost their decimal separator, duplicates across portals in two passes without chaining, near-identical houses grouped, "from" prices, partial ownership rights and land removed | 2 322 properties (1 869 training / 453 test), dataset `2026-12-06` | Used until D7. No rule corrects a value by looking at the price |
| D4 | Review of what else a page of portal A publishes | Full description (only ~200 characters had been kept), coordinates with their precision, features, number of photos, date | A third pass over the known pages (D5) |
| D5 | Third pass over ~1 970 pages of portal A | 1 968 pages: 1 840 with data, 127 listings withdrawn, 1 server error; no block | Basis of the new variables |
| D6 | Six searches showed only their first 150 listings | Ordered by lowest price, a route that `robots.txt` allows: 30 pages, 895 listings, 411 of them new | Added. Known bias: they are the cheapest of the largest searches |
| D7 | Cleaning of portal A only: D3 + new listings + third pass + description + conflicts. The previous test set is kept | **1 722 properties**: 1 409 training (Cumbayá 758, Tumbaco 471, Puembo 180; 783 houses, 626 apartments) and 313 test. Missing in training: land area 77 %, coordinates 21 % | **Adopted** after E20: dataset `2026-12-10` |
| D8 | Which coordinates to accept | The homes of a building share their point | Every coordinate that the portal marks as exact and falls inside the area is kept (1 905 of 1 966), also when several listings share it |
| D9 | Validity of the areas read from the text | A description can give an implausible area, such as 37.55 m² covered in a 3-bedroom house | The same rule applies to the portal and to the text: ≥ 20 m², ≥ 15 m² and ≤ 400 m² per bedroom, and no more than the total area. Otherwise the value is left empty |

## 2. Text of the descriptions

| ID | What | Result | Decision and reason |
|---|---|---|---|
| T1 | How advertisers write areas (1 771 descriptions) | The label goes before the number ("construction area: 360 m²") or after it, sometimes in a chain | Rules that look at both sides ([`src/description.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/description.py)) |
| T2 | First manual review: 40 random descriptions | 29 right, 11 with some error, of 4 kinds | Rules corrected; the 11 cases became automatic tests |
| T3 | Second manual review: another 40, not used to write the rules | Areas right in 37; built area right in 38. The failures are ambiguous texts | This is the accuracy that is reported |
| T4 | Built area of the text against the covered area of the portal (891 listings with both) | Within ±10 % in 78 % and within ±25 % in 88 %; median ratio 1.00 | The extraction is reliable |
| T5 | Coverage of the pages | Built area 58 %, land 24 %, parking spaces 60 %, age 20 %, monthly fee 14 % | The real contribution is the land area, which the portal does not publish in any field |
| T6 | Price in the text | Every amount of money is deleted before the text is used | Otherwise the target would leak into the variables |
| T7 | Keywords | Garden 56 %, gated community 56 %, barbecue 49 %, luxury 41 %, security 39 %, pool 38 % … renovated 3 %, wooden floor 2 % | Tested in E20 |

## 3. Conflicts between the portal and the description

| ID | What | Result | Decision and reason |
|---|---|---|---|
| C1 | Price of the portal against the one in the text (635 listings mention one) | 567 match; 22 differ by more than 10 %, about 12 of them real conflicts | With a single clear sale price in the text that differs by more than 10 %, the listing is **removed**: choosing one would be guessing the target. The rule is the same for all the listings, before separating the test set |
| C2 | Areas: 105 of 891 differ by more than 25 % | In 39 the text gives the total area (another definition); in 9 the portal is impossible; in 57 both are plausible | Impossible in the portal → the text wins. Both plausible → the portal stays and the conflict is flagged. **The price never decides which area is right** |
| C3 | Reading of the conflicts between two plausible areas | The text usually names a part of the home | The portal stays |
| C4 | Scope read in the description | "From" prices outside projects, and several homes sold together | Step 8e of the cleaning removes them |

## 4. Models on the first dataset (`2026-12-06`)

Seven variables, the same 10 partitions.

| ID | Attempt | MAPE | Median | Decision and reason |
|---|---|---|---|---|
| E0 | Predict the median | 54.4 % | 45.5 % | Reference |
| E1 | Random Forest (RF) | 22.8 % | 17.5 % | First control |
| E2 | Linear Ridge | 24.9 % | 18.5 % | Underfitting (E13) |
| E3 | RF with the areas separated by meaning | 22.9 % | 17.9 % | Does not pass the rule |
| E4 | RF with price per m² as the target | 23.0 % | 16.7 % | Does not pass the rule |
| E5 | Histogram gradient boosting (HGB) with absolute loss | **22.1 %** | 17.2 % | **Adopted**: the absolute loss is robust to atypical prices |
| E6 | One RF per property type | 22.7 % | 17.3 % | Does not pass the rule |
| E7 | RF + bedrooms, parking spaces, half bathrooms or condition | 22.8–22.9 % | ~17.9 % | Redundant with the areas |
| E8 | Average of RF and HGB | 22.2 % | 17.1 % | No better than HGB alone |
| E9 | HGB + 15 words of the title | 22.2 % | 17.1 % | The title has little information |
| E10 | HGB + zone read from the text (35 % of the homes) | 22.0 % | 17.1 % | Does not pass the rule |
| E11 | Ridge with degree-2 terms (α = 100) | 22.9 % | — | Corrects the underfitting of Ridge |
| E12 | Regularized RF and HGB | 22.7–24.3 % | — | The gap shrinks but validation does not improve |
| E13 | Bias and variance, training → validation | Ridge 24.3 → 24.9; RF 12.9 → 23.0; HGB 12.2 → 22.5 | — | Ridge has high bias. The error of the trees still falls with more data, about 1 point per 400 homes |
| E14 | Rough reference of the information: pairs of homes with the same columns | median price difference **24 %** | — | Similar homes ask quite different prices. It is a reference and not a limit: it leaves out location (section 10 of the report) |
| E15 | k nearest neighbors (best: k = 20) | 25.3 % | 19.9 % | Discarded: 3.2 points worse than HGB |
| E16 | Averages RF + HGB / HGB + KNN | 22.1 % / 22.7 % | — | Discarded: the errors of the models have correlations of 0.83 to 0.96 |
| E17 | 80 % prediction intervals: quantiles / conformal | coverage 57.6 % / **79.7 %** | — | Conformal adopted: the quantiles promise 80 % and cover 58 % |

E18 planned a formal comparison on this dataset, which E22 to E26 replaced. E19 repeated the control with partial data of
portal A (923 of 1 970 pages) and was provisional; E20 repeats it with the complete data.

## 5. Models on the final dataset (`2026-12-10`)

### E20 · Which dataset and which variables
[`e20_variables.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e20_variables.py). Same control (HGB, 7 variables) on both datasets, compared on the 1 227
homes they share: 20.0 % with D3 and **19.0 % with D7**, an improvement of 1.0 point (95 % interval by groups [0.2, 1.9]). Then, each
new group of variables on the control of D7 (18.82 %), with the corrected t of Nadeau and Bengio:

| Group | Change in MAPE | Partitions that improve | p | Decision |
|---|---|---|---|---|
| Keywords of the description | −0.67 | 9 of 10 | 0.15 | Adopted |
| Coordinates alone | −0.46 | 9 of 10 | 0.12 | Not adopted |
| Price per m² of the 10 nearest neighbors | −0.32 | 9 of 10 | 0.32 | Adopted |
| Bedrooms + parking spaces | −0.16 | 7 of 10 | 0.61 | Adopted |
| Areas of the description | −0.04 | 6 of 10 | 0.84 | Not adopted |
| Full text (TF-IDF + SVD) | +0.27 | 3 of 10 | 0.50 | Not adopted |
| Signals of the listing | +0.29 | 3 of 10 | 0.50 | Not adopted |
| **The three adopted, together** | **−1.14 (17.67 %)** | 10 of 10 | 0.03 | Final variables |

Homes are paired across datasets by their listings ([`src/matching.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/matching.py)). With 10 partitions no group is significant alone;
the three adopted together are. They were fixed with an initial measurement in which each one lowered the error by at least 0.3 points,
and the audit below measured them again: bedrooms and parking spaces do not reach that margin on their own, and coordinates do.

### E21 · Twelve families of models, plus the control
[`e21_models.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e21_models.py). Exploration, 5 × 2. MAPE by family:

| Family | MAPE | Family | MAPE |
|---|---|---|---|
| XGBoost | 17.34 % | Extra Trees | 18.58 % |
| LightGBM | 17.36 % | Ridge | 18.85 % |
| CatBoost | 17.59 % | SVR | 19.84 % |
| HGB (control) | 17.67 % | Ridge, degree 2 | 20.41 % |
| Neural network (PyTorch) | 18.00 % | Neural network (scikit-learn) | 21.09 % |
| Random Forest | 18.38 % | k nearest neighbors | 28.46 % |
| Gaussian process | 18.42 % | | |

Tuned with Optuna: XGBoost 17.15 %, LightGBM 17.15 %, CatBoost 17.26 %. Their average gives 17.05 %, stacking 17.33 %, and
correcting the error with a second model 17.06 % at best. No derived variable passes the rule. The errors of the three have
correlations of 0.96 to 0.98: averaging adds 0.1 points at most.

### E22 · Formal protocol, 10 × 10
[`e22_protocol.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e22_protocol.py)

| Model | MAPE | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|---|
| Median | 51.12 % | 212 299 | 423 965 | −0.11 |
| HGB (control) | 18.26 % | 84 632 | 205 644 | 0.736 |
| Random Forest | 18.75 % | 86 669 | 209 321 | 0.731 |
| **Tuned XGBoost** | **17.49 %** | **81 999** | **199 810** | **0.751** |
| Tuned LightGBM | 17.74 % | | | |
| Tuned CatBoost | 17.69 % | | | |
| Average of the three | 17.43 % | | | |

XGBoost cannot be told apart from the average of the three (+0.06 points, Nadeau–Bengio p = 0.61) and is a single model. RF
and HGB are worse than the best (p < 0.001 with Holm's correction). Ridge with degree-2 terms diverges in some partitions.

### E23 to E28 · Attempts to improve it

| ID | Attempt | Result | Decision and reason |
|---|---|---|---|
| E23 | Weights 1/√price in training ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e23_weights.py)) | XGBoost 17.49 → 17.22 (p = 0.12); LightGBM 17.74 → 17.38 (p = 0.13) | In XGBoost it does not pass the rule |
| E24 | Add the homes of portals B (598) and C (74) to the training data ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e24_other_sources.py)) | Portal A alone 17.49; + C 17.48 (Nadeau–Bengio p = 0.95); + B 17.89 (p = 0.08; Wilcoxon p < 0.001, worse); + both 17.85 (p = 0.17) | Training uses portal A only. The other rows lack most of the covered areas, coordinates, ages and descriptions |
| E25 | Optuna over the whole pipeline, with the share of variables as a hyperparameter ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e25_final_model.py)) | In 10 × 10: XGBoost 17.75, RF 18.70. The parameters of E21 in the same pipeline, 17.50 | The surface is flat, and the best of each search is somewhat overfitted to its partitions: the parameters of E21 stay |
| E26 | Share of variables kept by the filter, and formal comparison ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e26_final_config.py)) | 10 % 23.52 · 20 % 19.05 · 30 % 18.65 · 40 % 17.91 · 50 % 17.72 · 60 % 17.60 · **70 % 17.53** · 80 % 17.60 · 90 % 17.57 · 100 % 17.50 | **Final model: XGBoost with 70 % of the columns (32 of 47).** It beats RF (18.70 %) in 92 % of the partitions |
| E27 | Combine everything that helped a little ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e27_sophisticated_model.py)) | Best: XGBoost + LightGBM + CatBoost with weights and portal C, 17.15 % (−0.33, Nadeau–Bengio p = 0.09) | Passes the rule, but the corrected test does not confirm it, and it adds two models, weights and another source |
| E28 | Is location information missing? ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e28_location.py)) | Error by sector: Cumbayá 17.5 %, Tumbaco 17.5 %, Puembo 18.6 %. Moran's I of the errors 0.095 (p = 0.001). + neighborhood of the address 17.50; + coordinates 17.39 (p = 0.45); one model per sector 17.81 (worse) | The model does not average the sectors. A weak spatial correlation of the error remains |

E21 to E23 were repeated without the price per m² of the neighbors: tuned XGBoost 17.40 % (17.49 % with them), LightGBM
17.35 % (17.74 %). **The neighbors do not improve the model.** The final model keeps them because it was fixed before this
result was known. E31 confirms it on other partitions.

### E31 · Checks of the final model
[`e31_checks.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e31_checks.py). Done after everything was decided, to measure what the report claims. Training data only,
on 50 new partitions of the same homes (they do not remove the optimism of having chosen variables and parameters with them).

| | MAPE | Median error | Against the final model | p |
|---|---|---|---|---|
| Median price | 51.2 % | 40.1 % | +33.6 | < 0.001 |
| Price per m² of the sector and type × area | 25.8 % | 18.8 % | +8.2 | < 0.001 |
| Ridge, same variables | 19.0 % | 13.8 % | +1.4 | 0.02 |
| Random Forest | 18.7 % | 14.4 % | +1.1 | 0.006 |
| **Final model** | **17.6 %** | **14.0 %** | | |
| without the filter | 17.6 % | 13.9 % | −0.07 | 0.48 |
| without the neighbors | 17.8 % | 13.9 % | +0.20 | 0.49 |
| without bedrooms and parking spaces | 17.9 % | 14.3 % | +0.27 | 0.09 |
| without the keywords | 18.1 % | 13.9 % | +0.46 | 0.06 |
| without the total area | 18.8 % | 14.2 % | +1.2 | 0.01 |
| without the covered area | 20.5 % | 16.3 % | +2.9 | < 0.001 |
| without any area | 26.4 % | 20.7 % | +8.7 | < 0.001 |

- **The weights 1/√price mostly lower the predictions,** which the MAPE rewards. Against no weights they gain 0.31 points; when each version
  is multiplied by its best constant, 0.04 (p = 0.80).
- **Homes of one building sold separately** can be on both sides. Keeping them together changes the MAPE from 17.6 to 17.7 %.
- **The interval needs a different width for each price level.** With a single one, it contains the price of 87 % of the cheapest homes and
  of 68 % of the most expensive; with one per quartile of predicted price, 79 to 80 % in all four.
- **For a simpler version:** the filter and the neighbors can be removed without a measurable loss.

### E32 · A fairer linear model, and how optimistic validation is
[`e32_nested.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e32_nested.py). Done after everything was decided, to challenge two claims of the report. It
decides nothing: the final model does not change.

**Is a linear model really that far behind?** E31 compared with a Ridge regression without tuning, trained on squared error while the
final model is trained on absolute error. On the 50 partitions of E31:

| | MAPE | Median error | Against the final model | p |
|---|---|---|---|---|
| **Final model** | **17.6 %** | **14.0 %** | | |
| Ridge, same variables | 19.0 % | 13.8 % | +1.4 | 0.02 |
| Ridge, tuned | 19.0 % | 13.9 % | +1.4 | 0.02 |
| Ridge, tuned, curves and interactions | 19.4 % | 14.6 % | +1.8 | 0.006 |
| Linear model of the median | 18.6 % | 13.9 % | **+1.0** | 0.04 |
| Linear model of the median, curves and interactions | 19.1 % | 14.2 % | +1.5 | 0.06 |

The best linear model is 1.0 point of mean error behind XGBoost, and about the same in the typical home.

**How optimistic is the validation?** Variables, hyperparameters and filter were chosen on the homes that measure the error. A nested
cross-validation chooses all of them again inside each training part (30 Optuna trials on 5 inner folds) and measures on homes that
chose nothing: **18.1 %**, against 17.6 % for the final model on the same 20 outer folds. The difference, 0.5 points, has a 95 %
interval from −0.1 to 1.1 (p = 0.08): validation is probably a little optimistic. The inner search chose the absolute-error loss in 17
of the 20 folds, the keywords in 17, the neighbors in 14, and bedrooms and parking spaces in 8.

**Homes with few neighbors.** To leave its own project out, a training home looks among its 18 nearest and keeps 10.
In large projects fewer remain: of the 1 111 located homes, 99 get fewer than 10 neighbors and 65 get none. Looking further changes
the MAPE by −0.05 points (p = 0.68), so the model keeps the simpler search.

### Evaluation on the test set
XGBoost of E26, trained with the 1 409 training homes and evaluated on the 313 test homes:

| | MAPE | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|---|
| Median | 51.42 % | 242 788 | 408 510 | −0.216 |
| **XGBoost** | **20.29 %** | **96 518** | **174 043** | **0.779** |

The 80 % interval contains the real price in 75 % of the homes. Validation had estimated 17.5 %: the test set comes out 2.8
points worse. It has more expensive homes (34 % of them are in the most expensive quarter of the training prices, where 25 % was
expected) and more houses, but that explains less than a third of the difference (section 9 of the report). The rest may be chance or
some optimism of the validation. Nothing in the model was changed after this.

### Audit
Before publishing, the conclusions were checked again. E20, E24, E27, E29 and the validation of E30 were repeated after correcting how the
same home is recognized across datasets: by its listings and features. The internal number used before is assigned again in each version and
does not identify a home. 162 of the 672 homes of portals B and C look like
one of the training set of portal A, and are left out when that home is predicted.

| | Before | After |
|---|---|---|
| Better dataset (E20) | −2.6 | −1.0 |
| Homes of portal C (E24) | −0.10 | −0.01 |
| Sophisticated model, 10 × 10 (E30) | −0.39 | −0.32 |
| Sophisticated model, holdout (E29) | −1.78 | −1.56 |

*Change in MAPE, in points.* The effects are smaller, and the decisions and the final model are the same.

### E29 and E30 · A more sophisticated model
E29 ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e29_sophisticated.py)) adds municipal land values, distances to places of OpenStreetMap, weights,
LightGBM and the homes of portal C, and drops the neighbors. It was decided on 80 % of the training data and evaluated on a holdout of
282 homes: MAPE 17.11 % against 18.67 % of the final model (difference −1.56, 95 % interval [−3.08, +0.12]), but with a
higher RMSE.

E30 ([script](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/experiments/e30_sophisticated_final.py)) measures it, already frozen, with the protocol of E22, and then on
the test set for information only: the final model was already fixed.

| | | MAPE | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|---|---|
| 10 × 10 | Final model | 17.53 % | 82 007 | 200 195 | 0.750 |
| | Sophisticated | 17.20 % | 87 129 | 221 728 | 0.703 |
| Test | Final model | 20.22 % | 96 077 | 173 535 | 0.780 |
| | Sophisticated | 20.09 % | 101 515 | 191 399 | 0.733 |

**It is not better.** It exchanges errors: slightly less in percentage, more in dollars, because the weights sacrifice the
expensive homes. On the test set the difference in MAPE is −0.13 points, with an interval of [−1.21, +0.97]. The advantage of
the holdout was largely noise. The test row of the sophisticated
model is prior to the audit, so its training may include homes of portal C similar to those of the test set, which would favor it. The final model gives
20.22 % here and 20.29 % in the report, which writes its parameters rounded.
