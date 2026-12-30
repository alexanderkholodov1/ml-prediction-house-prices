# Predicting house prices in Quito's eastern valleys

*Final project of the Machine Learning course, Universidad San Francisco de Quito (USFQ), Ecuador. Fall semester 2026 (2026–2027, first
semester).*

End-to-end machine learning project. Based on an original dataset of real-estate listings, it estimates the asking price of homes in
the valleys of Quito, Ecuador, with a prediction interval for each estimate.

The methodology covers data treatment, exploratory analysis, feature extraction from text, validation against data leakage,
hyperparameter optimization and a final evaluation on unseen homes. Every decision came from a documented experiment: variables, data
sources and models, from linear regression to neural networks and ensembles, were tested against a control, and the final model was
chosen with statistical tests.

XGBoost gave the best balance between accuracy and simplicity. The conclusions were audited and the limits of the model documented. The
results suggest that better data would improve it more than a more complex model. The pipeline runs on a synthetic dataset, with
automated tests, and an interactive visual guide explains it step by step.

[![First screen of the visual guide](docs/figures/guide.png)](https://alexanderkholodov1.github.io/ml-prediction-house-prices/docs/guide/)

**[Open the visual guide](https://alexanderkholodov1.github.io/ml-prediction-house-prices/docs/guide/)**: the whole project, step by step, in the browser.

## Skills

| Area | Techniques |
|---|---|
| **Data** | Collection, cleaning, exploratory analysis, t-SNE, feature extraction from Spanish text |
| **Modeling** | scikit-learn pipelines, custom transformers, feature selection, gradient boosting, neural networks in PyTorch, ensembles |
| **Optimization** | Bayesian search with Optuna |
| **Evaluation** | Grouped, repeated and nested cross-validation, paired statistical tests, learning curves, conformal intervals |
| **Interpretation** | Permutation importance, ablation, spatial analysis of the errors |
| **Engineering** | Automated tests, continuous integration, pinned versions, synthetic data |

## How it was done

### 1. Data
**Criterion: one row per home, and no correction guided by its price.** Raw listings are repetitive, incomplete and sometimes wrong. The
[cleaning](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/notebooks/01_cleaning.ipynb) turns them into a consistent dataset, a picture of the market at the end of 2026, and
[text rules](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/description.py) recover from the descriptions what the portal does not publish as a field.

### 2. Exploration
**Criterion: every finding ends in a modeling decision.** Prices are very skewed, so the model learns their logarithm. Size dominates the
price, location is often missing, and similar homes can ask very different prices.

### 3. Validation
**Criterion: the model never sees the answer, not even indirectly.** Units of the same project stay on the same side of each partition, and
everything that learns from the data is fitted inside a [single pipeline](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/model.py). This includes the
[price of the neighboring homes](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/neighbors.py), a custom step that excludes the home being predicted.

### 4. Experiments
**Criterion: a change has to earn its complexity.** Each experiment compares one idea with a control on the same partitions, and is
adopted only if it lowers the error by a margin fixed beforehand. Features from the descriptions stayed. Other portals, municipal land
values and distances from OpenStreetMap did not. The [experiment log](docs/experiments.md) keeps the failures too.

### 5. Models
**Criterion: compare families, not only versions of one algorithm.**

| Family | Models | Finding | Error |
|---|---|---|---|
| **Linear** | Ridge; Ridge with degree-2 terms | Close to the best with good variables | 18.8 %; 20.4 % |
| **Neighbors** | KNN | The weakest | 28.5 % |
| **Kernels** | SVR; Gaussian process | Competitive, not better than the trees | 19.8 %; 18.4 % |
| **Bagging** | Random Forest; Extra Trees | Solid; Random Forest became the rival to beat | 18.4 %; 18.6 % |
| **Boosting** | **XGBoost**; LightGBM; CatBoost; HistGradientBoosting | The best family, with almost the same mistakes in all | **17.3 %**; 17.4 %; 17.6 %; 17.7 % |
| **Neural networks** | PyTorch; scikit-learn | Regularization matters with little data | 18.0 %; 21.1 % |
| **Combinations** | Averages; stacking; error correction | A gain too small for their complexity | 17.0 % at best |

*Mean percentage error in the first exploration, before tuning; the combinations use tuned models.*

### 6. Selection
**Criterion: a difference counts only if it is not chance.** The main candidates were tuned with Optuna. XGBoost and Random Forest then
met on the same partitions, with the Wilcoxon test and the correction of Nadeau and Bengio, which accounts for the data that partitions
share. XGBoost won in 92 of the 100 partitions (17.5 % against 18.7 %).

![Validation error of XGBoost and Random Forest](docs/figures/comparison.png)

### 7. Evaluation
**Criterion: the test set confirms, it does not decide.** The model was fixed before opening it and did not change afterwards. On 313
unseen homes the mean error is 20.3 %, against 51.4 % for always answering the median price.

![Predicted against real price of the test homes, and distribution of the errors](docs/figures/predicted_vs_real.png)

### 8. Audit
**Criterion: doubt the results before publishing them.** Several experiments were repeated after finding an error in how homes were matched,
and some conclusions changed. Stronger baselines and a nested cross-validation then put the model to the test: its advantage over the best
linear model is real but small, 1.0 point, and two of its parts, the neighbors and the feature filter, turned out to be dispensable.

## Conclusions

- **The data matters as much as the algorithm.** Better data, better variables and a better model each contributed a similar improvement.
- **Simple models set the standard.** A linear model is as accurate as XGBoost for the typical home; the advantage is in the unusual ones.
- **The limit is probably the information.** Homes that look the same in a listing differ by a median of about 23 % in price: finishes,
  condition and view are rarely published.

## Limits

The model estimates asking prices, not closing prices, for one portal and the end of 2026. It places a home in a price range and does not
replace an appraisal. Its intervals are too narrow for the most expensive homes, and the test error is higher than validation
suggested. The [model card](docs/model_card.md) explains why.

## Documentation

| | |
|---|---|
| [Report](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/notebooks/02_report.ipynb) | The whole project, with code, figures and references |
| [Experiment log](docs/experiments.md) | Every experiment, its result and the decision |
| [Model card](docs/model_card.md) | Use, performance and limits of the model |
| [Data collection](docs/data_collection.md) | How the listings were obtained, and why they are not published |
| [Data dictionary](docs/data_dictionary.md) | Every column |

## Run it

The listings are private, so the repository includes a **synthetic sample** of 650 invented homes. The code is the same; the figures
come out different.

```bash
git clone https://github.com/alexanderkholodov1/ml-prediction-house-prices.git
cd ml-prediction-house-prices
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.lock   # the exact versions; requirements.txt for the newest that work

python -m pytest                   # tests
python examples/price_a_home.py    # prices one home, with its 80 % interval (--help for the options)
jupyter lab notebooks              # 01_cleaning, then 02_report
```

The experiments are scripts, one per question, and write to `outputs/`:

```bash
pip install -r requirements-experiments.txt
python experiments/e26_final_config.py
python experiments/e21_models.py quick       # E21 and E25 have a short version
```

E20, E24, E27, E29 and E30 need data that is not published. They stop with a message that says so; their results are in
[`results/`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/tree/main/results).

```
data/                 the synthetic sample and the script that generates it
src/                  cleaning, reading of descriptions, matching of homes, neighbors, model, evaluation
notebooks/            01_cleaning and 02_report
experiments/          e20 to e32, one script per question
results/              published results of the experiments and of the report
examples/             price one home with the final model
tests/                rules of the data and of the code, and figures that must match the results
docs/                 experiment log, model card, data dictionary, data collection, visual guide
guide/                sources of the visual guide: `python guide/build.py` builds it
```

## Authors

- **Alexander Kholodov** · [LinkedIn](https://www.linkedin.com/in/alexanderkholodov1) · [GitHub](https://github.com/alexanderkholodov1)
- **Paula Caicedo** · [LinkedIn](https://www.linkedin.com/in/paula-caicedo-b77b37252) · [GitHub](https://github.com/Paula-C3)
- **Vaishali Desai** · [LinkedIn](https://www.linkedin.com/in/vaishali-desai-006464285/) · [GitHub](https://github.com/vaishalidesai1)

AI assistants (Claude) helped to write part of the code and the text; the decisions and the responsibility for the result are the authors'.

[MIT license](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/LICENSE).
