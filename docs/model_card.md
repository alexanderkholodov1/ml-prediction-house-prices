# Model card

## Model
An XGBoost regressor that predicts the logarithm of the **asking price** of a house or an apartment, inside one scikit-learn
pipeline ([`src/model.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/model.py)): price per m² of the 10 nearest neighbors on the map, imputation and one-hot encoding,
a filter that keeps 70 % of the columns, and 1 000 trees of depth 5 with absolute-error loss. Built by Alexander Kholodov, Paula
Caicedo and Vaishali Desai for the Machine Learning course at Universidad San Francisco de Quito (USFQ), in the fall semester of 2026.

## Intended use
- To place the asking price of a home for sale in **Cumbayá, Tumbaco or Puembo** (Quito, Ecuador) in a range, and to see whether a
  listing asks for more or less than similar ones.
- To show, step by step, a regression project with protection against information leakage.

## Uses it is not for
- **Not an appraisal.** It learned what advertisers ask, not what buyers pay.
- Not for other areas of Quito, rentals, land or commercial property.
- Not for prices after 2026: the data are a snapshot of the market at the end of that year.
- Not for decisions about a person, such as credit or insurance.

## Inputs
Sector, type, total and covered area, bedrooms, bathrooms, parking spaces, age, whether it is a unit of a new development, 14
features mentioned in the description, and latitude and longitude (only to find the neighbors). All are listed in the
[data dictionary](data_dictionary.md). Missing values are accepted.

## Data
1 722 homes from one real-estate portal, one row per property: 1 409 for training and 313 for testing, separated by project. The
data are not published ([why](data_collection.md)); the repository brings an invented sample with the same structure.

## Performance

| On the 313 test homes | Value |
|---|---|
| Mean absolute percentage error (MAPE) | 20.3 % (95 % interval 18 to 23 %) |
| Median error | below 17 % |
| Mean absolute error | USD 96 518 |
| R² | 0.78 |
| 80 % prediction interval contains the real price | 75 % of the homes |

**Why the test error is higher than in validation.** The error on the test set (20.3 %) is above the one estimated in validation (17.5 %,
grouped 10 × 10 cross-validation). The test set has more houses and more expensive homes, which explains less than a third of the difference. Variables and parameters were chosen with the same homes that measure the validation error: a nested cross-validation puts
that optimism at about 0.5 points (95 % interval from −0.1 to 1.1, so it may also be none). The rest may be chance.

**How independent the test set is.** The model, its variables and its parameters were fixed before it was opened. It was read again
afterwards, to describe the errors and to report a second model, and nothing was changed. Some cleaning rules came from the errors of an
earlier version, whose test set shares 50 homes with the current one.

**Version.** Each version of XGBoost builds slightly different trees: with 3.5.0 the test error of the same model is 20.2 % instead of the
20.3 % of 3.4.1, which `requirements.lock` pins.

## What it leans on
![Increase of the error when the values of each variable are shuffled](figures/importance.png)

*Shuffling a variable asks how much the trained model leans on it, not how much the error would rise without it: trained again without the
covered area, the error rises by 2.9 points.*

## Where it fails
- **Expensive homes.** The interval contains the price of only 57 % of the test homes with the highest predicted price.
- **Segments with few homes**, such as apartments in Puembo (16 in training).
- **What listings do not say:** finishes, condition, view. Homes with the same sector, type, bedrooms, bathrooms and area ask
  prices that differ by a median of about 23 %.
- **Homes without coordinates** (21 % of training) have no neighbors' price. In large projects, some training homes are left with
  few or no neighbors, with no measurable effect on the error.
- The description is read with rules written for how listings in Quito are written, in Spanish.

## Risks
- The neighbors' price per m² uses asking prices of other homes: if a whole area asks too much, the model repeats it.
- The model is trained on the listings of one portal, mostly published by agencies and developers.
- The mean relative error rewards predicting low: multiplying every prediction by 0.96 would lower it by 0.5 points without the model
  knowing anything new. The point estimate should be read with its interval.
