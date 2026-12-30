# Data collection

## Source
Listings of houses and apartments for sale in Cumbayá, Tumbaco and Puembo (Quito, Ecuador), from three real-estate portals, called
**A, B and C** in this project. The final model uses portal A only: adding the others did not improve it (experiment E24).

| Period | Collected |
|---|---|
| November 2026 | Search results and listing pages of the three portals. B and C blocked their listing pages |
| December 2026 | Portal A: remaining listings of the largest searches, full descriptions and locations |

## Method
- Only paths allowed by `robots.txt`, with one request at a time and a pause of 5 seconds.
- No login, no CAPTCHA solving and no proxies. After the first collection, the portals that blocked it were not visited again.
- No names, phone numbers or emails as fields. Phone numbers and emails were filtered out of the descriptions.

## Availability
The terms of use of portals A and C restrict automated collection or reuse of their content. For that reason, neither the listings
nor the collection program are published. The repository contains:

- **the results** ([`results/`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/tree/main/results)), as totals and averages, and charts. In some charts each point is one real home, with no
  location and no identifier;
- **the code**, from the raw tables to the final evaluation;
- **a synthetic sample** with the same structure ([`data/make_sample.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/data/make_sample.py)). Its homes are invented, drawn from
  rounded summary figures and not from altered listings.

The published figures come from the private dataset, so the sample gives different ones.

## Public data
Experiments E29 and E30 also use the land values by zone of the Municipality of Quito
(2026–2027) and [OpenStreetMap](https://www.openstreetmap.org/copyright) (© OpenStreetMap contributors, ODbL license), which are not
included either.
