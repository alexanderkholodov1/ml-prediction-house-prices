# Data dictionary

One row is **one property**: a home published several times is a single row. `notebooks/01_cleaning.ipynb` writes two files with
the same columns, `train_2026-12-10.csv` and `test_2026-12-10.csv`. The private dataset has 1 409 and 313 rows; the synthetic
sample, 514 and 136.

- **Missing:** share of `NaN` in the private training set.
- **Model:** `yes` if the final model receives the column; `neighbors` if it is only used to find the nearest homes.
- **A missing value is `NaN`, never 0.** A listing that does not say how many parking spaces it has is not a home without parking.
- Prices are in USD and areas in m². Lists are separated by `|`.

## Target

| Column | Type | Unit | Missing | Model | Definition |
|---|---|---|---|---|---|
| `price_usd` | number | USD |  |  | **Asking price** of the listing that represents the property. It is not a closing price or an appraisal. |

## Data of the portal

| Column | Type | Unit | Missing | Model | Definition |
|---|---|---|---|---|---|
| `sector` | category |  |  | yes | `cumbaya`, `tumbaco` or `puembo`, according to the location label of the listing. |
| `property_type` | category |  |  | yes | `house` or `apartment`. |
| `area_m2` | number | m² | < 1 % | yes | Total published area. In houses it usually includes the land. |
| `area_covered_m2` | number | m² | 4 % | yes | Published built area; if it is missing or impossible, the one in the description. |
| `area_land_m2` | number | m² | 77 % |  | Land area according to the description. The portal does not publish it in any field. |
| `bedrooms` | number |  |  | yes | Bedrooms. |
| `bathrooms` | number |  | < 1 % | yes | Full bathrooms. |
| `half_bathrooms` | number |  | 12 % |  | Half bathrooms. |
| `parking_spaces` | number |  | < 1 % | yes | Parking spaces. |
| `age_years` | number | years | < 1 % | yes | Published age. "Brand new" and "under construction" are 0, and `condition` keeps the difference. |
| `condition` | category |  | < 1 % |  | `used`, `brand_new` or `under_construction`. |
| `n_floors` | number |  | 86 % |  | Floors of the home, according to the description. |
| `latitude` | number | degrees | 21 % | neighbors | Only if the portal marks it as exact and it falls inside the three sectors. |
| `longitude` | number | degrees | 21 % | neighbors | Same rule as `latitude`. |
| `is_project_unit` | boolean |  |  | yes | The home is a unit of a project: price and features of the unit, location of the project. |

## Read from the description, and signals of the listing

| Column | Type | Unit | Missing | Model | Definition |
|---|---|---|---|---|---|
| `area_garden_m2` | number | m² | 77 % |  | Area of the garden or yard. |
| `hoa_fee_usd` | number | USD/month | 86 % |  | Monthly fee of the building or gated community. It is not the price. |
| `desc_length` | number | characters | 5 % |  | Length of the normalized description. |
| `n_photos` | number |  | 6 % |  | Photos in the listing. |
| `n_features` | number |  | 5 % |  | Features ticked in the list of the portal. |
| `days_listed` | number | days | 5 % |  | Days since the listing was published. |
| `clean_description` | text |  | 5 % |  | Description without amounts of money or contact data. Only used to test TF-IDF (E20). |
| `desc_pool` | 0/1 |  | 5 % | yes | Pool. |
| `desc_garden` | 0/1 |  | 5 % | yes | Garden. |
| `desc_bbq` | 0/1 |  | 5 % | yes | Barbecue area. |
| `desc_view` | 0/1 |  | 5 % | yes | A view, with a qualifier (panoramic, spectacular, toward …). |
| `desc_gated` | 0/1 |  | 5 % | yes | Gated community or condominium. |
| `desc_security` | 0/1 |  | 5 % | yes | Security guard, 24-hour or private security. |
| `desc_gym` | 0/1 |  | 5 % | yes | Gym. |
| `desc_terrace` | 0/1 |  | 5 % | yes | Terrace. |
| `desc_study` | 0/1 |  | 5 % | yes | Study or home office. |
| `desc_fireplace` | 0/1 |  | 5 % | yes | Fireplace. |
| `desc_spa` | 0/1 |  | 5 % | yes | Hot tub, sauna or steam bath. |
| `desc_service_room` | 0/1 |  | 5 % | yes | Service room. |
| `desc_stone_finish` | 0/1 |  | 5 % | yes | Porcelain tile, marble, granite or quartz. |
| `desc_wood_floor` | 0/1 |  | 5 % |  | Wooden floor. |
| `desc_luxury` | 0/1 |  | 5 % | yes | Luxury, exclusive, high-end or first-class finishes. |
| `desc_renovated` | 0/1 |  | 5 % |  | Renovated. |
| `desc_needs_renovation` | 0/1 |  | 5 % |  | To be renovated. |

## Traceability (never predictors)

| Column | Type | Unit | Missing | Model | Definition |
|---|---|---|---|---|---|
| `property_id` | text |  |  |  | Identifier of the property, assigned when duplicates are merged. |
| `group_id` | text |  |  | neighbors | Project of the unit, or group of near duplicates. Its homes always stay on the same side of any split. It is a running number, assigned again in each version of the dataset: across versions, homes are matched by `listing_ids`. |
| `source` | text |  |  |  | Portal. Always `portal_a`. |
| `n_listings` | number |  |  |  | Listings merged into the property. |
| `listing_ids` | text |  |  |  | Identifiers of those listings, separated by `\|`. |
| `extraction_date` | date |  |  |  | Day on which the listing was collected. |
| `price_min_usd` | number | USD |  |  | Lowest price among the merged listings. **Derived from the price.** |
| `price_max_usd` | number | USD |  |  | Highest price among the merged listings. **Derived from the price.** |
| `parking_source` | text |  | < 1 % |  | Where `parking_spaces` comes from: `structured`, `card`, `text` or `description`. |
| `mentions_parking` | boolean |  |  |  | Some listing mentions parking, with or without a number. |
| `age_source` | text |  | < 1 % |  | `years` (published), `label` ("brand new", "under construction") or `description`. |
| `conflicts` | text |  | 90 % |  | Variables in which the merged listings do not agree. |
| `listing_conflicts` | text |  | 100 % |  | Differences between the card and the page of one listing. |
| `plausibility_flags` | text |  | > 99 % |  | Contradictions inside the row, such as 2 bedrooms and 22 bathrooms. Flagged, not corrected. |
| `area_correction` | text |  | 99 % |  | Areas corrected or removed, as `column:before->after`. |
| `has_third_pass` | boolean |  |  |  | There is a full description and location for the property. |
| `filled_from_description` | text |  | 16 % |  | Missing values that were filled in from the third pass. |
| `description_area_conflict` | boolean |  |  |  | The covered areas of the portal and of the text are both plausible but different. The one of the portal stays. |
| `price_from_description` | boolean |  |  |  | The price was rescued from the description. |

## Raw tables

`data/sample/raw/portal_a/` holds the tables that the cleaning reads, one per visit to the portal. Columns named like the ones
above mean the same there. The others:

| Column | Table | Definition |
|---|---|---|
| `listing_id` | cards, details, third pass | Number of the listing. |
| `scrape_date` | cards | Day the search result was read. |
| `is_project` | cards | The listing is a new development with several units. |
| `area_total_m2` | cards, details, units | Total published area; it becomes `area_m2`. |
| `location_label` | cards | Location as the listing writes it; `sector` comes from it. |
| `title` | cards | Title of the listing. |
| `fetched_at` | details, third pass | Moment the page was read. |
| `age_label` | details, units | Age as published: years, or a text such as brand new or under construction. |
| `street_address` | third pass | Address as published. |
| `location_is_exact` | third pass | The advertiser marked the map point as exact. |
| `published_at` | third pass | Day the listing was published. |
| `project_listing_id` | units | Listing of the development that the unit belongs to. |
| `unit_id` | units | Number of the unit. |
| `unit_type` | units | Kind of unit: apartment, house, office, commercial premises and so on. |

## Computed inside the pipeline

`neighbors_price_m2` is not in the files. [`src/neighbors.py`](https://github.com/alexanderkholodov1/ml-prediction-house-prices/blob/main/src/neighbors.py) computes it in each fold, only with the
training homes of that fold: the median of log(price / covered area) of the 10 nearest homes, without the home itself or its group. It is empty if the
home has no coordinates.

## Which homes are in scope

Houses and apartments for sale in three parishes east of Quito, Ecuador: **Cumbayá, Tumbaco and Puembo**. A listing is in scope
if its own location label names exactly one of them. The sector is therefore the one the advertiser declares.
