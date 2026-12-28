# How busy is a Swiss railway station? Predicting passenger volumes from station characteristics

Individual assignment in the course *Workshop Fundamentals of Data Science* (Certificate in Data Science Fundamentals, University of St.Gallen, Fall 2026). Author: Nathan Steiner.

**Question.** Can we predict how many passengers use a Swiss railway station per day from its physical and geographical characteristics (platforms, platform length and area, step-free access, altitude, location, canton)?

## Data
Open data from the Swiss public transport data platform [opentransportdata.swiss](https://opentransportdata.swiss) and SBB:

| File | Content |
|---|---|
| `data/passengers.csv` | Average daily passengers (boarding and alighting) per station and year |
| `data/stations.csv` | Official register of service points (location, canton, altitude, validity dates) |
| `data/platforms.csv` | Platform register (type, length, area, step-free access) |

## What the notebook does
1. **Data preparation (pandas):** reads the three files, sets correct data types, cleans each dataset (reference year 2024, Swiss stations only, valid at year end, implausible values), aggregates platforms to station level and merges everything into one table of **751 stations**.
2. **Exploration:** distribution of passenger volumes on a linear and log scale; the target is the log of average daily passengers.
3. **Machine learning (scikit-learn):** 70/30 train-test split before any preprocessing, one-hot encoding and scaling in a pipeline, then
   - a trivial benchmark (mean of the training set),
   - linear regression (OLS),
   - LASSO to see which features carry information,
   - LASSO tuned with **GroupKFold by canton**, so the model is validated on stations from cantons it has not seen.

## Results (test set, 226 stations, target in log passengers)

| Model | MSE | MAE |
|---|---|---|
| Benchmark (mean) | 2.38 | 1.22 |
| Linear regression | 0.84 | 0.72 |
| LASSO (alpha = 0.05) | 0.85 | 0.74 |
| LASSO tuned with GroupKFold by canton | 0.85 | 0.74 |

The station characteristics cut the prediction error by about 40% against the benchmark. LASSO keeps 14 of 29 features with almost the same accuracy, so a much simpler model predicts nearly as well.

![Distribution of passenger volumes](figures/fig1_cell25.png)

## How to run
```bash
python -m pip install -r requirements.txt
jupyter notebook sbb_station_ridership.ipynb
```
Run all cells from the top; the data files are included in `data/`.

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn
