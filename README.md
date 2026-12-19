# Online news popularity

Waiz Afzal and Mohid Abbas investigate two questions using the UCI Online News Popularity dataset. How many times will a story be shared? Can a classifier identify articles that reach the median share count?

## Run the analysis

1. Download [Online News Popularity from UCI](https://archive.ics.uci.edu/dataset/332/online+news+popularity) and extract `OnlineNewsPopularity.csv` into `data/`.
2. In a Python virtual environment, run the commands below from the repository root.
3. Open [news_popularity.ipynb](news_popularity.ipynb) and run the cells in order.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab news_popularity.ipynb
```

## Read the results

Start with the distribution of shares. A few heavily shared articles can dominate a squared-error metric. Compare the linear regression baseline with the log-transformed model using MAE, RMSE and R². The classification section uses logistic regression and a confusion matrix to show which side of the median the model misclassifies.

The notebook also investigates relationships between predictors and reports statistical tests. Treat those associations as exploratory. Raw data and saved notebook outputs are excluded.
