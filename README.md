# Stock Market Price Prediction & Analysis Using Python

This project uses an LSTM neural network to forecast the next day’s NIFTY 50 closing price from past prices. Over 274 test days, it reached an average price error of 1.62% and a directional accuracy of 52%.

[Notebook](Demonstration.ipynb) | [Run it in Google Colab](https://colab.research.google.com/github/samaythakur/Stock-Market-Price-Prediction-and-Analysis-Using-Python/blob/main/Demonstration.ipynb) | [Report](Report%20%26%20PPT/Report.pdf) | [Slides](Report%20%26%20PPT/PPT.pptx) | [Project page](https://samaythakur.vercel.app/#nifty-50-prediction)

| Made for | When | Team | Tools |
|---|---|---|---|
| Course project, sixth semester | March – May 2026 | 2 students | Python, TensorFlow/Keras, Pandas, NumPy, scikit-learn, yfinance |

## Result chart

![Actual and predicted NIFTY 50 closing prices on the test period](images/result.jpg)

*Actual and predicted prices on the last 274 trading days, which were kept out of training.*

## Introduction

The NIFTY 50 is an index of 50 large companies on India’s National Stock Exchange. This study tests whether a neural network can predict its next closing price from six years of past prices.

Each day’s price is usually close to the previous one, so a small error is easy to obtain and proves little about the model. A useful model must do better than the assumption that tomorrow’s price equals today’s. This assumption is called the naive baseline.

It was conducted by a team of two as a course project. I collected the data, wrote the code, trained the model and prepared the report.

## Model selection

The study uses a [long short-term memory (LSTM) network](https://doi.org/10.1162/neco.1997.9.8.1735), because this type of network reads data in order and can keep or forget earlier information. Only the closing price was used as input, which kept the first model simple.

## Methodology

The dataset contains 1,477 trading days from January 2019 to December 2024. Common indicators were added to study the data, which left 1,428 days. The closing prices were scaled to between 0 and 1. The model reads 60 days of closing prices and predicts the next day.

The data was divided by date and not at random, because a random split would have let the model see the future. The model was trained on the earliest 80% and tested on the most recent 274 days.

## Results

| Measure | LSTM model | Naive baseline |
|---|---|---|
| **Average percentage error (MAPE)** | 1.62% | About 0.7%, estimated from the test chart |
| **Direction predicted correctly** | 52% | Not applicable |
| **R²** | 0.91 | Not calculated |

Because the naive baseline has a lower error, the model is not suitable for trading. I found this when I compared the two after the course. The predicted line is smooth, responds late, and remains below the actual price on most days.

## Limitations and future work

The prices were scaled using the full period before the data was divided, which gave the model a small amount of information about the future. One index and one test period are not enough to draw a general conclusion.

Future work would predict the daily change rather than the price, so that the model cannot score well by staying close to the previous value. Each version would also be compared with the naive baseline over several time periods.

## Conclusion

A low price error alone does not prove that a model is useful. Forecasting models should be compared with a naive baseline and evaluated on more than one measure.

The [project page](https://samaythakur.vercel.app/#nifty-50-prediction) gives the complete explanation, with pictures and references.

## Technical details

Select a line to open it.

<details>
<summary><b>Step by step</b></summary>

| Step | What was done |
|---|---|
| **1. Download** | 1,477 trading days of NIFTY 50 prices, January 2019 to December 2024 |
| **2. Clean** | Checked missing values and duplicates: none found |
| **3. Add indicators** | 20- and 50-day averages, RSI, MACD and Bollinger Bands, leaving 1,428 days |
| **4. Scale** | Closing prices scaled to between 0 and 1 |
| **5. Make windows** | Each example is 60 days of closing prices, and the answer is the next day |
| **6. Split by date** | 1,094 older windows for training, 274 recent ones for testing |
| **7. Train** | Up to 50 passes, 32 windows at a time, stopping early when it no longer improves |
| **8. Measure** | Price error, R² and how often the direction was right |

</details>

<details>
<summary><b>All measurements</b></summary>

| Measure | Test period |
|---|---|
| **Average percentage error (MAPE)** | 1.62% |
| **Average error** | 383 points |
| **RMSE** | 458 points |
| **R²** | 0.91 |
| **Direction called right** | 52% |

The predicted line follows the actual one closely, so the error appears small. However, each day’s price is usually close to the previous one, and 52% on direction is close to a coin toss.

</details>

<details>
<summary><b>Comparison with the naive baseline</b></summary>

| Method | Average error |
|---|---|
| **Our LSTM** | 1.62% |
| **Guess that tomorrow equals today** | About 0.7% |

The naive baseline has less than half the error of the model. I added this comparison after the course. The 0.7% was estimated from the test chart in the notebook, so it is close but not exact.

The chart helps to explain the difference. The predicted line is smooth, responds late, and remains below the actual price on most days.

</details>

<details>
<summary><b>The network</b></summary>

| Layer | What it does | Values it learns |
|---|---|---|
| **LSTM, 128 units** | Reads the 60 days in order | 66,560 |
| **Dropout, 20%** | Turns off random units so it cannot memorize | 0 |
| **LSTM, 64 units** | Turns the sequence into one summary | 49,408 |
| **Dropout, 20%** | Same as above | 0 |
| **Dense, 32 units** | Combines the summary | 2,080 |
| **Dense, 1 unit** | Gives the predicted price | 33 |

118,081 values in total, learned from 1,094 examples.

</details>

<details>
<summary><b>Detailed limitations</b></summary>

- The model does not do better than the naive baseline.
- Prices were scaled using the full period before splitting, which gave the model a small amount of information about the future.
- The sector chart uses figures typed in by hand, not calculated from the data, so it is not treated as a result.
- The direction score compares changes in the predicted line with changes in the real one. A stricter test would compare each prediction with today’s real price.
- The saved training log and the loss chart come from different runs. One complete run from start to end is still required.
- The report and slides first showed results from other runs. They were corrected on 2 January 2027 to match the notebook.
- One index and one test period are not enough to draw a general conclusion.

</details>

<details>
<summary><b>How to calculate the naive baseline</b></summary>

To calculate the exact value, run the notebook and then add this at the end.

```python
today, tomorrow = actual_price[:-1], actual_price[1:]
print(np.mean(np.abs((tomorrow - today) / tomorrow)) * 100)
```

</details>

<details>
<summary><b>Terms</b></summary>

| Term | Definition |
|---|---|
| **NIFTY 50** | The NIFTY 50 is an index of 50 large companies on India’s National Stock Exchange. |
| **LSTM** | Long short-term memory is a type of neural network for data in sequence. |
| **MAPE** | Mean absolute percentage error is the average error as a percentage. |
| **RMSE** | Root mean squared error is an average error that gives more weight to large errors. |
| **R²** | R² shows how much of the movement the model explains, where 1 is perfect. |
| **Baseline** | A baseline is the simplest prediction that a model must beat. |
| **Data leakage** | Data leakage happens when information from the test period enters the training. |

</details>

## How to run it

**In the browser:** open the [notebook in Google Colab](https://colab.research.google.com/github/samaythakur/Stock-Market-Price-Prediction-and-Analysis-Using-Python/blob/main/Demonstration.ipynb) and choose **Runtime > Run all**.

**On your computer:** you need Python 3.

```
pip install jupyter tensorflow yfinance pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Demonstration.ipynb
```

The notebook downloads the prices itself. Training starts from random values, so your numbers will differ a little.

## Repository contents

| File or folder | What it is |
|---|---|
| [Demonstration.ipynb](Demonstration.ipynb) | All the code and its outputs, start to finish |
| [Report](Report%20%26%20PPT/Report.pdf) | The written course report |
| [Slides](Report%20%26%20PPT/PPT.pptx) | The presentation |

---

Built by [Samay Thakur](https://github.com/samaythakur). More projects on [samaythakur.vercel.app](https://samaythakur.vercel.app/).
