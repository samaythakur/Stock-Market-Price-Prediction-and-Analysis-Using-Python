# Stock Market Price Prediction & Analysis Using Python

We trained a model on six years of NIFTY 50 prices to predict the next day’s close. The average error was 1.62%, which looks good. But it got the direction right only 52% of the time, and simply guessing “same as today” does better. The real lesson was how to judge a model honestly.

[Notebook](Demonstration.ipynb) | [Run it in Google Colab](https://colab.research.google.com/github/samaythakur/Stock-Market-Price-Prediction-and-Analysis-Using-Python/blob/main/Demonstration.ipynb) | [Report](Report%20%26%20PPT/Report.pdf) | [Slides](Report%20%26%20PPT/PPT.pptx) | [Project page](https://samaythakur.vercel.app/#nifty-50-prediction)

| Made for | When | Team | Tools |
|---|---|---|---|
| Course project, sixth semester | March – May 2026 | 2 students | Python, TensorFlow/Keras, Pandas, NumPy, scikit-learn, yfinance |

## See the result

![Actual and predicted NIFTY 50 closing prices on the test period](images/result.jpg)

*Actual and predicted prices on the last 274 trading days, which were kept out of training.*

## The project, start to end

**1. The question**

The project asked whether a model can predict the next day’s NIFTY 50 closing price from past prices alone. I worked in a team of two. I collected the data, wrote the code, trained the model and wrote the report.

**2. The basic idea**

Prices arrive in order, so that order may contain a pattern. However, tomorrow’s price is usually close to today’s, so a small error is easy to achieve and proves little. A useful model must do better than simply assuming that tomorrow equals today.

**3. What we chose, and why**

We made three main decisions.

- **LSTM:** This type of network reads data in order and can keep or forget earlier information.
- **Closing price only:** It kept the first model simple.
- **Split by date:** A random split would have allowed the model to see the future.

**4. How it works**

We used 1,477 trading days from 2019 to 2024. The model reads 60 days of prices and predicts the next one. It was trained on the oldest 80% of the data and tested on the most recent 274 days.

**5. The result**

The price error looks good, but the direction does not.

- **1.62%:** average price error.
- **52%:** of up or down movements predicted correctly, which is close to a coin toss.
- **About 0.7%:** error from assuming that tomorrow equals today, estimated from the test chart.

**6. What it means**

The simple assumption has a smaller error than our model, so the model is not useful for trading. I found this when I checked it after the course.

**7. What went wrong**

We scaled the prices using the full period, which gave the model a small hint about the future. We also did not compare it with simpler models at the beginning.

**8. What I would do next**

I would predict the daily change instead of the price, so that the model cannot score well by staying close to yesterday’s value. I would also compare every version with the simple assumption over several time periods.

**9. What I learned**

One good number can hide a weak model.

## In one picture

```mermaid
flowchart TD
    S0["<b>Collect</b><br/>1,477 trading days, 2019 to 2024"]
    S1["<b>Clean and add indicators</b><br/>1,428 days left"]
    S2["<b>Explore</b><br/>Trends, returns and correlation"]
    S3["<b>Make windows</b><br/>60 days in, next day out"]
    S4["<b>Train</b><br/>Oldest 80% of the data"]
    S5["<b>Test</b><br/>Most recent 20%"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

## More details

Click a line to open it.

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
<summary><b>Results</b></summary>

| Measure | Test period |
|---|---|
| **Average percentage error (MAPE)** | 1.62% |
| **Average error** | 383 points |
| **RMSE** | 458 points |
| **R²** | 0.91 |
| **Direction called right** | 52% |

The predicted line follows the real one closely, so the error looks small. But tomorrow’s price is usually near today’s, and 52% on direction is close to a coin toss.

</details>

<details>
<summary><b>Compared with the simplest guess</b></summary>

| Method | Average error |
|---|---|
| **Our LSTM** | 1.62% |
| **Guess that tomorrow equals today** | About 0.7% |

The simple guess has less than half the error. I added this check after the course. I estimated the 0.7% from the test chart in the notebook, so it is close but not exact.

The chart shows why. The predicted line is smooth, reacts late and stays below the real price on most days.

</details>

<details>
<summary><b>The network, in full</b></summary>

| Layer | What it does | Values it learns |
|---|---|---|
| **LSTM, 128 units** | Reads the 60 days in order | 66,560 |
| **Dropout, 20%** | Turns off random units so it can’t memorize | 0 |
| **LSTM, 64 units** | Turns the sequence into one summary | 49,408 |
| **Dropout, 20%** | Same as above | 0 |
| **Dense, 32 units** | Combines the summary | 2,080 |
| **Dense, 1 unit** | Gives the predicted price | 33 |

118,081 values in total, learned from 1,094 examples.

</details>

<details>
<summary><b>Limits</b></summary>

- The model does not beat the simplest guess, that tomorrow equals today.
- Prices were scaled using the full period before splitting, which gives the model a small hint about the future.
- The sector chart uses figures typed in by hand, not calculated from the data, so I don’t count it as a result.
- The direction score compares changes in the predicted line with changes in the real one. A stricter test would compare each prediction with today’s real price.
- The saved training log and the loss chart come from different runs. It needs one clean run from start to end.
- The report has some figures that differ from the notebook. This page uses the notebook.
- One index and one test period are not enough to generalize.

</details>

<details>
<summary><b>Check the simple guess yourself</b></summary>

**Get the exact number yourself:** run the notebook, then add this at the end.

```python
today, tomorrow = actual_price[:-1], actual_price[1:]
print(np.mean(np.abs((tomorrow - today) / tomorrow)) * 100)
```

</details>

<details>
<summary><b>Terms used</b></summary>

| Term | Plain meaning |
|---|---|
| **NIFTY 50** | An index of 50 large companies on India’s National Stock Exchange |
| **LSTM** | Long short-term memory: a neural network for data in sequence |
| **MAPE** | Mean absolute percentage error: the average error as a percentage |
| **RMSE** | Root mean squared error: an average error that punishes big misses more |
| **R²** | How much of the movement the model explains, where 1 is perfect |
| **Baseline** | The simplest guess a model has to beat |
| **Data leakage** | When information from the test period slips into training |

</details>

## Run it yourself

**In the browser:** open the [notebook in Google Colab](https://colab.research.google.com/github/samaythakur/Stock-Market-Price-Prediction-and-Analysis-Using-Python/blob/main/Demonstration.ipynb) and choose **Runtime > Run all**.

**On your computer:** you need Python 3.

```
pip install jupyter tensorflow yfinance pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Demonstration.ipynb
```

The notebook downloads the prices itself. Training starts from random values, so your numbers will differ a little.

## What is in this repository

| File or folder | What it is |
|---|---|
| [Demonstration.ipynb](Demonstration.ipynb) | All the code and its outputs, start to finish |
| [Report](Report%20%26%20PPT/Report.pdf) | The written course report |
| [Slides](Report%20%26%20PPT/PPT.pptx) | The presentation |

---

Built by [Samay Thakur](https://github.com/samaythakur). More projects on [samaythakur.vercel.app](https://samaythakur.vercel.app/).
