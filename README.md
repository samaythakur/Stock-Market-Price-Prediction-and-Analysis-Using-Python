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

- Can a model learn tomorrow’s NIFTY 50 price from past prices?

**2. My part**

- Team of two.
- I collected the data, wrote the code, trained the model and wrote the report.

**3. How we did it**

- Data: 1,477 trading days, 2019 to 2024, from Yahoo Finance.
- Model: an LSTM that reads 60 days and predicts the next.
- Test: trained on the oldest 80%, tested on the latest 20%.

**4. The result**

- Average error: 1.62%.
- Up or down right: only 52%, almost a coin toss.

**5. What I found later**

- Guessing “same as today” is off by only about 0.7%.
- So our model does not beat the simplest guess.
- I would not trade with it.

**6. What I would change**

- Predict the daily change, not the price.
- Scale using training data only.
- Compare every version with the simple guess.

**7. What I learned**

- One good number can hide a weak model.
- Always compare with the simplest guess first.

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

## Questions and answers

Click a line to open it.

<details>
<summary><b>What questions</b></summary>

**What is an LSTM?**<br>
A neural network for data that comes in order. It can keep or forget what it saw earlier.

**What goes in and what comes out?**<br>
60 days of closing prices go in. The next day’s closing price comes out.

**What does 1.62% mean?**<br>
On average, the predicted price was 1.62% away from the real price. That is about 383 points.

**What is the value if it lost to a simple guess?**<br>
I can show why a low error misled us, which test proved it, and what I would change.

</details>

<details>
<summary><b>Why questions</b></summary>

**Why an LSTM?**<br>
It is made for data in order. But we didn’t compare it with simpler models, and we should have.

**Why split by date?**<br>
A random split would let the model see the future.

**Why is 1.62% not good enough?**<br>
Prices change little in a day. Guessing “same as today” is off by only about 0.7%.

**Why didn’t you use the indicators in the model?**<br>
We kept the first model simple. We used indicators only to study the data, so that is a next step.

</details>

<details>
<summary><b>How questions</b></summary>

**How did you prepare the data?**<br>
Checked for missing values, added indicators, scaled the prices from 0 to 1, and made windows of 60 days.

**How did you avoid overfitting?**<br>
20% dropout, and training stopped early when it no longer improved.

**How did you measure it?**<br>
Price error, R² and how often the direction was right.

**How did you get the 0.7%?**<br>
I estimated it from the test chart after the course. It is close, not exact.

</details>

<details>
<summary><b>What if questions</b></summary>

**What if someone wants to trade with it?**<br>
I would say no. 52% on direction would not cover trading costs.

**What if future data leaked in?**<br>
A little did. Prices were scaled using the full period before splitting. I would fix that first.

**What if the market crashes?**<br>
The model has seen few crashes and reacts late, so I would not trust it then.

**What if you did it again?**<br>
Start with the simple guess, predict the daily change, and test on several time periods.

</details>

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
<summary><b>Decisions and trade-offs</b></summary>

| Decision | Why |
|---|---|
| **Split by date instead of at random** | A random split would let the model see the future |
| **Closing price as the only input** | Keeps the first model simple, but leaves the indicators unused |
| **Report direction as well as price error** | Direction shows whether the model is useful, not just close |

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
