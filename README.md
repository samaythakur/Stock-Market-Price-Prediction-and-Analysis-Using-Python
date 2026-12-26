# Stock Market Price Prediction & Analysis Using Python

**A model that predicts the next day’s NIFTY 50 closing price, and a clear look at where it falls short.**

[Notebook](Demonstration.ipynb) | [Run it in Google Colab](https://colab.research.google.com/github/samaythakur/Stock-Market-Price-Prediction-and-Analysis-Using-Python/blob/main/Demonstration.ipynb) | [Report](Report%20%26%20PPT/Report.pdf) | [Slides](Report%20%26%20PPT/PPT.pptx) | [Project page](https://samaythakur.vercel.app/#nifty-50-prediction)

| Made for | When | Team |
|---|---|---|
| Course project, sixth semester | March – May 2026 | 2 students |

## Contents

1. [At a glance](#at-a-glance)
2. [See the result](#see-the-result)
3. [Understand the project](#understand-the-project)
4. [How it works](#how-it-works)
5. [Decisions and results](#decisions-and-results)
6. [Terms and takeaways](#terms-and-takeaways)
7. [Run it yourself](#run-it-yourself)
8. [What is in this repository](#what-is-in-this-repository)

**Short on time?** Read [At a glance](#at-a-glance). New words are explained in [Terms and takeaways](#terms-and-takeaways).

## At a glance

- **Problem:** Can a neural network use past prices to say something useful about tomorrow’s NIFTY 50 close?
- **What I did:** In a team of two, I collected the data, wrote the code, trained the LSTM and wrote the report.
- **Result:** 1.62% average price error, but only 52% of up or down moves called right.
- **Limit:** A simple guess, that tomorrow equals today, does better. So it should not be used for trading.
- **Tools:** Python, TensorFlow/Keras, Pandas, NumPy, scikit-learn, yfinance

## See the result

![Actual and predicted NIFTY 50 closing prices on the test period](images/result.jpg)

*Actual and predicted prices on the last 274 trading days, which were kept out of training.*

## Understand the project

### In simple words

We wanted to see if a computer could learn from past prices and guess tomorrow’s value of the NIFTY 50, India’s main stock index.

We gave it six years of daily prices. It looked at 60 days at a time and guessed the next one. Its guesses were off by only 1.62% on average, which sounds great.

But when we asked a simpler question, will the price go up or down, it was right only 52% of the time. That is almost a coin toss. Even the guess “tomorrow will be the same as today” has a smaller error. So the real lesson is that a model can look accurate and still not be useful.

### Problem

Prices move every day, and a chart can make almost any model look good. The question was whether an LSTM can learn something useful from past prices, and how to judge that fairly.

### Goal

- Collect and clean several years of NIFTY 50 prices.
- Study trends, daily changes and common market indicators.
- Train an LSTM to predict the next day’s closing price.
- Reach an average error below 2%.

## How it works

### From prices to prediction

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

### How we built it

- Data: daily NIFTY 50 prices from Yahoo Finance.
- Analysis: moving averages, RSI, MACD, Bollinger Bands and correlation.
- Model: two LSTM layers (128 and 64 units) with dropout, then two dense layers.
- Training: up to 50 epochs, stopping early when validation stopped improving.
- Testing: 1,094 windows for training and 274 later ones for testing, never shuffled.

### Step by step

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

### Why an LSTM

- Prices come in order, and an LSTM is made for data in order.
- It can keep or forget what it saw earlier in the 60 days.
- A plain neural network treats each input on its own.
- Older methods such as ARIMA mostly follow simple, straight patterns.

### The indicators

| Indicator | What it shows |
|---|---|
| **MA20 and MA50** | Average price over the last 20 and 50 days |
| **RSI** | How strong recent price moves are, from 0 to 100 |
| **MACD** | The gap between a fast and a slow average |
| **Bollinger Bands** | How far the price has moved from its usual range |

These were used to study the data. The model itself sees only closing prices.

### What the data showed

| What we looked at | What we found |
|---|---|
| **Closing price** | From 7,610 to 26,216 points, with an average of 16,373 |
| **Daily change** | 0.058% on average, with a typical swing (standard deviation) of 1.17% |
| **Shape of daily changes** | Rare big moves happen far more often than in a normal curve (kurtosis 18.8), and the biggest are falls (skewness −1.23) |
| **Price and moving averages** | Almost the same line (correlation 0.99 to 1.00), so the averages add little new information |
| **Price and RSI** | Almost no link (0.09) |
| **RSI and MACD** | Move together (0.72) |
| **Price and volume** | Move in opposite directions over this period (−0.60) |

### The network, in full

<details>
<summary><b>Show each layer</b></summary>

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

### Training settings, in full

<details>
<summary><b>Show the training settings</b></summary>

| Setting | Value |
|---|---|
| **Input** | 60 days of closing prices, scaled between 0 and 1 |
| **Output** | The next day’s closing price |
| **Optimizer and loss** | Adam, mean squared error |
| **Batch size** | 32 |
| **Passes through the data (epochs)** | Up to 50 |
| **Validation** | 10% of the training part |
| **Early stopping** | Stop after 10 passes with no improvement, and keep the best version |
| **Saved training log** | Stopped after pass 23. Pass 13 was the best |

</details>

## Decisions and results

### Decisions and trade-offs

| Decision | Why |
|---|---|
| **Split by date instead of at random** | A random split would let the model see the future |
| **Closing price as the only input** | Keeps the first model simple, but leaves the indicators unused |
| **Report direction as well as price error** | Direction shows whether the model is useful, not just close |

### Results

| Measure | Test period |
|---|---|
| **Average percentage error (MAPE)** | 1.62% |
| **Average error** | 383 points |
| **RMSE** | 458 points |
| **R²** | 0.91 |
| **Direction called right** | 52% |

The predicted line follows the real one closely, so the error looks small. But tomorrow’s price is usually near today’s, and 52% on direction is close to a coin toss.

### Compared with the simplest guess

| Method | Average error |
|---|---|
| **Our LSTM** | 1.62% |
| **Guess that tomorrow equals today** | About 0.7% |

The simple guess has less than half the error. I added this check after the course. I estimated the 0.7% from the test chart in the notebook, so it is close but not exact.

The chart shows why. The predicted line is smooth, reacts late and stays below the real price on most days.

**Get the exact number yourself:** run the notebook, then add this at the end.

```python
today, tomorrow = actual_price[:-1], actual_price[1:]
print(np.mean(np.abs((tomorrow - today) / tomorrow)) * 100)
```

The sector and portfolio charts in the notebook use figures typed in by hand, so they are not results.

### Limits

- The model does not beat the simplest guess, that tomorrow equals today.
- Prices were scaled using the full period before splitting, which gives the model a small hint about the future.
- The sector chart uses figures typed in by hand, not calculated from the data, so I don’t count it as a result.
- The direction score compares changes in the predicted line with changes in the real one. A stricter test would compare each prediction with today’s real price.
- The saved training log and the loss chart come from different runs. It needs one clean run from start to end.
- The report has some figures that differ from the notebook. This page uses the notebook.
- One index and one test period are not enough to generalize.

### What I would do next

- Add the simple guess to the notebook and use it as the score to beat.
- Scale using training data only.
- Predict the daily change instead of the price, so the model can’t score well by staying near yesterday.
- Feed in the indicators and test on several time periods.
- Only then try more, such as news sentiment or newer models.

## Terms and takeaways

### Words to know

| Term | Plain meaning |
|---|---|
| **NIFTY 50** | An index of 50 large companies on India’s National Stock Exchange |
| **LSTM** | Long short-term memory: a neural network for data in sequence |
| **MAPE** | Mean absolute percentage error: the average error as a percentage |
| **RMSE** | Root mean squared error: an average error that punishes big misses more |
| **R²** | How much of the movement the model explains, where 1 is perfect |
| **Baseline** | The simplest guess a model has to beat |
| **Data leakage** | When information from the test period slips into training |

### What I learned

- One good number can hide a weak model. Choose a second measure that tests whether it is useful.
- Always compare with the simplest possible guess before praising a complex model.
- With data over time, never let the model see the future, not even through scaling.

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
