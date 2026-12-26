# Stock-Market-Price-Prediction-and-Analysis-Using-Python

<!-- summary -->
# Summary

- **Problem:** Can a neural network use past prices to say something useful about tomorrow's NIFTY 50 close?
- **What I did:** In a team of two, I collected the data, wrote the code, trained the LSTM and wrote the report.
- **Result:** 1.62% average price error, but only 52% of up or down moves called right.
- **Limit:** It was not compared with a simple guess, so it should not be used for trading.
- **Tools:** Python, TensorFlow/Keras, Pandas, NumPy, scikit-learn, yfinance

<!-- demo -->
# Result at a Glance

![Actual and predicted NIFTY 50 closing prices on the test period](images/result.jpg)

*Predicted and actual prices on the last 274 trading days, kept out of training: 1.62% average error, but only 52% of directions right. See the [notebook](Demonstration.ipynb) or read the [report](Report%20%26%20PPT/Report.pdf).*

# Project Overview
- Developed a Stock Market Price Prediction & Analysis System using Python, Machine Learning, and Deep Learning techniques for financial data analytics and forecasting.
- Collected and analyzed historical OHLCV stock market data using the yfinance API and NIFTY 50 datasets covering 2019–2024 market trends.
- Implemented comprehensive data preprocessing, feature engineering, and exploratory data analysis (EDA) using technical indicators such as MA20, MA50, RSI, MACD, and Bollinger Bands.
- Designed and trained an LSTM (Long Short-Term Memory) deep learning model using TensorFlow/Keras for next-day stock price prediction.
- Built a complete financial analytics pipeline integrating data collection, visualization, predictive modeling, and performance evaluation.
- Applied Python libraries including Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, TensorFlow, and Keras for quantitative financial analysis and forecasting.

# Project Flowchart
1. Collect historical stock market OHLCV data using yfinance API and NSE datasets.
2. Perform data preprocessing:
   - Handle missing values
   - Remove anomalies
   - Normalize financial data
3. Engineer technical indicators:
   - MA20
   - MA50
   - RSI
   - MACD
   - Bollinger Bands
4. Perform Exploratory Data Analysis (EDA):
   - Correlation analysis
   - Trend analysis
   - Volatility analysis
   - Sector-wise comparison (illustrative figures entered by hand)
5. Generate financial visualizations:
   - Line charts
   - Histograms
   - Heatmaps
   - Portfolio chart (illustrative figures entered by hand)
6. Prepare sequential time-series data using 60-day sliding windows.
7. Train LSTM deep learning model using TensorFlow/Keras.
8. Evaluate model performance using:
   - RMSE
   - MAE
   - MAPE
   - R² Score
   - Directional Accuracy
9. Predict next-day stock closing prices.
10. Compare price error with directional accuracy to judge how useful the model is. 

# Results & Conclusion
- Successfully developed a complete end-to-end stock market analysis and prediction system using Python and LSTM deep learning architecture.
- Results on the most recent 274 trading days (output of `Demonstration.ipynb`):
  - RMSE: 457.95 INR
  - MAE: 383.21 INR
  - MAPE: 1.62%
  - R² Score: 0.9063
  - Directional Accuracy: 52.0%
- The price error is small, but direction is close to a coin toss, so the model should not be used for trading.
- Limits: there is no comparison with a simple baseline (tomorrow equals today), and prices were scaled using the full period before splitting.
- Technical indicators (MA20, MA50, RSI, MACD, and Bollinger Bands) were used for analysis. The LSTM itself uses only closing prices.
- The sector returns and portfolio allocation charts use figures entered by hand for illustration. They are not calculated from the data.
- Demonstrated practical applications of Machine Learning and Deep Learning in quantitative finance, algorithmic trading, and investment decision support systems.
- Main lesson: a model can look accurate on price and still not be useful for decisions.
