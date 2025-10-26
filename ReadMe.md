## 📊 **Jupyter Notebook** (SalesForcast.ipynb)
A complete analysis pipeline including:
- **Sample Data Generation**: 3 years of realistic retail sales with trends, seasonality, and holiday effects
- **Exploratory Data Analysis**: Visualizations of patterns, distributions, and trends
- **Three ML Models**:
  - **Prophet**: Best for capturing complex seasonality and holidays
  - **SARIMA**: Traditional statistical approach
  - **Holt-Winters**: Exponential smoothing method
- **Model Comparison**: Performance metrics (MAE, RMSE, MAPE, R²)
- **Q1 2024 Forecast**: Next quarter predictions with confidence intervals

## 🎯 **Streamlit Dashboard** (streamlit_dashboard.py)
An interactive web application with:
- **4 Tabs**: Overview, Forecast, Trends, Insights
- **Scenario Simulation**: Adjust growth rate, seasonality, and holiday effects in real-time
- **Business Metrics**: Total sales, daily averages, YoY growth
- **Interactive Charts**: Plotly visualizations with hover details
- **Strategic Recommendations**: Data-driven business insights
- **Download Feature**: Export forecast data as CSV

## 🚀 **To Run Locally:**

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn prophet statsmodels scikit-learn streamlit plotly

# Run Jupyter notebook
jupyter notebook demand_forecasting.ipynb

# Run Streamlit dashboard
streamlit run streamlit_dashboard.py
```

## 💡 **Key Features:**
- ✅ Real-world business scenario (retail sales)
- ✅ Multiple forecasting algorithms compared
- ✅ Interactive scenario planning
- ✅ Professional visualizations
- ✅ Actionable business insights
- ✅ Production-ready code

This showcases **predictive analytics, ML model deployment, and business intelligence**

To compare **actual Prophet/SARIMA predictions** with **actual values**:

## 🎯 **How to Use with Models:**

### **For Prophet Model:**
```python
# After training your model (from the Jupyter notebook)
prophet_forecast = prophet_model.predict(future)

# Get predictions for test period
test_predictions = prophet_forecast[prophet_forecast['ds'] >= split_date]['yhat'].values
test_actual = test_df['sales'].values

# Replace the sample data generation section with:
actual = test_actual
predicted = test_predictions
```

### **For SARIMA Model:**
```python
# After training SARIMA
sarima_predictions = sarima_fit.forecast(steps=len(test_weekly))
test_actual = test_weekly.values

# Replace sample data with:
actual = test_actual
predicted = sarima_predictions.values
```

## 📊 **What This Code Provides:**

### **9 Visualization Types:**
1. **Scatter Plot** - Perfect prediction line vs actual fit
2. **Residual Plot** - Check for patterns in errors
3. **Error Distribution** - Normal distribution of errors
4. **Time Series** - Actual vs Predicted over time
5. **Percentage Error** - Relative error distribution
6. **Absolute Error** - Error magnitude vs actual value
7. **Q-Q Plot** - Test if errors are normally distributed
8. **Cumulative Error** - Bias accumulation over time
9. **Metrics Summary** - All key statistics in one view

### **10 Performance Metrics:**
- MAE, MSE, RMSE, MAPE
- R² Score
- Correlation Coefficient
- Bias
- Max/Median Error
- Accuracy bands (±5%, ±10%, ±20%)

### **Detailed Analysis:**
- Top 10 worst predictions
- Top 10 best predictions
- Error quartiles
- Interpretation guide

### **Exports:**
- High-resolution visualization (PNG)
- Comparison data (CSV)
- Metrics summary (CSV)

This gives **publication-ready visualizations** and **comprehensive metrics** to evaluate forecasting models! 📈