# ChronoForecast — Retail Time-Series Forecasting & SHAP Studio

**ChronoForecast** is an interactive retail demand and revenue forecasting workbench built with Python, Streamlit, Plotly, LightGBM, and SHAP explainability.

![ChronoForecast Preview](./screenshots/preview.png)

![ChronoForecast 30-Day Forecast](./screenshots/secondary.png)

## Highlights

- **Revenue Overview**: Explore historical daily revenue across 12,000+ retail transactions with 7-day and 30-day rolling averages and category breakdowns.
- **30-Day Multi-Scenario Forecast**: Interactive horizon slider displaying LightGBM base predictions alongside optimistic (+15%) and pessimistic (−15%) uncertainty bands.
- **SHAP Feature Attribution**: Pre-computed global SHAP bar and beeswarm summary plots showing lag, rolling, and seasonality drivers.

## Local Development

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

## License & Attribution

Customized from the MIT-licensed [maxsake007-boop/sales-forecasting-dashboard](https://github.com/maxsake007-boop/sales-forecasting-dashboard) project.

The original [MIT License](./LICENSE) is preserved intact in this repository.
