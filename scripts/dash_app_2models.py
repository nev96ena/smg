import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Car Price Forecast")

@st.cache_data 
def load_data():
    try:
        hist_data = pd.read_csv('../data/forecast_data/median_prices.csv')
        hist_data['month'] = pd.to_datetime(hist_data['month'])
    except FileNotFoundError:
        st.error("File 'median_prices.csv' not found")
        return None, None, None
    
    try:
        forecast_arima = pd.read_csv('../data/forecast_data/forecast_arima_v1.csv')
        forecast_arima['forecast_date'] = pd.to_datetime(forecast_arima['forecast_date'])
    except FileNotFoundError:
        st.warning("File 'forecast_arima_v1.csv' not found. ARIMA forecasts won't be available.")
        forecast_arima = None

    try:
        forecast_prophet = pd.read_csv('../data/forecast_data/forecast_prophet_v1.csv')
        forecast_prophet['ds'] = pd.to_datetime(forecast_prophet['ds'])
    except FileNotFoundError:
        st.warning("File 'forecast_prophet_v1.csv' not found. Prophet forecasts won't be available.")
        forecast_prophet = None

    return hist_data, forecast_arima, forecast_prophet

def plot_forecast_from_data(historical_data, forecast_data, title, model_name=""):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical_data['month'],
        y=historical_data['price'],
        mode='lines+markers',
        name='Median price',
        line=dict(color='royalblue')
    ))

    if not forecast_data.empty and not historical_data.empty:
    
        last_hist_point = historical_data.iloc[-1]
    
        plot_forecast_dates = [last_hist_point['month']] + list(forecast_data['forecast_date'])
        plot_forecast_prices = [last_hist_point['price']] + list(forecast_data['forecast_price'])
        plot_conf_low = [last_hist_point['price']] + list(forecast_data['conf_low'])
        plot_conf_high = [last_hist_point['price']] + list(forecast_data['conf_high'])

        forecast_label = f'Forecast ({model_name})'

        fig.add_trace(go.Scatter(
            x=plot_forecast_dates, 
            y=plot_forecast_prices,
            mode='lines+markers',
            name=forecast_label,
            line=dict(color='red', dash='dash')
        ))
        fig.add_trace(go.Scatter(
            x=plot_forecast_dates, 
            y=plot_conf_high, 
            mode='lines', line=dict(width=0),
            hoverinfo='none', showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=plot_forecast_dates, 
            y=plot_conf_low, 
            mode='lines', line=dict(width=0),
            fillcolor='rgba(255, 0, 0, 0.2)', fill='tonexty', 
            hoverinfo='none', name='Confidence interval (95%)'
        ))

    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Price median',
        hovermode="x unified",
        template='plotly_dark'
    )
    
    return fig


df_historical, df_all_forecasts_arima, df_all_forecasts_prophet = load_data()
if df_historical is None:
    st.stop()

st.sidebar.title("Choose Filters")

available_models = []
if df_all_forecasts_arima is not None:
    available_models.append("ARIMA")
if df_all_forecasts_prophet is not None:
    available_models.append("Prophet")

selected_model_type = "ARIMA" 
if available_models:
    selected_model_type = st.sidebar.radio(
        "Choose forecast model:",
        options=available_models
    )
else:
    st.sidebar.error("No forecast files found!")

makes = df_historical['make_key'].unique()
selected_make = st.sidebar.selectbox("Make key:", makes)

df_make_filtered = df_historical[df_historical['make_key'] == selected_make]
models = df_make_filtered['model_key'].unique()
selected_model = st.sidebar.selectbox("Model key:", models)

df_model_filtered = df_make_filtered[df_make_filtered['model_key'] == selected_model]
age_groups = df_model_filtered['age_group'].unique()
selected_age = st.sidebar.selectbox("Age:", age_groups)

df_age_filtered = df_model_filtered[df_model_filtered['age_group'] == selected_age]
cc_groups = df_age_filtered['cc_group'].unique()
selected_cc = st.sidebar.selectbox("Cubic Capacity:", cc_groups)


filtered_historical = df_age_filtered[df_age_filtered['cc_group'] == selected_cc]
filtered_forecast = pd.DataFrame() 
active_forecast_df = None
if selected_model_type == "ARIMA" and df_all_forecasts_arima is not None:
    active_forecast_df = df_all_forecasts_arima
elif selected_model_type == "Prophet" and df_all_forecasts_prophet is not None:
    active_forecast_df = df_all_forecasts_prophet

if active_forecast_df is not None:
    filtered_forecast = active_forecast_df[
        (active_forecast_df['make_key'] == selected_make) &
        (active_forecast_df['model_key'] == selected_model) &
        (active_forecast_df['age_group'] == selected_age) &
        (active_forecast_df['cc_group'] == selected_cc)
    ]

    if selected_model_type == "Prophet" and not filtered_forecast.empty:
        filtered_forecast = filtered_forecast.rename(
            columns={
                'ds': 'forecast_date',
                'yhat': 'forecast_price',
                'yhat_lower': 'conf_low',
                'yhat_upper': 'conf_high'
            }
        )

title = f"Price forecast for: {selected_make} {selected_model} ({selected_age}, {selected_cc})"
st.title(title)

if filtered_historical.empty:
    st.warning("Not avaliable data to show.")
else:
    fig = plot_forecast_from_data(filtered_historical, filtered_forecast, title, model_name=selected_model_type)
    st.plotly_chart(fig, use_container_width=True)

    if filtered_forecast.empty and available_models:
        st.info(f"For this model forecast ({selected_model_type}) was not generated.")