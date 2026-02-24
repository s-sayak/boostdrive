from datetime import date

import joblib
import numpy as np
import plotly.express as px
import streamlit as st

import prediction_pipeline

VARIENTS = ["Base", "Middle", "Top"]

brand_model_mapping = joblib.load("artifacts/brand_model_mapping.joblib")
model_transmission_mapping = joblib.load("artifacts/model_transmission_mapping.joblib")
model_fuel_mapping = joblib.load("artifacts/model_fuel_mapping.joblib")
model_displacement_mapping = joblib.load("artifacts/model_displacement_mapping.joblib")
model_horsepower_mapping = joblib.load("artifacts/model_horsepower_mapping.joblib")
model_seats_mapping = joblib.load("artifacts/model_seats_mapping.joblib")

sellers = joblib.load("artifacts/sellers.joblib")

unfiltered_data = joblib.load("artifacts/dataframe.joblib")


def print_estimates(lower, upper):
    st.success("Valuation Successful")

    st.subheader("Estimated Value")

    st.metric(
        "estimated_value",
        value=f"\u20b9{int(lower)}\u2013\u20b9{int(upper)}",
        label_visibility="collapsed",
    )


def plot_charts(data):
    if data.empty:
        st.info("No Matching Trends Found")

    else:
        st.success("Trends Generation Successful")

        st.subheader(f"{brand} {model} Market Trends")

        figure_price_age = px.scatter(
            data,
            x="age",
            y="price",
            hover_data=[
                "odometer",
                "displacement",
                "horsepower",
                "transmission",
                "fuel",
                "seats",
                "seller",
            ],
            labels={
                "age": "Age (years)",
                "price": "Value (\u20b9)",
                "odometer": "Odometer (km)",
                "displacement": "Displacement (cc)",
                "horsepower": "Horsepower (hp)",
                "transmission": "Transmission",
                "fuel": "Fuel",
                "seats": "Seats",
                "seller": "Seller",
            },
            opacity=0.6,
            trendline="lowess",
            title="Value Versus Age",
        )
        st.plotly_chart(figure_price_age)

        figure_price_odometer = px.scatter(
            data,
            x="odometer",
            y="price",
            hover_data=[
                "age",
                "displacement",
                "horsepower",
                "transmission",
                "fuel",
                "seats",
                "seller",
            ],
            labels={
                "odometer": "Odometer (km)",
                "price": "Value (\u20b9)",
                "age": "Age (years)",
                "displacement": "Displacement (cc)",
                "horsepower": "Horsepower (hp)",
                "transmission": "Transmission",
                "fuel": "Fuel",
                "seats": "Seats",
                "seller": "Seller",
            },
            opacity=0.6,
            trendline="lowess",
            title="Value Versus Odometer",
        )
        st.plotly_chart(figure_price_odometer)

        figure_price_displacement = px.scatter(
            data,
            x="displacement",
            y="price",
            hover_data=[
                "age",
                "odometer",
                "horsepower",
                "transmission",
                "fuel",
                "seats",
                "seller",
            ],
            labels={
                "displacement": "Displacement (cc)",
                "price": "Value (\u20b9)",
                "age": "Age (years)",
                "odometer": "Odometer (km)",
                "horsepower": "Horsepower (hp)",
                "transmission": "Transmission",
                "fuel": "Fuel",
                "seats": "Seats",
                "seller": "Seller",
            },
            opacity=0.6,
            title="Value Versus Displacement",
        )
        st.plotly_chart(figure_price_displacement)

        figure_price_horsepower = px.scatter(
            data,
            x="horsepower",
            y="price",
            hover_data=[
                "age",
                "odometer",
                "displacement",
                "transmission",
                "fuel",
                "seats",
                "seller",
            ],
            labels={
                "horsepower": "Horsepower (hp)",
                "price": "Value (\u20b9)",
                "age": "Age (years)",
                "odometer": "Odometer (km)",
                "displacement": "Displacement (cc)",
                "transmission": "Transmission",
                "fuel": "Fuel",
                "seats": "Seats",
                "seller": "Seller",
            },
            opacity=0.6,
            title="Value Versus Horsepower",
        )
        st.plotly_chart(figure_price_horsepower)


st.title("BoostDrive")

st.header("Pre-owned Car Valuation & Trends")

with st.sidebar:
    st.header("Overview")

    st.markdown(
        "Provides accurate valuation estimates instantly and facilitates interactive exploration of market trends for pre-owned cars."
    )
    st.markdown(
        "Leverages eXtreme Gradient Boosting, also known as XGBoost, a high-performance and robust machine learning algorithm, to analyze market trends and captures 94% of underlying market dynamics affecting value."
    )

tab_valuation, tab_trends = st.tabs(["Valuation", "Trends"])

with tab_valuation:
    column_brand, column_model = st.columns(2)
    column_varient, column_transmission = st.columns(2)
    column_fuel, column_seats = st.columns(2)
    column_displacement, column_horsepower = st.columns(2)
    column_registration, column_odometer = st.columns(2)
    column_seller, _ = st.columns(2)

    with column_brand:
        st.subheader("Brand")

        brand = st.selectbox(
            "valuation_brand",
            options=brand_model_mapping.keys(),
            label_visibility="collapsed",
        )

    with column_model:
        st.subheader("Model")

        model = st.selectbox(
            "valuation_model",
            options=brand_model_mapping[brand],
            label_visibility="collapsed",
        )

    with column_varient:
        st.subheader("Varient")

        varient = st.selectbox(
            "valuation_varient", options=VARIENTS, label_visibility="collapsed"
        )

    with column_transmission:
        st.subheader("Transmission")

        transmission = st.selectbox(
            "valuation_transmission",
            options=model_transmission_mapping[model],
            label_visibility="collapsed",
        )

    with column_fuel:
        st.subheader("Fuel")

        fuel = st.selectbox(
            "valuation_fuel",
            options=model_fuel_mapping[model],
            label_visibility="collapsed",
        )

    with column_seats:
        st.subheader("Seats")

        seats = st.selectbox(
            "valuation_seats",
            options=model_seats_mapping[model],
            label_visibility="collapsed",
        )

    with column_displacement:
        st.subheader("Displacement (cc)")

        displacement = st.selectbox(
            "valuation_displacement",
            options=model_displacement_mapping[model],
            label_visibility="collapsed",
        )

    with column_horsepower:
        st.subheader("Horsepower (hp)")

        horsepower = st.selectbox(
            "valuation_horsepower",
            options=model_horsepower_mapping[model],
            label_visibility="collapsed",
        )

    with column_registration:
        st.subheader("Registration (year)")

        registration = st.selectbox(
            "valuation_registration",
            options=range(date.today().year, date.today().year - 16, -1),
            label_visibility="collapsed",
        )

    with column_odometer:
        st.subheader("Odometer (km)")

        if fuel == "Diesel":
            odometer_limit = 100000

        else:
            odometer_limit = 80000

        odometer = st.number_input(
            "valuation_odometer",
            min_value=500,
            max_value=odometer_limit,
            step=500,
            label_visibility="collapsed",
        )

    with column_seller:
        st.subheader("Seller")

        seller = st.selectbox(
            "valuation_seller", options=sellers, label_visibility="collapsed"
        )

    if st.button("Estimate"):
        input_data = prediction_pipeline.dataframe(
            brand,
            model,
            transmission,
            fuel,
            seller,
            date.today().year - registration,
            odometer,
            displacement,
            horsepower,
            seats,
        )

        prediction = prediction_pipeline.predict(input_data)

        if varient == "Base":
            prediction_lower = prediction[0] - 0.1 * prediction[0]
            prediction_upper = prediction[0] + 0.1 * prediction[0]

            print_estimates(prediction_lower, prediction_upper)

        elif varient == "Middle":
            prediction_lower = prediction[1] - 0.1 * prediction[1]
            prediction_upper = prediction[1] + 0.1 * prediction[1]

            print_estimates(prediction_lower, prediction_upper)

        else:
            prediction_lower = prediction[2] - 0.1 * prediction[2]
            prediction_upper = prediction[2] + 0.1 * prediction[2]

            print_estimates(prediction_lower, prediction_upper)

with tab_trends:
    column_brand, column_model = st.columns(2)
    column_displacement, column_horsepower = st.columns(2)
    column_age, column_odometer = st.columns(2)

    with column_brand:
        st.subheader("Brand")

        brand = st.selectbox(
            "trends_brand",
            options=brand_model_mapping.keys(),
            label_visibility="collapsed",
        )

    with column_model:
        st.subheader("Model")

        model = st.selectbox(
            "trends_model",
            options=brand_model_mapping[brand],
            label_visibility="collapsed",
        )

    with column_displacement:
        st.subheader("Displacement (cc)")

        displacements = model_displacement_mapping[model]

        if len(displacements) == 1:
            displacement_lower, displacement_upper = st.slider(
                "trends_displacement",
                min_value=displacements[0],
                max_value=displacements[0] + 1,
                value=(displacements[0], displacements[0] + 1),
                disabled=True,
                label_visibility="collapsed",
            )

        else:
            displacement_lower, displacement_upper = st.slider(
                "trends_displacement",
                min_value=displacements[0],
                max_value=displacements[-1],
                value=(displacements[0], displacements[-1]),
                label_visibility="collapsed",
            )

    with column_horsepower:
        st.subheader("Horsepower (hp)")

        horsepowers = model_horsepower_mapping[model]

        if len(horsepowers) == 1:
            horsepower_lower, horsepower_upper = st.slider(
                "trends_horsepower",
                min_value=horsepowers[0],
                max_value=horsepowers[0] + 1,
                value=(horsepowers[0], horsepowers[0] + 1),
                disabled=True,
                label_visibility="collapsed",
            )

        else:
            horsepower_lower, horsepower_upper = st.slider(
                "trends_horsepower",
                min_value=horsepowers[0],
                max_value=horsepowers[-1],
                value=(horsepowers[0], horsepowers[-1]),
                label_visibility="collapsed",
            )

    with column_age:
        st.subheader("Age (years)")

        age_lower, age_upper = st.slider(
            "trends_age",
            min_value=0,
            max_value=15,
            value=(0, 15),
            label_visibility="collapsed",
        )

    with column_odometer:
        st.subheader("Odometer (km)")

        odometer_lower, odometer_upper = st.slider(
            "trends_odometer",
            min_value=500,
            max_value=100000,
            value=(500, 100000),
            step=500,
            label_visibility="collapsed",
        )

    filtered_data = unfiltered_data[
        (unfiltered_data["brand"] == brand)
        & (unfiltered_data["model"] == model)
        & (unfiltered_data["age"] >= age_lower)
        & (unfiltered_data["age"] <= age_upper)
        & (unfiltered_data["odometer"] >= odometer_lower)
        & (unfiltered_data["odometer"] <= odometer_upper)
        & (unfiltered_data["displacement"] >= displacement_lower)
        & (unfiltered_data["displacement"] <= displacement_upper)
        & (unfiltered_data["horsepower"] >= horsepower_lower)
        & (unfiltered_data["horsepower"] <= horsepower_upper)
    ]

    if st.button("Explore"):
        plot_charts(filtered_data)
