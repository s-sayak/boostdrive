import joblib
import numpy as np
import pandas as pd

feature_names = joblib.load("artifacts/feature_names.joblib")

model = joblib.load("artifacts/xgbregressor_quantiles.joblib")


def dataframe(
    brand,
    model,
    transmission,
    fuel,
    seller,
    age,
    odometer,
    displacement,
    horsepower,
    seats,
):
    data = pd.DataFrame(0, index=range(1), columns=feature_names)

    data[
        [
            f"brand_{brand}",
            f"model_{model}",
            f"transmission_{transmission}",
            f"fuel_{fuel}",
            f"seller_{seller}",
        ]
    ] = 1
    data[["age", "odometer", "displacement", "horsepower", "seats"]] = (
        np.log1p(age),
        np.log1p(odometer),
        np.log1p(displacement),
        np.log1p(horsepower),
        seats,
    )

    return data


def predict(data):
    prediction = [
        model.predict(data)[0][0],
        model.predict(data)[0][1],
        model.predict(data)[0][2],
    ]

    prediction = np.expm1(prediction)
    prediction = np.abs(prediction)

    prediction.sort()

    return prediction
