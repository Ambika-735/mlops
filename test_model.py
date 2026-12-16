import joblib
import pandas as pd


# Load the model saved inside the Docker image.
model = joblib.load("model.pkl")

# Predict a price for a sample house.
sample = pd.DataFrame(
    {
        "area": [1500],
        "bedrooms": [3],
        "age": [5],
    }
)
prediction = float(model.predict(sample)[0])

print("Test prediction: Rs.", format(prediction, ",.2f"))

# Fail the test if the model returns an invalid price.
assert prediction > 0, "Predicted price must be positive"
print("Model test passed.")
