import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from housing_data import load_data


def main():
    # Load the dataset and separate features from the target.
    data = load_data()
    features = data[["area", "bedrooms", "age"]]
    target = data["price"]

    # Reserve 20% of the records for testing.
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    # Fit the linear regression model using the training data.
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save the trained model in the current directory.
    joblib.dump(model, "model.pkl")
    print("Model trained and saved successfully as model.pkl")


if __name__ == "__main__":
    main()
