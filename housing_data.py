import numpy as np
import pandas as pd


def load_data():
    """Generate and return 100 synthetic housing records."""
    np.random.seed(42)

    area = np.random.randint(600, 3001, size=100)
    bedrooms = np.random.randint(1, 6, size=100)
    age = np.random.randint(1, 30, size=100)
    noise = np.random.uniform(-20000, 20000, size=100)

    price = 2000 * area + 50000 * bedrooms - 10000 * age + noise

    return pd.DataFrame(
        {
            "area": area,
            "bedrooms": bedrooms,
            "age": age,
            "price": price,
        }
    )


if __name__ == "__main__":
    houses = load_data()
    print(houses.head())
