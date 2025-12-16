
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#load data
data = pd.read_csv("data.csv")

X = data[["area_sqft", "distance_cbd_km", "bhk"]].values
y = data["rent"].values
m = len(y)
#cost func
def compute_cost(X, y, w, b):
    m = len(y)
    predictions = X.dot(w) + b
    cost = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
    return cost

#gradient descent
def gradient_descent(X, y, w, b, alpha, iterations):
    m = len(y)
    cost_history = []

    for _ in range(iterations):
        predictions = X.dot(w) + b

        dw = (1 / m) * X.T.dot(predictions - y)
        db = (1 / m) * np.sum(predictions - y)
        w = w - alpha * dw
        b = b - alpha * db
        cost = compute_cost(X, y, w, b)
        cost_history.append(cost)

    return w, b, cost_history

w = np.zeros(X.shape[1])
b = 0
alpha = 0.00000001
iterations = 100

w, b, cost_history = gradient_descent(X, y, w, b, alpha, iterations)

plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Without Feature Scaling")
plt.show()

#feature scaling
X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)

w = np.zeros(X_scaled.shape[1])
b = 0
alpha = 0.01
iterations = 200

w, b, cost_history = gradient_descent(X_scaled, y, w, b, alpha, iterations)
plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("With Feature Scaling")
plt.show()

#prediction
test_house = np.array([1200, 5, 3])
test_house_scaled = (test_house - X.mean(axis=0)) / X.std(axis=0)
predicted_rent = test_house_scaled.dot(w) + b
print(f"Predicted Rent: ₹{int(predicted_rent)}")

print(" House Rent Prediction")

area = float(input("Area(sqft) "))
distance = float(input("Distance(km) "))
bhk = int(input("Num of bedrooms(BHK): "))

user_house = np.array([area, distance, bhk])


user_house_scaled = (user_house - X.mean(axis=0)) / X.std(axis=0)
predicted_rent = user_house_scaled.dot(w) + b
print(f"\nEstimated Monthly Rent: ₹{int(predicted_rent)}")
