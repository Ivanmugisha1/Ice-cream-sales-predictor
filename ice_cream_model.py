# Step 1: import frameworks and libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Step 2: a tiny made-up dataset of 10 days
# X = temperature outside (°C), the input
# y = number of ice creams sold, the output
temperature = [12, 15, 18, 20, 22, 25, 27, 30, 32, 35]
ice_creams_sold = [18, 24, 31, 38, 45, 57, 66, 78, 88, 105]

X = np.array(temperature).reshape(-1, 1)
y = np.array(ice_creams_sold)

# Step 3: split into training data (the model learns from it)
# and testing data (we check the model on days it has never seen)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

print(f"Learned line: sales = {model.coef_[0]:.2f} x temperature {model.intercept_:+.2f}")
print(f"Each extra 1°C sells about {model.coef_[0]:.1f} more ice creams")

# Step 5: evaluate with mean squared error on the test set
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean squared error on test data: {mse:.2f}")
print(f"Typical error: about {np.sqrt(mse):.1f} ice creams per day")

for temp, actual, pred in zip(X_test.ravel(), y_test, y_pred):
    print(f"  {temp}°C: sold {actual}, model predicted {pred:.0f}")

# Step 6: use the model on a new day
new_temp = 30
print(f"Prediction for {new_temp}°C: {model.predict([[new_temp]])[0]:.0f} ice creams")

# Step 7: visualise the results
plt.scatter(X_train, y_train, color="tab:blue", label="Training data")
plt.scatter(X_test, y_test, color="tab:orange", label="Test data")
line_x = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(line_x, model.predict(line_x), color="tab:red", label="Model (best-fit line)")
plt.xlabel("Temperature (°C)")
plt.ylabel("Ice creams sold")
plt.title("Ice cream sales vs temperature")
plt.legend()
plt.savefig("ice_cream_model.png", dpi=120, bbox_inches="tight")
plt.show()
