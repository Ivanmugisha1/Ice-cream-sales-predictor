# Ice Cream Sales Predictor

A simple linear regression model that predicts how many ice creams a shop sells based on the temperature outside. I built it to practise the basic machine learning workflow: preparing data, splitting it into training and test sets, training a model, evaluating it and visualising the results.

![Ice cream sales vs temperature](ice_cream_model.png)

## Data

The dataset is small and made up for learning purposes: 10 days, each with a temperature (°C) and the number of ice creams sold. Temperature is the input (X) and sales are the output (y).

## Method

- Split the data into 80% training and 20% test data
- Trained a `LinearRegression` model from scikit-learn on the training set
- Evaluated it on the test set with mean squared error (MSE)
- Plotted the training data, test data and the fitted line

## Results

The model learned this line:

```
sales = 3.82 × temperature − 35.54
```

Each extra degree brings about 4 more ice cream sales.

| Temperature | Actual sales | Predicted sales |
| --- | --- | --- |
| 32°C | 88 | 87 |
| 15°C | 24 | 22 |

- Mean squared error on the test set: 3.22
- Root mean squared error: about 1.8 ice creams per day
- Prediction for a 30°C day: 79 ice creams

## Limitations

- Sales rise faster on hotter days, so the data curves slightly upwards. A straight line underestimates sales at both ends (12°C and 35°C) and overestimates them in the middle. A polynomial regression could capture this curve better.
- With only 10 data points and 2 test days, the error depends heavily on which days end up in the test set.
- The model is only reliable within the 12–35°C range it was trained on. Below about 9°C the line would predict negative sales.
- Real sales depend on more than temperature, such as weekends, holidays, location and opening hours. Adding these would turn it into a multiple linear regression model.

## Running it

```
pip install -r requirements.txt
python ice_cream_model.py
```

## Tools

Python, NumPy, scikit-learn, Matplotlib
