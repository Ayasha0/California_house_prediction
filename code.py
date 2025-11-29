import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print(" Loading dataset...")
data = pd.read_csv('housing.csv')

print("\n Initial Data Info:")
data.info()

print("\n Dropping NA values...")
data.dropna(inplace=True)

print("\n New Shape After Dropping NA:", data.shape)
print("\n Updated Info:")
data.info()

from sklearn.model_selection import train_test_split

print("\n Splitting data into x and y...")
x = data.drop('median_house_value', axis=1)
y = data['median_house_value']

print("x shape:", x.shape)
print("y shape:", y.shape)

print("\n Performing train-test split...")
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

print("x_train:", x_train.shape)
print("x_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

train_data = x_train.join(y_train)
print("\n Train data sample:")
print(train_data.head())

print("\n Plotting initial histograms...")
train_data.hist()
plt.show()

print("\n Computing numeric correlations...")
numeric_df = train_data.drop('ocean_proximity', axis=1)
print(numeric_df.corr())

plt.figure(figsize=(10, 10))
sns.heatmap(numeric_df.corr(), annot=True)
plt.show()

print("\n Applying log transformations...")
train_data['total_rooms'] = np.log(train_data['total_rooms'] + 1)
train_data['total_bedrooms'] = np.log(train_data['total_bedrooms'] + 1)
train_data['population'] = np.log(train_data['population'] + 1)
train_data['households'] = np.log(train_data['households'] + 1)

print("\n Plotting transformed histograms...")
train_data.hist()
plt.show()

print("\n Ocean proximity value counts:")
print(train_data.ocean_proximity.value_counts())

print("\n Applying One Hot Encoding...")
train_data = train_data.join(pd.get_dummies(train_data.ocean_proximity)).drop('ocean_proximity', axis=1)

print("\n Correlation heatmap after encoding:")
plt.figure(figsize=(15, 10))
sns.heatmap(train_data.corr(), annot=True)
plt.show()

print("\n Scatterplot latitude vs longitude...")
plt.figure(figsize=(15, 10))
sns.scatterplot(x='latitude', y='longitude', data=train_data,
                hue='median_house_value', palette='coolwarm')
plt.show()

print("\n Creating new features...")
train_data['bedroom_ratio'] = train_data['total_bedrooms'] / train_data['total_rooms']
train_data['household_rooms'] = train_data['total_rooms'] / train_data['households']

print("\n Correlation heatmap with new features:")
plt.figure(figsize=(15, 10))
sns.heatmap(train_data.corr(), annot=True)
plt.show()

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

print("\n Scaling features...")
scaler = StandardScaler()

x_train, y_train = train_data.drop('median_house_value', axis=1), train_data['median_house_value']
x_train = scaler.fit_transform(x_train)

print("\n Training Linear Regression model...")
reg = LinearRegression()
reg.fit(x_train, y_train)

print("✔ Linear Regression model trained!")

test_data = x_test.join(y_test)

print("\n Applying log transforms to test data...")
test_data['total_rooms'] = np.log(test_data['total_rooms'] + 1)
test_data['total_bedrooms'] = np.log(test_data['total_bedrooms'] + 1)
test_data['population'] = np.log(test_data['population'] + 1)
test_data['households'] = np.log(test_data['households'] + 1)

print("\n One Hot Encoding for test data...")
test_data = test_data.join(pd.get_dummies(test_data.ocean_proximity)).drop('ocean_proximity', axis=1)

print("\n Creating test features...")
test_data['bedroom_ratio'] = test_data['total_bedrooms'] / test_data['total_rooms']
test_data['household_rooms'] = test_data['total_rooms'] / test_data['households']

x_test, y_test = test_data.drop('median_house_value', axis=1), test_data['median_house_value']

print("\n Scaling test data...")
x_test = scaler.transform(x_test)

print("\n Linear Regression R² Score:")
print(reg.score(x_test, y_test))

from sklearn.ensemble import RandomForestRegressor

print("\n Training Random Forest...")
rf = RandomForestRegressor()
rf.fit(x_train, y_train)

print("✔ Random Forest trained!")
print("\n Random Forest R² Score:")
print(rf.score(x_test, y_test))

from sklearn.model_selection import GridSearchCV

print("\n Starting Grid Search...")
param_grid = {
    'n_estimators': [3, 10, 30],
    'max_features': [2, 4, 6, 8],
    'min_samples_split': [2, 3, 4]
}

grid_search = GridSearchCV(estimator=rf,
                           param_grid=param_grid,
                           cv=5,
                           scoring='neg_mean_squared_error',
                           return_train_score=True,
                           verbose=1)

grid_search.fit(x_train, y_train)

print("\n Best parameters found:")
print(grid_search.best_params_)

best_rf = grid_search.best_estimator_

print("\n Best Random Forest R² Score:")
print(best_rf.score(x_test, y_test))
