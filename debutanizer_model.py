# Load Libraries
import pandas as pd 
import kennard_stone as ks
import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Data
df = pd.read_csv('debutanizer_data.csv')

# Train Test Split
X_train, X_test, y_train, y_test = ks.train_test_split(df.drop('y', axis=1), df['y'], test_size=0.5)

# Statistical Models
# Linear Regression (MLR)
lr = LinearRegression()
lr.fit(X_train, y_train)
print("MLR Coefficients:", lr.coef_)
print("MLR Intercept:", lr.intercept_)

# Principal Component Regression (PCR)
scaler = StandardScaler()
X_train_scale = scaler.fit_transform(X_train)
X_test_scale = scaler.transform(X_test)

# Determine number of principal components to use
pca_all = PCA()
pca_all.fit(X_train_scale)
print("Eigenvalues:", pca_all.explained_variance_)
print("Percent of eigenvalue:", pca_all.explained_variance_ratio_)
print("Cumulative percent of eigenvalue:", pca_all.explained_variance_ratio_.cumsum())

pca = PCA(n_components=5)  # Choose number of components based >95% cumulative percent of eigenvalue
pca.fit(X_train_scale)
X_train_pca = pca.transform(X_train_scale)
X_test_pca = pca.transform(X_test_scale)

lr_pcr = LinearRegression()
lr_pcr.fit(X_train_pca, y_train)
print("PCR Coefficients:", lr_pcr.coef_)
print("PCR Intercept:", lr_pcr.intercept_)

#ANN Model (MLPRegressor)
ann = MLPRegressor(hidden_layer_sizes=(10, 10), activation='relu', solver='lbfgs', max_iter=5000)
ann.fit(X_train_scale, y_train)

predictions = {"MLR": lr.predict(X_test),
               "PCR": lr_pcr.predict(X_test_pca),
               "ANN": ann.predict(X_test_scale)}


#Calculate performance metrics
results = []
for model_name, y_pred in predictions.items():
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    r = np.corrcoef(y_test, y_pred)[0, 1]
    results.append({"Model": model_name, "MAE": mae, "RMSE": rmse, "R": r, "R2": r2})

#Display performance metrics as a DataFrame
results_df = pd.DataFrame(results).set_index('Model')
print(results_df.round(4))

#Calculate MAE and  show Box Plot
errors = [
    np.abs(y_test - predictions["MLR"]),
    np.abs(y_test - predictions["PCR"]),
    np.abs(y_test - predictions["ANN"])]

plt.boxplot(errors, labels=["MLR", "PCR", "ANN"])
plt.title("Absolute Prediction Errors")
plt.ylabel("Absolute Error")
plt.xlabel("Model")
plt.show()


# Plot eigenvalues
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(pca_all.explained_variance_)+1), pca_all.explained_variance_, marker='o')
plt.title('SCREE plot of Eigenvalues')
plt.xlabel('Principal Components')
plt.ylabel('Eigenvalues')
plt.xticks(range(1, 8), ["PC1", "PC2", "PC3", "PC4", "PC5", "PC6", "PC7"])
plt.yticks(np.arange(0, 4, step=0.5))
plt.show()