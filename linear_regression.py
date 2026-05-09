import numpy as np 
import pandas as pd  
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
     train_test_split,
     cross_val_score
)
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
     mean_absolute_error,
     mean_squared_error,
     r2_score
)
# read csv file or load the dataset 
df = pd.read_csv("/Users/admin/Downloads/cardekho.csv")
#print(f"Data is : {df}")

# basic information about data
print("\n*************** show first 5 rows ***************")
print(df.head())
 
print("\n******************* Technical information of Dataset  ****************")
print(df.info()) 

print("\n****************** Descriptive Statistics *********************")
print(df.describe())
print("\n*************** find missing values ******************")
print(df.isnull().sum())
 
print("\n******************* Columns name *******************")
print(df.columns)

# define feature and target
X = df.drop("selling_price",axis = 1) 
y = df["selling_price"]
# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=123
)
 # Separate Numerical and Categorical Columns
num_cols = X_train.select_dtypes(include =['int64',"float64"]).columns
cat_cols = X_train.select_dtypes(include = ["object"]).columns
print("\nNumerical columns :")
print(num_cols)
print("\nCategorical columns : ")
print(cat_cols)

# Handle Missing Values Manually
## Numerical columns -> fill with mean
for col in num_cols:
    X_train[col] = X_train[col].fillna(X_train[col].mean())
    X_test[col] = X_test[col].fillna(X_test[col].mean())

    # Categorical columns -> fill with mode
for col in cat_cols:
    X_train[col] = X_train[col].fillna(X_train[col].mode())
    X_test[col] = X_test[col].fillna(X_test[col].mode())

# OneHotEncoder
encoder = OneHotEncoder(handle_unknown="ignore",sparse_output=False)

# Fit and transform training categorical data
X_train_cat = encoder.fit_transform(X_train[cat_cols])

# Transform testing categorical data
X_test_cat = encoder.transform(X_test[cat_cols])

# Convert encoded arrays to DataFrame
X_train_cat = pd.DataFrame(X_train_cat,columns = encoder.get_feature_names_out(cat_cols))
X_test_cat = pd.DataFrame(X_test_cat,columns= encoder.get_feature_names_out(cat_cols))

# Reset index before concatenation
X_train_num = X_train[num_cols].reset_index(drop = True)
X_test_num = X_test[num_cols].reset_index(drop = True)

#Standard Scaling
scaler = StandardScaler()
X_train_num = pd.DataFrame(scaler.fit_transform(X_train_num),columns = num_cols)
X_test_num = pd.DataFrame(scaler.transform(X_test_num),columns = num_cols)

# Combine Numerical + Categorical Data

X_train_final = pd.concat([X_train_num,X_train_cat],axis =1)
X_test_final = pd.concat([X_test_num,X_test_cat],axis = 1)

# Create Model
 
model = LinearRegression()
 
#  Cross Validation is applied only on training data
cv_scores = cross_val_score(model,X_train_final,y_train,cv= 5,scoring = "r2")
print("\n************************* cross validation score ************************")
print("Cross Validation is : ")
print(cv_scores)

print(f"\nAverage Cross Validation score is : {cv_scores.mean()}")

# Train Model
model.fit(X_train_final,y_train)

# predict the model 
y_pred = model.predict(X_test_final)

# Model Evaluation
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)
print("\n************************** Model Evaluaton ***********************")
print(f"Mean Absoulte Error is :{mae}")
print(f"Mean Squared Error is : {mse}")
print(f"R2 Score is :{r2}")

#Actual vs Predicted DataFrame
results = pd.DataFrame(
    { 
        "Actual Price":y_test.values,
        "Predicted Price":y_pred
    }
)
print("\n******************************* Actual Vs Predicted *****************************")
print(results.head())
 
# Visualization using Matplotlib
residuals = y_pred - y_test
plt.figure(figsize = (14,6))

plt.subplot(1,2,1)

plt.scatter( y_test, y_pred )
plt.xlabel("Actual Price",size = 10,color = 'g') 
plt.ylabel("Predicted Price",size = 10,color = 'r') 
plt.title("Actual Vs Predicted Car Prices",size = 15,color = 'b') 

# Residual Distribution plot
plt.subplot(1,2,2)

sns.histplot(
    residuals,
    kde=True
)

plt.title("Residual Distribution")

plt.xlabel("Prediction Error")

plt.ylabel("Frequency")
# Adjust spacing
plt.tight_layout()

# Show plots
plt.show()
