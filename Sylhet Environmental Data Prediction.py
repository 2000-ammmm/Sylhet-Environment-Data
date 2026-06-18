#Imporing the libraries 
import pandas as pd
import matplotlib.pyplot as plt 
import numpy as np 
from ydata_profiling import ProfileReport

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn import set_config
import seaborn as sns

from sklearn.preprocessing import KBinsDiscretizer
import scipy.stats as stats
from sklearn.model_selection import cross_val_score


#Importing the dataset 
df = pd.read_excel(('E:/Python Practice/Data Sets/Sylhet Environmental Condition/Sylhet Master Environmental Data.xlsx'))
print(df.columns)
#Profiling the dataset 
pro = ProfileReport(df)
html = 'E:\Python Practice\Report Overview\Sylhet_Data.html'
# pro.to_file(html)




#Plot The Graphs 
plt.figure(figsize=(10, 6))
plt.plot(df['Month_num'], df['Total_CO_month(mol/m^2)'])
plt.xlabel('Month_num')
plt.ylabel('Total_CO_month(mol/m^2)')
plt.title('CO')
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(df['Month_num'], df['Total_precipitation_month(mm)'])
plt.xlabel('Month_num')
plt.ylabel('Total_precipitation_month(mm)')
plt.title('Rainfall')
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(df['Month_num'], df['Total_SO2_month(mol/m^2)'])
plt.xlabel('Month_num')
plt.ylabel('Total_SO2_month(mol/m^2)')
plt.title('SO2')
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(df['Month_num'], df['Total_temp_month'])
plt.xlabel('Month_num')
plt.ylabel('Total_temp_month')
plt.title('Temp')
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(df['Month_num'], df['Total_veg_area'])
plt.xlabel('Month_num')
plt.ylabel('Total_veg_area')
plt.title('Veg')
plt.grid(True)
plt.show()


plt.figure(figsize=(12, 8))

# # Plot all lines on the same graph
# plt.plot(df['Month_num'], df['Total_CO_month(mol/m^2)'], label='CO', marker='o', linewidth=2)
# plt.plot(df['Month_num'], df['Total_precipitation_month(mm)'], label='Rainfall', marker='s', linewidth=2)
# plt.plot(df['Month_num'], df['Total_SO2_month(mol/m^2)'], label='SO2', marker='^', linewidth=2)
# plt.plot(df['Month_num'], df['Total_temp_month'], label='Temperature', marker='d', linewidth=2)
# plt.plot(df['Month_num'], df['Total_veg_area'], label='Vegetation', marker='v', linewidth=2)

# plt.xlabel('Month Number')
# plt.ylabel('Values')
# plt.title('All Variables Over Time')
# plt.legend()
# plt.grid(True)
# plt.show()


# Making the dataset 
from sklearn.model_selection import train_test_split

X = df.drop(['Total_temp_month','Start Date', 'End Date'],axis=1)
Y = df['Total_temp_month']

X_train,X_test,Y_train,Y_test =train_test_split(X,
                                                Y,
                                                test_size=0.1,
                                                train_size=0.9,
                                                random_state=42)





# Setting the X 

# Co

# MinMax Scaler
from sklearn.preprocessing import MinMaxScaler
f1 =MinMaxScaler(feature_range=(1,10))  

X_train_co1 = f1.fit_transform(X_train[['Total_CO_month(mol/m^2)']])
X_test_co1 = f1.transform(X_test[['Total_CO_month(mol/m^2)']])




# Precipitation

# MinMax Scaler
X_train_rain_1 = f1.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_1 = f1.transform(X_test[['Total_precipitation_month(mm)']])


# Standard Scaler
from sklearn.preprocessing import StandardScaler
f2 = StandardScaler()

X_train_rain_2 = f2.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_2 = f2.transform(X_test[['Total_precipitation_month(mm)']])


# Function Transformation Log
from sklearn.preprocessing import FunctionTransformer
f3 = FunctionTransformer(func=np.log1p)

X_train_rain_3 = f3.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_3 = f3.transform(X_test[['Total_precipitation_month(mm)']])


# Function Transformation Root
from sklearn.preprocessing import FunctionTransformer
f4 = FunctionTransformer(func=np.sqrt)

X_train_rain_4 = f4.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_4= f4.transform(X_test[['Total_precipitation_month(mm)']])


# Function Transformation Reciprocal
from sklearn.preprocessing import FunctionTransformer
f5 = FunctionTransformer(func=np.reciprocal)

X_train_rain_5 = f5.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_5= f5.transform(X_test[['Total_precipitation_month(mm)']])

# Function Transformation Square Transformation
from sklearn.preprocessing import FunctionTransformer
f6 = FunctionTransformer(func=np.square)

X_train_rain_6 = f6.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_6= f6.transform(X_test[['Total_precipitation_month(mm)']])

# Function Transformation Cube Root
from sklearn.preprocessing import FunctionTransformer
f7= FunctionTransformer(func=lambda x: np.cbrt(x))

X_train_rain_7 = f7.fit_transform(X_train[['Total_precipitation_month(mm)']])
X_test_rain_7= f7.transform(X_test[['Total_precipitation_month(mm)']])


# Check best transformation for Rain fall

from scipy.stats import skew


# Helper function to flatten any array-like object
def flatten_array(arr):
    if isinstance(arr, np.ndarray):
        return arr.flatten()
    else:  # DataFrame or Series
        return arr.values.flatten()

# Calculate skewness for all rainfall transformations
original_skew = skew(X_train[['Total_precipitation_month(mm)']]['Total_precipitation_month(mm)'])
minmax_skew = skew(flatten_array(X_train_rain_1))
standard_skew = skew(flatten_array(X_train_rain_2))
log1p_skew = skew(flatten_array(X_train_rain_3))
sqrt_skew = skew(flatten_array(X_train_rain_4))
reciprocal_skew = skew(flatten_array(X_train_rain_5))
square_skew = skew(flatten_array(X_train_rain_6))
cbrt_skew = skew(flatten_array(X_train_rain_7))

# Create DataFrame
skewness_df = pd.DataFrame({
    'Transformation': ['Original', 'MinMaxScaler(1-10)', 'StandardScaler', 'Log1p', 'sqrt', 'reciprocal', 'square', 'cbrt'],
    'Skewness': [original_skew, minmax_skew, standard_skew, log1p_skew, sqrt_skew, reciprocal_skew, square_skew, cbrt_skew],
    'Abs_Skewness': [abs(original_skew), abs(minmax_skew), abs(standard_skew), abs(log1p_skew), abs(sqrt_skew), abs(reciprocal_skew), abs(square_skew), abs(cbrt_skew)]
})

# Sort by absolute skewness (closest to zero)
skewness_df = skewness_df.sort_values('Abs_Skewness')

print("Skewness for all rainfall transformations:")
print(skewness_df.to_string(index=False))
print()
print(f"Best transformation (closest to zero skewness): {skewness_df['Transformation'].iloc[0]}")
print(f"Skewness value: {skewness_df['Skewness'].iloc[0]}")

# For logistic regression, use the best transformation
best_transformation = skewness_df['Transformation'].iloc[0]




#SO2

# Yeo_Johnson 
from sklearn.preprocessing import PowerTransformer
f8 = PowerTransformer(method='yeo-johnson')

X_train_so_1= f8.fit_transform(X_train[['Total_SO2_month(mol/m^2)']])
X_test_so_1= f8.transform(X_test[['Total_SO2_month(mol/m^2)']])

# Standard Scaler

X_train_so_2 = f2.fit_transform(X_train[['Total_SO2_month(mol/m^2)']])
X_test_so_2= f2.transform(X_test[['Total_SO2_month(mol/m^2)']])


# Check best transformation for SO2 - Calculate Skewness

# Calculate skewness for all SO2 transformations
original_so2_skew = skew(X_train[['Total_SO2_month(mol/m^2)']]['Total_SO2_month(mol/m^2)'])
yeo_johnson_skew = skew(np.array(X_train_so_1).flatten())
standard_so2_skew = skew(np.array(X_train_so_2).flatten())

# Create DataFrame
so2_skewness_df = pd.DataFrame({
    'Transformation': ['Original', 'Yeo-Johnson', 'StandardScaler'],
    'Skewness': [original_so2_skew, yeo_johnson_skew, standard_so2_skew],
    'Abs_Skewness': [abs(original_so2_skew), abs(yeo_johnson_skew), abs(standard_so2_skew)]
})

# Sort by absolute skewness (closest to zero)
so2_skewness_df = so2_skewness_df.sort_values('Abs_Skewness')

print("Skewness for all SO2 transformations:")
print(so2_skewness_df.to_string(index=False))
print()
print(f"Best transformation (closest to zero skewness): {so2_skewness_df['Transformation'].iloc[0]}")
print(f"Skewness value: {so2_skewness_df['Skewness'].iloc[0]}")

# For logistic regression, use the best transformation
best_so2_transformation = so2_skewness_df['Transformation'].iloc[0]





# Veg Area

# MinMax Scaler
X_train_veg_1 = f1.fit_transform(X_train[['Total_veg_area']])
X_test_veg_1 = f1.transform(X_test[['Total_veg_area']])


# Standard Scaler
X_train_veg_2 = f2.fit_transform(X_train[['Total_veg_area']])
X_test_veg_2 = f2.transform(X_test[['Total_veg_area']])


# Function Transformation Log
X_train_veg_3 = f3.fit_transform(X_train[['Total_veg_area']])
X_test_veg_3 = f3.transform(X_test[['Total_veg_area']])


# Function Transformation Root
X_train_veg_4 = f4.fit_transform(X_train[['Total_veg_area']])
X_test_veg_4= f4.transform(X_test[['Total_veg_area']])


# Function Transformation Reciprocal
X_train_veg_5 = f5.fit_transform(X_train[['Total_veg_area']])
X_test_veg_5= f5.transform(X_test[['Total_veg_area']])

# Function Transformation Square Transformation
X_train_veg_6 = f6.fit_transform(X_train[['Total_veg_area']])
X_test_veg_6= f6.transform(X_test[['Total_veg_area']])

# Function Transformation Cube Root
X_train_veg_7 = f7.fit_transform(X_train[['Total_veg_area']])
X_test_veg_7= f7.transform(X_test[['Total_veg_area']])


# Check best transformation for Total_veg_area - Calculate Skewness

# Calculate skewness for all vegetation area transformations
original_veg_skew = skew(X_train[['Total_veg_area']]['Total_veg_area'])
veg_minmax_skew = skew(np.array(X_train_veg_1).flatten())
veg_standard_skew = skew(np.array(X_train_veg_2).flatten())
veg_log_skew = skew(np.array(X_train_veg_3).flatten())
veg_sqrt_skew = skew(np.array(X_train_veg_4).flatten())
veg_reciprocal_skew = skew(np.array(X_train_veg_5).flatten())
veg_square_skew = skew(np.array(X_train_veg_6).flatten())
veg_cbrt_skew = skew(np.array(X_train_veg_7).flatten())

# Create DataFrame
veg_skewness_df = pd.DataFrame({
    'Transformation': ['Original', 'MinMaxScaler(1-10)', 'StandardScaler', 'Log1p', 'sqrt', 'reciprocal', 'square', 'cbrt'],
    'Skewness': [original_veg_skew, veg_minmax_skew, veg_standard_skew, veg_log_skew, veg_sqrt_skew, veg_reciprocal_skew, veg_square_skew, veg_cbrt_skew],
    'Abs_Skewness': [abs(original_veg_skew), abs(veg_minmax_skew), abs(veg_standard_skew), abs(veg_log_skew), abs(veg_sqrt_skew), abs(veg_reciprocal_skew), abs(veg_square_skew), abs(veg_cbrt_skew)]
})

# Sort by absolute skewness (closest to zero)
veg_skewness_df = veg_skewness_df.sort_values('Abs_Skewness')

print("Skewness for all vegetation area transformations:")
print(veg_skewness_df.to_string(index=False))
print()
print(f"Best transformation (closest to zero skewness): {veg_skewness_df['Transformation'].iloc[0]}")
print(f"Skewness value: {veg_skewness_df['Skewness'].iloc[0]}")

# For logistic regression, use the best transformation
best_veg_transformation = veg_skewness_df['Transformation'].iloc[0]



# Merging all the independent variables

# Rainfall sqrt, so yeo johnson, veg original, co minmax  

X_train_final = np.concatenate((X_train_co1,
                                X_train_rain_4,
                                X_train_so_1,
                                X_train_veg_1),
                               axis=1)

X_test_final = np.concatenate((X_test_co1,
                                X_test_rain_4,
                                X_test_so_1,
                                X_test_veg_1),
                               axis=1)


# Linear Regression 
from sklearn.linear_model import LinearRegression
al = LinearRegression()

# Train
al.fit(X_train_final,Y_train)

# Prediction
pred = al.predict(X_test_final)

from sklearn.metrics import r2_score
accuracy  = r2_score(Y_test, pred)

print('Linear Regression: ',accuracy)








