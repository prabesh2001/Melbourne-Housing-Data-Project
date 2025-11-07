
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
df = pd.read_csv('melb_data - Copy.csv')

# 1. Describe dataset
source = 'Melbourne property sales data'
variables = df.columns.tolist()
target_variable = 'Price'
missing_before = df.isnull().sum() / len(df)
data_types = df.dtypes

print('Dataset Description:')
print('Source:', source)
print('Variables:', variables)
print('Target Variable:', target_variable)
print('Missing Values Before Treatment:', missing_before)
print('Data Types:', data_types)

# 2. Missing data treatment
numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_cols = df.select_dtypes(include='object').columns.tolist()

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

missing_after = df.isnull().sum() / len(df)
print('Missing Values After Treatment:', missing_after)

# 3. Visualizations
plt.figure(figsize=(8,4))
sns.histplot(df['Price'], bins=50, kde=True)
plt.title('Price Distribution')
plt.savefig('vis_price_dist.png')
plt.close()

plt.figure(figsize=(12,8))
numeric_df = df[numerical_cols]
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('vis_correlation_heatmap.png')
plt.close()

sns.pairplot(df[['Rooms', 'Price', 'Landsize', 'BuildingArea', 'YearBuilt']])
plt.savefig('vis_pairwise_plot.png')
plt.close()

try:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    plt.figure(figsize=(10,5))
    df.set_index('Date', inplace=False)
    df['Price'].resample('M', on='Date').mean().plot()
    plt.title('Average Price Over Time (Monthly)')
    plt.savefig('vis_price_over_time.png')
    plt.close()
except Exception as e:
    print('Date parsing or plotting failed:', e)

plt.figure(figsize=(10,5))
sns.boxplot(x='Type', y='Price', data=df)
plt.title('Price by Property Type')
plt.savefig('vis_price_by_type.png')
plt.close()

# 4. Feature transformation

# Log transformations

df['Landsize_log'] = np.log1p(df['Landsize'])
df['Price_log'] = np.log1p(df['Price'])

# Encode categorical
label_encoders = {}
for col in ['Suburb', 'Type', 'Method', 'SellerG', 'Regionname', 'CouncilArea']:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Scaling numeric features
scaler = StandardScaler()
numeric_features = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize', 'BuildingArea', 'YearBuilt']
df[numeric_features] = scaler.fit_transform(df[numeric_features])

# Diagnostics plot
plt.figure(figsize=(6,4))
sns.histplot(df['Price_log'], bins=50, kde=True)
plt.title('Log-Transformed Price Distribution')
plt.savefig('vis_price_log_dist.png')
plt.close()

# Save cleaned dataset

df.to_csv('melb_data_cleaned.csv', index=False)

print('Cleaned dataset saved as melb_data_cleaned.csv')
