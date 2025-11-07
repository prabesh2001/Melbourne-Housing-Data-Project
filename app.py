import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans

# Set page config
st.set_page_config(page_title="Melbourne Property Sales Dashboard", layout="wide")

# Title
st.title("Melbourne Property Sales Data Science Project")

# Load and preprocess data
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv('melb_data - Copy.csv')

    # Missing value treatment
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    for col in numerical_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Feature transformations
    df['Landsize_log'] = np.log1p(df['Landsize'])
    df['Price_log'] = np.log1p(df['Price'])

    # Encode categoricals
    for col in ['Suburb', 'Type', 'Method', 'SellerG', 'Regionname', 'CouncilArea']:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))

    # Scale numeric features
    scaler = StandardScaler()
    numeric_features = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize', 'BuildingArea', 'YearBuilt']
    df[numeric_features] = scaler.fit_transform(df[numeric_features])

    return df

df = load_and_preprocess_data()

# Sidebar for navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Data Overview", "EDA", "OLS Regression", "Supervised ML", "Clustering", "Predictions", "Dashboard"])

if page == "Data Overview":
    st.header("Data Overview")
    st.write("Processed data shape:", df.shape)
    st.dataframe(df.head())
    st.write("Data types:")
    st.write(df.dtypes)

elif page == "EDA":
    st.header("Exploratory Data Analysis")

    # Price Distribution
    st.subheader("Price Distribution")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.histplot(df['Price'], bins=50, kde=True, ax=ax)
    plt.title('Price Distribution')
    st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    numeric_features = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize', 'BuildingArea', 'YearBuilt']
    fig, ax = plt.subplots(figsize=(12,8))
    sns.heatmap(df[numeric_features].corr(), annot=True, fmt='.2f', ax=ax)
    plt.title('Correlation Heatmap')
    st.pyplot(fig)

    # Pairplot
    st.subheader("Pairwise Plot")
    fig = sns.pairplot(df[['Rooms', 'Price', 'Landsize', 'BuildingArea', 'YearBuilt']])
    st.pyplot(fig)

    # Price by Type
    st.subheader("Price by Property Type")
    fig, ax = plt.subplots()
    sns.boxplot(x='Type', y='Price', data=df, ax=ax)
    plt.title('Price by Property Type')
    st.pyplot(fig)

elif page == "OLS Regression":
    st.header("OLS Regression")

    # Prepare data
    predictors = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize_log']
    target = 'Price_log'
    X = df[predictors]
    y = df[target]
    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const).fit()

    st.subheader("OLS Summary")
    st.text(model.summary())

    # VIF
    st.subheader("Variance Inflation Factor (VIF)")
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_const.columns
    vif_data['VIF'] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
    st.dataframe(vif_data)

elif page == "Supervised ML":
    st.header("Supervised Machine Learning")

    # Prepare data
    predictors = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize_log']
    target = 'Price_log'
    X = df[predictors]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Random Forest
    rf = RandomForestRegressor(random_state=42)
    param_grid_rf = {'n_estimators':[50, 100], 'max_depth':[5, 10, None]}
    grid_rf = GridSearchCV(rf, param_grid_rf, cv=3, scoring='neg_mean_squared_error')
    grid_rf.fit(X_train, y_train)

    # Gradient Boosting
    gb = GradientBoostingRegressor(random_state=42)
    param_grid_gb = {'n_estimators':[50, 100], 'max_depth':[3, 5]}
    grid_gb = GridSearchCV(gb, param_grid_gb, cv=3, scoring='neg_mean_squared_error')
    grid_gb.fit(X_train, y_train)

    st.subheader("Best Parameters")
    st.write("Random Forest:", grid_rf.best_params_)
    st.write("Gradient Boosting:", grid_gb.best_params_)

    # Evaluate
    models = {'Random Forest': grid_rf.best_estimator_, 'Gradient Boosting': grid_gb.best_estimator_}
    results = []
    for name, m in models.items():
        y_pred = m.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results.append({'Model': name, 'MSE': mse, 'R2': r2})

    st.subheader("Model Performance")
    st.dataframe(pd.DataFrame(results))

    # Feature Importance
    st.subheader("Feature Importance (Random Forest)")
    importances = models['Random Forest'].feature_importances_
    feature_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    st.dataframe(feature_importance_df)

elif page == "Clustering":
    st.header("K-Means Clustering")

    cluster_features = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize_log']
    X_cluster = df[cluster_features]
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_cluster)
    df['Cluster'] = clusters

    st.subheader("Cluster Distribution")
    st.write(df['Cluster'].value_counts())

    st.subheader("Cluster Centers")
    centers_df = pd.DataFrame(kmeans.cluster_centers_, columns=cluster_features)
    st.dataframe(centers_df)

elif page == "Predictions":
    st.header("Property Price Prediction")

    # Input features
    st.subheader("Enter Property Details")

    rooms = st.slider("Number of Rooms", 1, 10, 3)
    distance = st.slider("Distance to CBD (km)", 0.0, 50.0, 10.0)
    bedroom2 = st.slider("Number of Bedrooms", 1, 10, 3)
    bathroom = st.slider("Number of Bathrooms", 1, 5, 1)
    car = st.slider("Number of Car Spaces", 0, 5, 1)
    landsize = st.number_input("Landsize (sqm)", 0, 10000, 500)

    # Prepare input data for prediction (use same features as model training)
    input_data = pd.DataFrame({
        'Rooms': [rooms],
        'Distance': [distance],
        'Bedroom2': [bedroom2],
        'Bathroom': [bathroom],
        'Car': [car],
        'Landsize_log': [np.log1p(landsize)]
    })

    # Train models if not already done
    predictors = ['Rooms', 'Distance', 'Bedroom2', 'Bathroom', 'Car', 'Landsize_log']
    target = 'Price_log'
    X = df[predictors]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)

    gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)

    # Make predictions
    if st.button("Predict Price"):
        rf_pred_log = rf.predict(input_data)[0]
        gb_pred_log = gb.predict(input_data)[0]

        rf_pred = np.expm1(rf_pred_log)
        gb_pred = np.expm1(gb_pred_log)

        st.subheader("Predicted Prices")
        st.write(f"Random Forest Prediction: ${rf_pred:,.0f}")
        st.write(f"Gradient Boosting Prediction: ${gb_pred:,.0f}")
        st.write(f"Average Prediction: ${(rf_pred + gb_pred)/2:,.0f}")

elif page == "Dashboard":
    st.header("Interactive Property Dashboard")

    # Filters
    st.sidebar.subheader("Filters")
    selected_suburbs = st.sidebar.multiselect("Select Suburbs", options=df['Suburb'].unique(), default=df['Suburb'].unique()[:5])
    selected_types = st.sidebar.multiselect("Select Property Types", options=df['Type'].unique(), default=df['Type'].unique())
    price_range = st.sidebar.slider("Price Range (AUD)", int(df['Price'].min()), int(df['Price'].max()), (int(df['Price'].min()), int(df['Price'].max())))

    # Filter data
    filtered_df = df[(df['Suburb'].isin(selected_suburbs)) &
                     (df['Type'].isin(selected_types)) &
                     (df['Price'] >= price_range[0]) &
                     (df['Price'] <= price_range[1])]

    # Summary Statistics
    st.subheader("Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Properties", len(filtered_df))
    with col2:
        st.metric("Average Price", f"${filtered_df['Price'].mean():,.0f}")
    with col3:
        st.metric("Median Price", f"${filtered_df['Price'].median():,.0f}")
    with col4:
        st.metric("Average Rooms", f"{filtered_df['Rooms'].mean():.1f}")

    # Price Distribution by Suburb
    st.subheader("Average Price by Suburb")
    suburb_avg_price = filtered_df.groupby('Suburb')['Price'].mean().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10,6))
    suburb_avg_price.plot(kind='bar', ax=ax)
    plt.title('Top 10 Suburbs by Average Price')
    plt.ylabel('Average Price (AUD)')
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Property Type Distribution
    st.subheader("Property Type Distribution")
    type_counts = filtered_df['Type'].value_counts()
    fig, ax = plt.subplots()
    type_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
    plt.title('Property Types')
    st.pyplot(fig)

    # Price vs Rooms Scatter Plot
    st.subheader("Price vs Number of Rooms")
    fig, ax = plt.subplots(figsize=(8,6))
    sns.scatterplot(data=filtered_df, x='Rooms', y='Price', hue='Type', ax=ax)
    plt.title('Price vs Rooms by Property Type')
    st.pyplot(fig)

    # Map Visualization
    st.subheader("Property Locations Map")
    # Filter for valid coordinates
    map_df = filtered_df.dropna(subset=['Lattitude', 'Longtitude'])
    if not map_df.empty:
        st.map(map_df[['Lattitude', 'Longtitude']].rename(columns={'Lattitude': 'lat', 'Longtitude': 'lon'}))
    else:
        st.write("No valid location data available for selected filters.")

    # Price Trend Over Time (if Date column exists)
    if 'Date' in df.columns:
        st.subheader("Price Trend Over Time")
        # Convert Date to datetime if not already
        filtered_df['Date'] = pd.to_datetime(filtered_df['Date'], errors='coerce')
        monthly_avg = filtered_df.groupby(filtered_df['Date'].dt.to_period('M'))['Price'].mean()
        fig, ax = plt.subplots(figsize=(10,6))
        monthly_avg.plot(ax=ax)
        plt.title('Average Price Over Time')
        plt.ylabel('Average Price (AUD)')
        plt.xlabel('Month')
        st.pyplot(fig)
