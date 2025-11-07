# Melbourne-Housing-Data-Project
End-to-end data science project analyzing Melbourne housing prices using regression, machine learning, and clustering — includes EDA, Streamlit dashboard, and APA-style report.


🏡 Melbourne Housing Market Analysis
A Comprehensive Data Science Project

Author: Prabesh Pandey
Institution: Presidential Graduate School (Affiliated with Westcliff University)
Date: November 2025

📘 Project Overview

This project presents an end-to-end analysis of the Melbourne Housing Dataset (Kaggle, 2024 Update).
It explores housing price determinants through Exploratory Data Analysis (EDA), Ordinary Least Squares (OLS) Regression, Machine Learning models, and Unsupervised Clustering.
A production-ready Streamlit dashboard is also included to visualize insights interactively.

🎯 Objectives

Explore the dataset and identify key factors influencing housing prices.

Develop and interpret an OLS regression model as a baseline.

Apply supervised machine learning models (Random Forest, Gradient Boosting) to improve predictive accuracy.

Perform unsupervised clustering to identify property market segments.

Create an interactive dashboard for end-user exploration and decision support.

🧩 Repository Structure
melbourne-housing-analysis/
├── data/
│   ├── melb_data.csv
│   ├── melb_data_cleaned.csv
├── notebooks/
│   ├── project_code.ipynb
├── dashboard/
│   ├── app.py
│   ├── README.md
├── reports/
│   ├── report_APA.pdf
│   ├── presentation_APA.pdf
├── feature_importances_rf_top10.csv
├── cluster_profiles.csv
├── requirements.txt
├── README.md
└── LICENSE
🧮 Methodology Summary
1. Exploratory Data Analysis (EDA)

Conducted distribution and correlation analyses.

Addressed missing data using median and mode imputation.

Generated visualizations including heatmaps, pairplots, and boxplots.

Key insights:

Proximity to the city center strongly impacts prices.

More rooms and newer construction correlate with higher prices.

Larger land sizes don’t always guarantee higher property value.

2. OLS Regression

Dependent Variable: Price

Predictors: Rooms, Distance, Bathroom, Landsize, YearBuilt, Propertycount, etc.

Baseline model achieved R² = 0.68 after assumption correction.

Coefficient interpretation included confidence intervals and economic meaning.

3. Supervised Machine Learning
Model	R²	RMSE
Random Forest Regressor	0.803	279,522
Gradient Boosting Regressor	0.775	298,824

Top Predictors: Rooms, Distance, Postcode, Landsize, Bathroom, YearBuilt.

4. Clustering (Unsupervised)

Algorithm: K-Means

Optimal Clusters: 3 (determined via elbow method)

Cluster interpretation revealed distinct property groups based on price, distance, and size.

5. Dashboard

An interactive Streamlit dashboard was developed to visualize:

Summary KPIs (mean price, RMSE, R²)

Correlation heatmap

Model comparison plots

Cluster scatterplots
To run locally:

pip install -r requirements.txt
streamlit run dashboard/app.py
🧠 Insights and Conclusions

Properties closer to the city and with more rooms generally have higher market values.

Machine learning models significantly outperformed the linear baseline.

Cluster analysis identified segments for premium, mid-range, and affordable housing.

The dashboard enables real-time exploration for policy makers, investors, and researchers.

📦 Dependencies

The following Python packages are required:

pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
streamlit
🔬 Citation

Melbourne Housing Dataset (2024). Retrieved from Kaggle

📚 References

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

McKinney, W. (2010). Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference, 51–56.

Streamlit Inc. (2024). Streamlit Documentation. https://streamlit.io

🧾 License

This project is licensed under the MIT License — see the LICENSE file for details.

🤝 Contact

Author: Prabesh Pandey
GitHub: prabesh2001
Email: prabeshpandey8@gmail.com
