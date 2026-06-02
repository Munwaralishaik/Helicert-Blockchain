
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score


import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv('Tourism.csv')

print(df)

print(df.head(10))
print(df.columns)
funnel_data = df[['UserID', 'Yearly_avg_view_on_travel_page', 'Yearly_avg_comment_on_travel_page', 'Taken_product']].copy()

funnel_stages = ['View Travel Page', 'Comment on Travel Page', 'Buy Product']

 
funnel_data['Buy Product'] = (funnel_data['Taken_product'] == 'Yes').astype(int)

# Calculate the percentage of users at each stage
funnel_data['View Travel Page'] = funnel_data['Yearly_avg_view_on_travel_page'].apply(lambda x: 1 if x > 0 else 0)
funnel_data['Comment on Travel Page'] = funnel_data['Yearly_avg_comment_on_travel_page'].apply(lambda x: 1 if x > 0 else 0)

funnel_percentages = []
for stage in funnel_stages:
    percentage = funnel_data[stage].mean() * 100
    funnel_percentages.append(percentage)

# Funnel Visualization
plt.figure(figsize=(10, 6))
plt.bar(funnel_stages, funnel_percentages, color='skyblue')
plt.title('Customer Journey')
plt.xlabel('Funnel Stage')
plt.ylabel('Percentage of Users')
plt.gca().yaxis.set_major_formatter(PercentFormatter(decimals=1))
plt.show()

# Box plot to visualize the distribution of daily average minutes spent for different location types
plt.figure(figsize=(16, 6))
sns.boxplot(x='preferred_location_type', y='Daily_Avg_mins_spend_on_traveling_page', data=df, palette='viridis')
plt.title('Distribution of Daily Avg Minutes Spent on Traveling Page by Location Type')
plt.xlabel('Preferred Location Type')
plt.ylabel('Daily Avg Minutes Spent')
plt.show()

# Convert 'yearly_avg_Outstation_checkins' to numeric (in case it's not)
df['yearly_avg_Outstation_checkins'] = pd.to_numeric(df['yearly_avg_Outstation_checkins'], errors='coerce')

# Create bins for yearly average out-of-station check-ins
bins = [0, 5, 10, 15, 20, 25, 30, float('inf')]
labels = ['0-5', '6-10', '11-15', '16-20', '21-25', '26-30', '30+']

df['Outstation_checkin_bins'] = pd.cut(df['yearly_avg_Outstation_checkins'], bins=bins, labels=labels, right=False)

# Convert 'Taken_product' to binary (1 for 'Yes', 0 for 'No')
df['Taken_product'] = (df['Taken_product'] == 'Yes').astype(int)

# Calculate the average ticket purchase rate for each bin
purchase_rate_by_bin = df.groupby('Outstation_checkin_bins')['Taken_product'].mean()

# Bar plot to visualize the relationship between out-of-station check-ins and ticket purchase rate

plt.figure(figsize=(12, 6))
sns.barplot(x=purchase_rate_by_bin.index, y=purchase_rate_by_bin.values, palette='coolwarm')
plt.title('Relationship between Out-of-Station Check-ins and Helicopter Touism Ticket Purchase Rate')
plt.xlabel('Yearly Avg Out-of-Station Check-ins')
plt.ylabel('Average Ticket Purchase Rate')
plt.show()
 
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Drop rows with missing values in the selected features
features_for_clustering = ['Yearly_avg_view_on_travel_page', 'yearly_avg_Outstation_checkins', 'Daily_Avg_mins_spend_on_traveling_page']
df_clustering = df[features_for_clustering].dropna()

# Extract the selected features
X = df_clustering

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine the optimal number of clusters using the Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow Method graph
plt.figure(figsize=(14, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.show()


# Based on the Elbow Method, optimal K is 3
optimal_k = 3

# Apply K-means clustering with the optimal K
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42)
df_clustering['Cluster'] = kmeans.fit_predict(X_scaled)

# Merge the clustering results back to the original dataframe
df = pd.merge(df, df_clustering[['Cluster']], left_index=True, right_index=True, how='left')

# Visualize the clusters
sns.pairplot(df, hue='Cluster', palette='viridis', diag_kind='kde', vars=features_for_clustering)
plt.suptitle('Helicopter Touism using K-means Clustering', y=1.02)
plt.show()

df = pd.read_csv("dataset.csv")
df.head(5)


string_important_columns = ['Taken_product', 'preferred_device','preferred_location_type','following_company_page','working_flag']
for column in string_important_columns:
    # Plot histogram for a specific column using Seaborn
    plt.figure(figsize=(15, 6))
    sns.histplot(df[column], bins=20, kde=False, color='lightblue', edgecolor='skyBlue')  # You can adjust the number of bins as needed
    plt.title('Histogram: ' + column)
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.show()
    # List of columns to encode
columns_to_encode = ['Taken_product', 'preferred_device', 'preferred_location_type', 'following_company_page', 'working_flag']

# Initialize LabelEncoder
label_encoder = LabelEncoder()

# Encode categorical columns
for column in columns_to_encode:
    df[column] = label_encoder.fit_transform(df[column])

# Display the encoded DataFrame
df.head(5)

# Replace missing values in categorical columns with mode
df.fillna(df.mode().iloc[0], inplace=True)
# Example: Drop the 'UserID' column if it doesn't contribute to predictions
df.drop('UserID', axis=1, inplace=True)

# Replace '*' with NaN and then impute with the mean
df.replace('*', float('nan'), inplace=True)
df = df.apply(pd.to_numeric, errors='coerce')
df.fillna(df.mean(), inplace=True)

# Separate features (X) and target variable (y)
X = df.drop('Taken_product', axis=1)
y = df['Taken_product']

# Perform train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Display the shapes of the resulting sets
print("Train set shape - X:", X_train.shape, "y:", y_train.shape)
print("Test set shape - X:", X_test.shape, "y:", y_test.shape)

# Random Forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report



rf_model = RandomForestClassifier(n_estimators=100, max_depth=50, random_state=42)

# Combine training and test sets for cross-validation
X_combined = pd.concat([X_train, X_test])
y_combined = pd.concat([y_train, y_test])

# Perform 5-fold cross-validation
cv_scores = cross_val_score(rf_model, X_combined, y_combined, cv=5)

# Print cross-validation scores
print("Cross-Validation Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())

# Train the model on the entire dataset
rf_model.fit(X_combined, y_combined)

# Make predictions on the test set
rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_predictions)
# Evaluate Random Forest on the test set
print("\nRandom Forest Classification Report:\n", classification_report(y_test, rf_predictions))
print("\nRandom Forest Classification Accuracy:", rf_accuracy)
 



# XGBoost
from xgboost import XGBClassifier

xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)

# Evaluate XGBoost
xgb_accuracy = accuracy_score(y_test, xgb_predictions)
print("\nXGBoost Accuracy:", xgb_accuracy)
print("XGBoost Classification Report:\n", classification_report(y_test, xgb_predictions))
