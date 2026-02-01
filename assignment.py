import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
import contextily as ctx
from shapely import wkt

# Load the dataset
df_cardio = pd.read_csv(r"C:\Users\OSAMA\Downloads\Electric_Vehicle_Population_Data.csv")
print("Columns in dataset:", df_cardio.columns)


# Strategy 0: Document original missing values
print("Original Missing Values:\n")
original_missing_values = df_cardio.isnull().sum()
print(original_missing_values[original_missing_values > 0])

# Visualize missing values before handling, only if there are missing values
if original_missing_values.sum() > 0:
    plt.figure(figsize=(10, 6))
    original_missing_values[original_missing_values > 0].plot(kind='bar', color='salmon')
    plt.title("Missing Values per Feature Before Handling")
    plt.xlabel("Features")
    plt.ylabel("Count of Missing Values")
    plt.show()

# Separator
print("\n" + "="*60 + "\n")


# Strategy 1: Drop rows with any missing values
print("Strategy 1: Drop Rows with Any Missing Values\n")
df_drop_any = df_cardio.dropna(how='any')
print("Shape after dropping rows with any missing values:", df_drop_any.shape)
remaining_missing_any = df_drop_any.isnull().sum()

# Visualize remaining missing values after Strategy 1
if remaining_missing_any.sum() > 0:
    plt.figure(figsize=(10, 6))
    remaining_missing_any[remaining_missing_any > 0].plot(kind='bar', color='teal')
    plt.title("Missing Values per Feature After Dropping Rows with Any Missing Values")
    plt.xlabel("Features")
    plt.ylabel("Count of Missing Values")
    plt.show()
else:
    print("No missing values remain after Strategy 1.")

# Separator
print("\n" + "="*60 + "\n")

# Strategy 2: Drop rows where all values are missing
print("Strategy 2: Drop Rows where All Values are Missing\n")
df_drop_all = df_cardio.dropna(how='all')
print("Shape after dropping rows with all missing values:", df_drop_all.shape)
remaining_missing_all = df_drop_all.isnull().sum()

# Visualize remaining missing values after Strategy 2
if remaining_missing_all.sum() > 0:
    plt.figure(figsize=(10, 6))
    remaining_missing_all[remaining_missing_all > 0].plot(kind='bar', color='purple')
    plt.title("Missing Values per Feature After Dropping Rows where All Values are Missing")
    plt.xlabel("Features")
    plt.ylabel("Count of Missing Values")
    plt.show()
else:
    print("No missing values remain after Strategy 2.")

# Separator
print("\n" + "="*60 + "\n")

# Strategy 3: Mean imputation for numeric columns
print("Strategy 3: Mean Imputation for Numeric Columns\n")
df_mean_impute = df_cardio.fillna(df_cardio.mean(numeric_only=True))
print("Shape after mean imputation:", df_mean_impute.shape)
remaining_missing_mean = df_mean_impute.isnull().sum()

# Visualize remaining missing values after Strategy 3
if remaining_missing_mean.sum() > 0:
    plt.figure(figsize=(10, 6))
    remaining_missing_mean[remaining_missing_mean > 0].plot(kind='bar', color='orange')
    plt.title("Missing Values per Feature After Mean Imputation")
    plt.xlabel("Features")
    plt.ylabel("Count of Missing Values")
    plt.show()
else:
    print("No missing values remain after Strategy 3.")

# Separator
print("\n" + "="*60 + "\n")

# Strategy 4: Median imputation for numeric columns
print("Strategy 4: Median Imputation for Numeric Columns\n")
df_median_impute = df_cardio.fillna(df_cardio.median(numeric_only=True))
print("Shape after median imputation:", df_median_impute.shape)
remaining_missing_median = df_median_impute.isnull().sum()

# Visualize remaining missing values after Strategy 4
if remaining_missing_median.sum() > 0:
    plt.figure(figsize=(10, 6))
    remaining_missing_median[remaining_missing_median > 0].plot(kind='bar', color='green')
    plt.title("Missing Values per Feature After Median Imputation")
    plt.xlabel("Features")
    plt.ylabel("Count of Missing Values")
    plt.show()
else:
    print("No missing values remain after Strategy 4.")

df_cardio = df_drop_any 

# Strategy 5: One-Hot Encoding for Non-Numeric Columns (Make, Model, City, etc.)
# Identify all non-numeric features for one-hot encoding
non_numeric_features = df_cardio.select_dtypes(exclude=['number']).columns

# Apply one-hot encoding to all non-numeric features
df_encoded = pd.get_dummies(df_cardio, columns=non_numeric_features, drop_first=True)

# Display a sample of encoded data
print("\nBalanced Sample of Encoded Data (First 10 Rows and Selected Encoded Columns):\n")
selected_columns = ['Make_BMW', 'Make_TESLA', 'Model_LEAF', 'Model_MODEL 3', 'City_Seabeck', 'City_Bothell',
                    'City_Poulsbo']
print(df_encoded[selected_columns].head(10))

# Strategy 6: Normalization of Numerical Features
numerical_columns = ['Electric Range', 'Base MSRP', 'Legislative District','DOL Vehicle ID','2020 Census Tract','Postal Code','Model Year']
scaler = MinMaxScaler()

# Apply normalization
df_encoded[numerical_columns] = scaler.fit_transform(df_encoded[numerical_columns])

# Display normalized data
print("Normalized Numerical Data (First 10 Rows):\n")
print(df_encoded[numerical_columns].head(10))

# Descriptive Statistics for Numerical Features
print("Descriptive Statistics for Numerical Features:\n")
descriptive_stats = pd.DataFrame({
    'Mean': df_cardio[numerical_columns].mean(),
    'Median': df_cardio[numerical_columns].median(),
    'Standard Deviation': df_cardio[numerical_columns].std()
})
print(descriptive_stats)

# Visualization for Descriptive Statistics
descriptive_stats[['Mean', 'Median']].plot(kind='bar', figsize=(10, 6), color=['skyblue', 'salmon'])
plt.title("Mean and Median of Numerical Features")
plt.xlabel("Features")
plt.ylabel("Value")
plt.legend(loc='upper right')
plt.show()

descriptive_stats['Standard Deviation'].plot(kind='bar', color='lightgreen', figsize=(10, 6))
plt.title("Standard Deviation of Numerical Features")
plt.xlabel("Features")
plt.ylabel("Standard Deviation")
plt.show()

# Convert Vehicle Location to GeoDataFrame
df_cardio['Vehicle Location'] = df_cardio['Vehicle Location'].apply(lambda x: wkt.loads(x) if isinstance(x, str) else None)
gdf_cardio = gpd.GeoDataFrame(df_cardio, geometry='Vehicle Location').set_crs(epsg=4326)

# Plot spatial distribution of Electric Vehicles
fig, ax = plt.subplots(figsize=(12, 8))

# Define bounds with padding for better visibility
xmin, ymin, xmax, ymax = gdf_cardio.total_bounds
padding = 0.01
ax.set_xlim([xmin - padding, xmax + padding])
ax.set_ylim([ymin - padding, ymax + padding])

# Plot each Electric Vehicle Type with different colors
colors = ['red', 'blue']  # Adjust colors as needed for distinct vehicle types
for (vehicle_type, subset), color in zip(gdf_cardio.groupby('Electric Vehicle Type'), colors):
    subset.plot(ax=ax, color=color, markersize=20, alpha=0.7, label=vehicle_type)

# Add a basemap for context
ctx.add_basemap(ax, crs=gdf_cardio.crs.to_string(), source=ctx.providers.OpenStreetMap.Mapnik)

# Title and legend with increased font sizes for clarity
ax.set_title('Spatial Distribution of Electric Vehicles by Type in Washington, D.C.', fontsize=16)
ax.legend(title='Electric Vehicle Type', loc='upper right', fontsize=12, title_fontsize=14)
ax.grid(True, linestyle='--', alpha=0.5)

# Show the plot
plt.show()


# Model Popularity Analysis
# Step 1: Calculate Model Popularity
if 'Model' in df_cardio.columns:
    model_counts = df_cardio['Model'].value_counts().reset_index()
    model_counts.columns = ['Model', 'Count']

    # Step 2: Filter for the top 10 most popular models
    top_models = model_counts.head(10)

    # Step 3: Plot the popularity of EV models
    plt.figure(figsize=(12, 8))
    top_models.plot(kind='bar', x='Model', y='Count', color='lightcoral', ax=plt.gca())
    plt.title("Top 10 Most Popular Electric Vehicle Models")
    plt.xlabel("EV Model")
    plt.ylabel("Number of Vehicles")
    plt.xticks(rotation=45)  # Rotate x-axis labels for readability
    plt.show()
else:
    print("Column 'Model' not found in the dataset.")

# Correlation Analysis of All Numeric Features
# Step 1: Calculate the Correlation Matrix for all numeric columns
correlation_matrix = df_encoded[numerical_columns].corr()

# Step 2: Visualize the Correlation Matrix using a heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Matrix of All Numeric Features")
plt.show()

# Display the correlation matrix for detailed inspection
print("Correlation Matrix:\n", correlation_matrix)


numerical_columns = ['Electric Range', 'Base MSRP', 'Legislative District','DOL Vehicle ID','2020 Census Tract','Postal Code','Model Year']  # Replace with your actual numerical columns

# Histogram 1: Electric Range
plt.figure(figsize=(8, 6))
sns.histplot(df_cardio['Electric Range'], bins=30, color='skyblue', kde=True)
plt.title("Distribution of Electric Range")
plt.xlabel("Electric Range (miles)")
plt.ylabel("Frequency")
plt.show()

# Histogram 2: Base MSRP
plt.figure(figsize=(8, 6))
sns.histplot(df_cardio['Base MSRP'], bins=30, color='salmon', kde=True)
plt.title("Distribution of Base MSRP")
plt.xlabel("Base MSRP ($)")
plt.ylabel("Frequency")
plt.show()

# Histogram 3: Model Year
plt.figure(figsize=(8, 6))
sns.histplot(df_cardio['Model Year'], bins=30, color='lightgreen', kde=True)
plt.title("Distribution of Model Year")
plt.xlabel("Model Year")
plt.ylabel("Frequency")
plt.show()
# Scatter plot 1: Electric Range vs. Base MSRP
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_cardio, x='Base MSRP', y='Electric Range', alpha=0.6)
plt.title("Electric Range vs. Base MSRP")
plt.xlabel("Base MSRP ($)")
plt.ylabel("Electric Range (miles)")
plt.show()

# Scatter plot 2: Model Year vs. Electric Range
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_cardio, x='Model Year', y='Electric Range', alpha=0.6)
plt.title("Electric Range vs. Model Year")
plt.xlabel("Model Year")
plt.ylabel("Electric Range (miles)")
plt.show()


# Boxplot 1: Electric Range
plt.figure(figsize=(8, 6))
sns.boxplot(y=df_cardio['Electric Range'], color='skyblue')
plt.title("Boxplot of Electric Range")
plt.xlabel("Electric Range (miles)")
plt.show()

# Boxplot 2: Base MSRP
plt.figure(figsize=(8, 6))
sns.boxplot(y=df_cardio['Base MSRP'], color='salmon')
plt.title("Boxplot of Base MSRP")
plt.xlabel("Base MSRP ($)")
plt.show()


if 'City' in df_cardio.columns:
    ev_counts = df_cardio['City'].value_counts().reset_index()
    ev_counts.columns = ['City', 'EV Count']

    # Step 2: Filter for the top 20 cities by EV count
    top_cities = ev_counts.head(20)  # Adjust the number as needed

    # Step 3: Plot the distribution by top cities
    plt.figure(figsize=(12, 8))
    top_cities.plot(kind='bar', x='City', y='EV Count', color='skyblue', ax=plt.gca())
    plt.title("Top 20 Cities by Electric Vehicle Count")
    plt.xlabel("City")
    plt.ylabel("Number of Electric Vehicles")
    plt.xticks(rotation=45)  # Rotate x-axis labels for readability
    plt.show()
else:
    print("Column 'City' not found in the dataset.")

# Comparative Visualization: EV Distribution Across Top 15 Counties by Make
if 'County' in df_cardio.columns and 'Make' in df_cardio.columns:
    # Count the number of EVs by county and make
    county_ev_type_counts = df_cardio.groupby(['County', 'Make']).size().unstack(fill_value=0)

    # Select the top 15 counties based on total EV counts
    top_15_counties = county_ev_type_counts.sum(axis=1).nlargest(15).index
    top_15_county_ev_counts = county_ev_type_counts.loc[top_15_counties]

    # Plot a stacked bar chart for the top 15 counties
    top_15_county_ev_counts.plot(kind='bar', stacked=True, figsize=(14, 8), colormap='viridis')
    plt.title("Distribution of EVs Across Top 15 Counties by Make")
    plt.xlabel("County")
    plt.ylabel("Number of Electric Vehicles")
    plt.legend(title="EV Make", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("Columns 'County' or 'Make' not found in the dataset.")



if 'Model Year' in df_cardio.columns:
    # Group by model year to observe the count of EVs by year
    ev_by_year = df_cardio['Model Year'].value_counts().sort_index()

    # Plot the temporal trend for EV adoption
    plt.figure(figsize=(12, 6))
    ev_by_year.plot(kind='line', marker='o', color='dodgerblue')
    plt.title("Trend of EV Adoption Over the Years")
    plt.xlabel("Model Year")
    plt.ylabel("Number of Electric Vehicles")
    plt.grid()
    plt.show()
else:
    print("Column 'Model Year' not found in the dataset.")
if 'Model Year' in df_cardio.columns and 'Model' in df_cardio.columns:
        # Group by Model and Model Year to get popularity over time
        model_popularity_over_time = df_cardio.groupby(['Model Year', 'Model']).size().unstack(fill_value=0)

        # Select the top 5 most popular models overall for clarity in visualization
        top_models = model_popularity_over_time.sum().nlargest(5).index
        model_popularity_over_time[top_models].plot(kind='line', figsize=(12, 8), marker='o')

        plt.title("Top 5 EV Model Popularity Trends Over Time")
        plt.xlabel("Model Year")
        plt.ylabel("Number of Vehicles")
        plt.legend(title="Model", loc="upper left")
        plt.grid()
        plt.show()
else:
        print("Columns 'Model Year' or 'Model' not found in the dataset.")