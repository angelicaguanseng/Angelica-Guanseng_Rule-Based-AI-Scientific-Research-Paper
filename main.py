
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the original food nutrition dataset
df = pd.read_csv("nutrients.csv")

# Display the dataset information
print("Dataset shape:", df.shape)

# Count the number of food records in each category
print("\nOriginal category distribution:")
print(df["Category"].value_counts().sort_index())

# Display the first five records
print("\nFirst five records:")
print(df.head())

# Combine alphabetical food categories
category_mapping = {
    "Fruits A-F": "Fruits",
    "Fruits G-P": "Fruits",
    "Fruits R-Z": "Fruits",
    "Vegetables A-E": "Vegetables",
    "Vegetables F-P": "Vegetables",
    "Vegetables R-Z": "Vegetables"
}

df["Category"] = df["Category"].replace(category_mapping)

# Display the updated category distribution
print("\nUpdated category distribution:")
print(df["Category"].value_counts().sort_index())

# Convert nutritional columns into numeric values
nutrition_columns = [
    "Grams", "Calories", "Protein", "Fat",
    "Sat.Fat", "Fiber", "Carbs"
]

# Keep a copy of the original data for reference
original_df = df.copy()

for column in nutrition_columns:

    # Remove commas from numbers
    df[column] = df[column].astype(str).str.replace(",", "", regex=False)

    # Convert trace values into zero
    df[column] = df[column].replace({
        "t": "0",
        "t'": "0"
    })

    # Convert values into numbers
    # Invalid values will become missing values (NaN)
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove extra spaces from serving measurements
df["Measure"] = df["Measure"].str.strip()

# Mark the suspicious beetroot calorie value as missing
df.loc[df["Food"] == "Beetroots", "Calories"] = pd.NA

# Remove records with clearly corrupted nutritional data
corrupted_foods = [
    ("Butter", "1/2 cup"),
    ("Butter", "1/4 lb."),
    ("Oysters", "6-8 med.")
]

for food, measure in corrupted_foods:
    df = df[~((df["Food"] == food) & (df["Measure"] == measure))]

# Remove the remaining corrupted butter record
df = df[~((df["Food"] == "Butter") & (df["Grams"] == 112) & (df["Protein"] == 114))]

# Correct impossible nutritional values by marking them as missing
df.loc[
    (df["Food"] == "Clam chowder") & (df["Measure"] == "1 cup"),
    "Sat.Fat"
] = pd.NA

df.loc[
    (df["Food"] == "Ice cream") & (df["Measure"] == "2 cups"),
    "Fat"
] = pd.NA

# Display the dataset size after cleaning
print("\nDataset shape after cleaning:", df.shape)

# Calculate calories per 100 grams
df["Calories_per_100g"] = (df["Calories"] / df["Grams"]) * 100

# Split the dataset into training and testing sets
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Category"]
)

# Display the training and testing dataset sizes
print("\nTraining dataset size:", train_df.shape)
print("Testing dataset size:", test_df.shape)

# Examine calorie values for each food category in the training data
print("\nCalorie statistics by category:")
print(
    train_df.groupby("Category")["Calories_per_100g"]
    .agg(["count", "min", "median", "max"])
    .round(2)
)

# Display the calculated values
print("\nCalories per 100 grams:")
print(df[["Food", "Grams", "Calories", "Calories_per_100g"]].head(10))

# Display the cleaned data types
print("\nCleaned column data types:")
print(df.dtypes)

# Display missing values after conversion
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Display records with missing nutritional values
print("\nRecords with missing nutritional values:")
print(df[df[nutrition_columns].isnull().any(axis=1)][
    ["Food"] + nutrition_columns
].to_string(index=False))

# Define calorie reference values for each food category
calorie_reference = train_df.groupby("Category")[
    "Calories_per_100g"
].median()

# Display the calorie reference values
print("\nCalorie reference values:")
print(calorie_reference.round(2))

# Basic rule-based classification algorithm
def basic_classifier(calories_per_100g):

    # Check whether the calorie value is missing
    if pd.isna(calories_per_100g):
        return "Unable to classify"

    # Calculate the difference from each category's reference value
    differences = (calorie_reference - calories_per_100g).abs()

    # Select the category with the smallest difference
    predicted_category = differences.idxmin()

    return predicted_category

# Test the basic classification algorithm
sample_calories = 300

sample_prediction = basic_classifier(sample_calories)

print("\nAlgorithm 1 Test:")
print("Calories per 100g:", sample_calories)
print("Predicted category:", sample_prediction)

# Apply Algorithm 1 to the testing dataset
evaluation_df = test_df.dropna(
    subset=["Calories_per_100g"]
).copy()

evaluation_df["Predicted_Category"] = evaluation_df[
    "Calories_per_100g"
].apply(basic_classifier)

# Display actual and predicted food categories
print("\nAlgorithm 1 Classification Results:")
print(
    evaluation_df[
        ["Food", "Calories_per_100g", "Category", "Predicted_Category"]
    ].to_string(index=False)
)

# Display the number of classified records
print("\nNumber of records classified:", len(evaluation_df))

# Evaluate the performance of Algorithm 1
accuracy = accuracy_score(
    evaluation_df["Category"],
    evaluation_df["Predicted_Category"]
)

print("\nAlgorithm 1 Evaluation:")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(
    evaluation_df["Category"],
    evaluation_df["Predicted_Category"],
    zero_division=0
))

# Generate the confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(
    evaluation_df["Category"],
    evaluation_df["Predicted_Category"],
    labels=sorted(train_df["Category"].unique())
))