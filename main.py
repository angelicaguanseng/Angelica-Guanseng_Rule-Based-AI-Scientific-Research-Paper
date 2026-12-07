
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score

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

# Convert other nutritional values into amounts per 100 grams
for column in ["Protein", "Fat", "Carbs", "Fiber"]:
    df[column + "_per_100g"] = (df[column] / df["Grams"]) * 100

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
    differences = (calorie_reference - calories_per_100g).abs().dropna()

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

# Define nutritional features for Algorithm 2
advanced_features = [
    "Calories_per_100g",
    "Protein_per_100g",
    "Fat_per_100g",
    "Carbs_per_100g",
    "Fiber_per_100g"
]

# Calculate the median nutritional values for each category
advanced_reference = train_df.groupby("Category")[
    advanced_features
].median()

# Display the advanced reference values
print("\nAlgorithm 2 Nutritional Reference Values:")
print(advanced_reference.round(2))

# Calculate the standard deviation of each feature using training data
advanced_scales = train_df[advanced_features].std()

# Display the feature scales
print("\nAlgorithm 2 Feature Scales:")
print(advanced_scales.round(2))

# Advanced rule-based classification algorithm
def advanced_classifier(food):

    best_category = None
    lowest_distance = float("inf")

    # Compare the food with each category's nutritional reference
    for category in advanced_reference.index:

        # Select features that have available values
        available_features = [
            feature for feature in advanced_features
            if pd.notna(food[feature])
            and pd.notna(advanced_reference.loc[category, feature])
            and advanced_scales[feature] > 0
        ]

        # Skip the category if no features are available
        if not available_features:
            continue

        # Calculate the normalized nutritional differences
        differences = (
            (food[available_features] -
             advanced_reference.loc[category, available_features]).abs()
            / advanced_scales[available_features]
        )

        # Calculate the average difference
        distance = differences.mean()

        # Select the category with the smallest difference
        if distance < lowest_distance:
            lowest_distance = distance
            best_category = category

    return best_category if best_category is not None else "Unable to classify"

# Test Algorithm 2 with one food record
sample_food = test_df.iloc[0]

print("\nAlgorithm 2 Test:")
print("Food:", sample_food["Food"])
print("Actual category:", sample_food["Category"])
print("Predicted category:", advanced_classifier(sample_food))

# Apply Algorithm 2 to the testing dataset
evaluation_df_2 = test_df.copy()

evaluation_df_2["Predicted_Category"] = evaluation_df_2.apply(
    advanced_classifier, axis=1
)

# Remove records that could not be classified
evaluation_df_2 = evaluation_df_2[
    evaluation_df_2["Predicted_Category"] != "Unable to classify"
]

# Calculate evaluation metrics
accuracy_2 = accuracy_score(
    evaluation_df_2["Category"],
    evaluation_df_2["Predicted_Category"]
)

print("\nAlgorithm 2 Evaluation:")
print("Number of records classified:", len(evaluation_df_2))
print("Accuracy:", round(accuracy_2 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    evaluation_df_2["Category"],
    evaluation_df_2["Predicted_Category"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    evaluation_df_2["Category"],
    evaluation_df_2["Predicted_Category"],
    labels=sorted(train_df["Category"].unique())
))

# Compare both algorithms using the same test records
common_indices = evaluation_df.index.intersection(
    evaluation_df_2.index
)

comparison_df = evaluation_df.loc[common_indices].copy()

comparison_df["Algorithm_2_Predicted"] = (
    evaluation_df_2.loc[common_indices, "Predicted_Category"]
)

# Calculate accuracy using the same records
print("\nFair Algorithm Comparison:")
print("Number of common records:", len(comparison_df))

print(
    "Algorithm 1 Accuracy:",
    round(accuracy_score(
        comparison_df["Category"],
        comparison_df["Predicted_Category"]
    ) * 100, 2), "%"
)

print(
    "Algorithm 2 Accuracy:",
    round(accuracy_score(
        comparison_df["Category"],
        comparison_df["Algorithm_2_Predicted"]
    ) * 100, 2), "%"
)

# Display detailed metrics for both algorithms
print("\nAlgorithm 1 Fair Comparison:")
print(classification_report(
    comparison_df["Category"],
    comparison_df["Predicted_Category"],
    zero_division=0
))

print("\nAlgorithm 2 Fair Comparison:")
print(classification_report(
    comparison_df["Category"],
    comparison_df["Algorithm_2_Predicted"],
    zero_division=0
))

print(
    "Algorithm 1 Macro F1:",
    round(f1_score(
        comparison_df["Category"],
        comparison_df["Predicted_Category"],
        average="macro",
        zero_division=0
    ), 2)
)

print(
    "Algorithm 2 Macro F1:",
    round(f1_score(
        comparison_df["Category"],
        comparison_df["Algorithm_2_Predicted"],
        average="macro",
        zero_division=0
    ), 2)
)

# Test both algorithms with manually entered food information

# Enter the food's nutritional information
food_name = input("\nEnter food name: ")
grams = float(input("Enter serving size in grams: "))
calories = float(input("Enter calories: "))
protein = float(input("Enter protein: "))
fat = float(input("Enter fat: "))
carbs = float(input("Enter carbohydrates: "))
fiber = float(input("Enter fiber: "))

# Calculate calories per 100 grams
calories_per_100g = (calories / grams) * 100

# Prepare the nutritional information for Algorithm 2
manual_food = pd.Series({
    "Calories_per_100g": calories_per_100g,
    "Protein_per_100g": (protein / grams) * 100,
    "Fat_per_100g": (fat / grams) * 100,
    "Carbs_per_100g": (carbs / grams) * 100,
    "Fiber_per_100g": (fiber / grams) * 100
})

# Classify the manually entered food using both algorithms
prediction_1 = basic_classifier(calories_per_100g)
prediction_2 = advanced_classifier(manual_food)

# Display the classification results
print("\nManual Food Classification Results:")
print("Food:", food_name)
print("Algorithm 1 Prediction:", prediction_1)
print("Algorithm 2 Prediction:", prediction_2)