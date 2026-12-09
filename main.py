
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. DATASET LOADING AND PREPROCESSING
# ==========================================

# Load the original food nutrition dataset
df = pd.read_csv("nutrients.csv")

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
    df[column] = df[column].astype(str).str.replace(
        ",", "", regex=False
    )

    # Convert trace values into zero
    df[column] = df[column].replace({
        "t": "0",
        "t'": "0"
    })

    # Convert values into numbers
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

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
    df = df[
        ~((df["Food"] == food) & (df["Measure"] == measure))
    ]

# Remove the remaining corrupted butter record
df = df[
    ~(
        (df["Food"] == "Butter")
        & (df["Grams"] == 112)
        & (df["Protein"] == 114)
    )
]

# Correct impossible nutritional values by marking them as missing
df.loc[
    (df["Food"] == "Clam chowder")
    & (df["Measure"] == "1 cup"),
    "Sat.Fat"
] = pd.NA

df.loc[
    (df["Food"] == "Ice cream")
    & (df["Measure"] == "2 cups"),
    "Fat"
] = pd.NA

# Display the dataset size after cleaning
print("\nDataset shape after cleaning:", df.shape)

# Calculate calories per 100 grams
df["Calories_per_100g"] = (
    df["Calories"] / df["Grams"]
) * 100

# Convert other nutritional values into amounts per 100 grams
for column in ["Protein", "Fat", "Carbs", "Fiber"]:
    df[column + "_per_100g"] = (
        df[column] / df["Grams"]
    ) * 100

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

# Examine calorie values for each food category
print("\nCalorie statistics by category:")
print(
    train_df.groupby("Category")["Calories_per_100g"]
    .agg(["count", "min", "median", "max"])
    .round(2)
)

# Display the calculated values
print("\nCalories per 100 grams:")
print(
    df[
        ["Food", "Grams", "Calories", "Calories_per_100g"]
    ].head(10)
)

# Display the cleaned data types
print("\nCleaned column data types:")
print(df.dtypes)

# Display missing values after conversion
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Display records with missing nutritional values
print("\nRecords with missing nutritional values:")
print(
    df[df[nutrition_columns].isnull().any(axis=1)][
        ["Food"] + nutrition_columns
    ].to_string(index=False)
)


# ==========================================
# 2. ALGORITHM 1: BASIC CLASSIFIER
# ==========================================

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
    differences = (
        calorie_reference - calories_per_100g
    ).abs().dropna()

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
        [
            "Food",
            "Calories_per_100g",
            "Category",
            "Predicted_Category"
        ]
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


# ==========================================
# 3. ALGORITHM 2: ADVANCED CLASSIFIER
# ==========================================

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

# Calculate the standard deviation of each feature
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
            and pd.notna(
                advanced_reference.loc[category, feature]
            )
            and advanced_scales[feature] > 0
        ]

        # Skip the category if no features are available
        if not available_features:
            continue

        # Calculate the normalized nutritional differences
        differences = (
            (
                food[available_features]
                - advanced_reference.loc[
                    category, available_features
                ]
            ).abs()
            / advanced_scales[available_features]
        )

        # Calculate the average difference
        distance = differences.mean()

        # Select the category with the smallest difference
        if distance < lowest_distance:
            lowest_distance = distance
            best_category = category

    return (
        best_category
        if best_category is not None
        else "Unable to classify"
    )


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


# ==========================================
# 4. FAIR COMPARISON OF BOTH ALGORITHMS
# ==========================================

# Compare both algorithms using the same test records
common_indices = evaluation_df.index.intersection(
    evaluation_df_2.index
)

comparison_df = evaluation_df.loc[common_indices].copy()

comparison_df["Algorithm_2_Predicted"] = (
    evaluation_df_2.loc[
        common_indices, "Predicted_Category"
    ]
)

# Display selected test records and both predictions
print("\nSelected Test Examples:")
selected_examples = comparison_df[
    comparison_df["Food"].str.contains(
        "Chicken|Apple|Banana|Rice",
        case=False,
        na=False
    )
]

print(
    selected_examples[
        [
            "Food",
            "Category",
            "Predicted_Category",
            "Algorithm_2_Predicted"
        ]
    ].to_string(index=False)
)

# Calculate accuracy using the same records
print("\nFair Algorithm Comparison:")
print("Number of common records:", len(comparison_df))

accuracy_1 = accuracy_score(
    comparison_df["Category"],
    comparison_df["Predicted_Category"]
)

accuracy_2_fair = accuracy_score(
    comparison_df["Category"],
    comparison_df["Algorithm_2_Predicted"]
)

print(
    "Algorithm 1 Accuracy:",
    round(accuracy_1 * 100, 2), "%"
)

print(
    "Algorithm 2 Accuracy:",
    round(accuracy_2_fair * 100, 2), "%"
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

# Calculate macro F1 scores
macro_f1_1 = f1_score(
    comparison_df["Category"],
    comparison_df["Predicted_Category"],
    average="macro",
    zero_division=0
)

macro_f1_2 = f1_score(
    comparison_df["Category"],
    comparison_df["Algorithm_2_Predicted"],
    average="macro",
    zero_division=0
)

print(
    "Algorithm 1 Macro F1:",
    round(macro_f1_1, 2)
)

print(
    "Algorithm 2 Macro F1:",
    round(macro_f1_2, 2)
)


# ==========================================
# 5. VISUALISATION FUNCTIONS
# ==========================================

def shorten_category(category):

    # Convert long category names into shorter labels
    name = category.lower()

    if "bread" in name or "cereal" in name or "grain" in name:
        return "Breads & grains"

    elif "dairy" in name:
        return "Dairy"

    elif "dessert" in name:
        return "Desserts"

    elif "drink" in name or "beverage" in name or "alcohol" in name:
        return "Drinks"

    elif "fat" in name or "oil" in name or "shortening" in name:
        return "Fats & oils"

    elif "fish" in name or "seafood" in name:
        return "Fish & seafood"

    elif "fruit" in name:
        return "Fruits"

    elif "jam" in name or "jell" in name:
        return "Jams & jellies"

    elif "meat" in name or "poultry" in name:
        return "Meat & poultry"

    elif "seed" in name or "nut" in name:
        return "Seeds & nuts"

    elif "soup" in name:
        return "Soups"

    elif "vegetable" in name:
        return "Vegetables"

    # Wrap any category name not covered above
    return textwrap.fill(category, width=15)


def visualize_results(comparison_df, categories):

    # Get the actual categories and predictions
    y_true = comparison_df["Category"]

    y_pred_1 = comparison_df["Predicted_Category"]
    y_pred_2 = comparison_df["Algorithm_2_Predicted"]

    # Calculate performance metrics for Algorithm 1
    metrics_1 = [
        accuracy_score(y_true, y_pred_1),
        precision_score(
            y_true, y_pred_1,
            average="macro",
            zero_division=0
        ),
        recall_score(
            y_true, y_pred_1,
            average="macro",
            zero_division=0
        ),
        f1_score(
            y_true, y_pred_1,
            average="macro",
            zero_division=0
        )
    ]

    # Calculate performance metrics for Algorithm 2
    metrics_2 = [
        accuracy_score(y_true, y_pred_2),
        precision_score(
            y_true, y_pred_2,
            average="macro",
            zero_division=0
        ),
        recall_score(
            y_true, y_pred_2,
            average="macro",
            zero_division=0
        ),
        f1_score(
            y_true, y_pred_2,
            average="macro",
            zero_division=0
        )
    ]

    # Create the performance comparison bar chart
    metrics = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1"
    ]

    x = range(len(metrics))
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    values_1 = [value * 100 for value in metrics_1]
    values_2 = [value * 100 for value in metrics_2]

    bars_1 = ax.bar(
        [i - bar_width / 2 for i in x],
        values_1,
        bar_width,
        label="Algorithm 1",
        color="#70192F"
    )

    bars_2 = ax.bar(
        [i + bar_width / 2 for i in x],
        values_2,
        bar_width,
        label="Algorithm 2",
        color="#751675"
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        "Performance Comparison of Rule-Based AI Algorithms",
        fontsize=13,
        pad=15
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    # Display the metric values above each bar
    ax.bar_label(bars_1, fmt="%.1f%%", padding=3, fontsize=8)
    ax.bar_label(bars_2, fmt="%.1f%%", padding=3, fontsize=8)

    plt.tight_layout()

    # Create confusion matrices for both algorithms
    cm_1 = confusion_matrix(
        y_true, y_pred_1, labels=categories
    )

    cm_2 = confusion_matrix(
        y_true, y_pred_2, labels=categories
    )

    # Create shorter labels for the confusion matrices
    short_labels = [
        shorten_category(category)
        for category in categories
    ]

    # Create a larger figure for both confusion matrices
    fig, axes = plt.subplots(
        1, 2,
        figsize=(22, 11)
    )

    fig.suptitle(
        "Confusion Matrix Comparison",
        fontsize=16,
        fontweight="bold",
        y=0.98
    )

    # Algorithm 1 confusion matrix
    ConfusionMatrixDisplay(
        confusion_matrix=cm_1,
        display_labels=short_labels
    ).plot(
        ax=axes[0],
        cmap="Reds",
        colorbar=False,
        xticks_rotation=45,
        values_format="d"
    )

    axes[0].set_title(
        "Algorithm 1",
        fontsize=13,
        pad=15
    )
    axes[0].set_xlabel("Predicted category", fontsize=10)
    axes[0].set_ylabel("Actual category", fontsize=10)
    axes[0].tick_params(axis="both", labelsize=8)

    # Align the x-axis labels for Algorithm 1
    plt.setp(
        axes[0].get_xticklabels(),
        ha="right",
        rotation=45
    )

    # Algorithm 2 confusion matrix
    ConfusionMatrixDisplay(
        confusion_matrix=cm_2,
        display_labels=short_labels
    ).plot(
        ax=axes[1],
        cmap="Purples",
        colorbar=False,
        xticks_rotation=45,
        values_format="d"
    )

    axes[1].set_title(
        "Algorithm 2",
        fontsize=13,
        pad=15
    )
    axes[1].set_xlabel("Predicted category", fontsize=10)
    axes[1].set_ylabel("Actual category", fontsize=10)
    axes[1].tick_params(axis="both", labelsize=8)

    # Align the x-axis labels for Algorithm 2
    plt.setp(
        axes[1].get_xticklabels(),
        ha="right",
        rotation=45
    )

    # Adjust spacing between the matrices
    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        bottom=0.20,
        top=0.90,
        wspace=0.40
    )

    # Display the generated figures
    plt.show()


# ==========================================
# 6. GENERATE THE VISUALISATIONS
# ==========================================

# Get all food categories
categories = sorted(train_df["Category"].unique())

# Generate the figures using the fair comparison
visualize_results(comparison_df, categories)
