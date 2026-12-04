import pandas as pd
from pathlib import Path

# 1. Load the cleaned dataset
file_path = Path("data/processed/cleaned_support_tickets.csv")

df = pd.read_csv(file_path)

# 2. Check the dataset
print("\n========== TF-IDF DATA PREPARATION ==========")

print("Total tickets:", len(df))
print("Total columns:", len(df.columns))

# 3. Check the text and category columns
print("\n========== TEXT AND CATEGORY CHECK ==========")

print("Missing text values:", df["issue_description_clean"].isnull().sum())

print("\nAvailable categories:")
print(df["category"].unique())

# 4. Display sample text
print("\n========== SAMPLE CLEANED TEXT ==========")

print(df["issue_description_clean"].head(5))

# 5. Split the dataset into training and testing data

# 5. Split data while keeping identical descriptions together

from sklearn.model_selection import StratifiedGroupKFold

X = df["issue_description_clean"]
y = df["category"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=X)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# 6. Display the split results

# 6. Verify the training and testing split

print("\n========== GROUPED DATA SPLIT ==========")

print("Training tickets:", len(X_train))
print("Testing tickets:", len(X_test))

print("Training categories:", y_train.nunique())
print("Testing categories:", y_test.nunique())

overlap = set(X_train).intersection(set(X_test))

print("Identical descriptions in both sets:", len(overlap))

# 7. Convert ticket descriptions into TF-IDF features

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

# Learn vocabulary and weights from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# 8. Display TF-IDF results

print("\n========== TF-IDF RESULTS ==========")

print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)

print("Total vocabulary features:", len(vectorizer.vocabulary_))

print("\nSample vocabulary words:")
print(list(vectorizer.vocabulary_.keys())[:20])

# 9. Check repeated ticket descriptions

print("\n========== DUPLICATE TEXT ANALYSIS ==========")

duplicate_count = df["issue_description_clean"].duplicated().sum()

print("Repeated descriptions:", duplicate_count)

print(
    "Unique descriptions:",
    df["issue_description_clean"].nunique()
)

# Check whether identical descriptions have different categories

category_variations = (
    df.groupby("issue_description_clean")["category"]
    .nunique()
)

conflicting_descriptions = (category_variations > 1).sum()

print(
    "Descriptions linked to multiple categories:",
    conflicting_descriptions
)