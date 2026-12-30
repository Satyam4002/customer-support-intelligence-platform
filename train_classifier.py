import pandas as pd
from pathlib import Path
import joblib

# Define the location of our cleaned dataset
DATA_PATH = Path("data/processed/cleaned_support_tickets.csv")

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Display basic information
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())


from sklearn.model_selection import StratifiedGroupKFold
import joblib

# Select input text and target categories
X = df["issue_description_clean"]
y = df["category"]

# Create a grouped, stratified split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=X)
)

# Create training and testing datasets
X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Display split information
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nCategories in training data:")
print(y_train.nunique())

print("\nCategories in testing data:")
print(y_test.nunique())


from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Create the TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

# Learn vocabulary from training data and transform it
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# Display the results
print("\nTF-IDF conversion completed!")

print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))


from sklearn.linear_model import LogisticRegression
import joblib

# Create the Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train the model using training data
print("\nTraining the classification model...")

model.fit(X_train_tfidf, y_train)

print("Model training completed successfully!")


from sklearn.metrics import accuracy_score, classification_report
import joblib

# Predict categories for testing data
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy percentage: {accuracy * 100:.2f}%")

# Display detailed performance for each category
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Inspect the most influential words for each category

import numpy as np
import joblib

feature_names = vectorizer.get_feature_names_out()

print("\nTOP WORDS LEARNED BY THE MODEL")
print("--------------------------------")

for class_index, category in enumerate(model.classes_):

    top_indices = np.argsort(model.coef_[class_index])[-10:][::-1]

    top_words = feature_names[top_indices]

    print(f"\n{category}:")
    print(", ".join(top_words))


# Inspect sample test tickets from each category

print("\nSAMPLE TEST TICKETS")
print("-------------------")

sample_df = df.loc[X_test.index, ["issue_description_clean", "category"]]

for category in sorted(sample_df["category"].unique()):

    print(f"\nCATEGORY: {category}")

    samples = sample_df[
        sample_df["category"] == category
    ].sample(n=2, random_state=42)

    for _, row in samples.iterrows():
        print("Ticket:", row["issue_description_clean"])
        print()


# Test the model on new, manually written tickets

new_tickets = [
    "I was charged twice for the same invoice.",
    "My password reset link is not working.",
    "The mobile application crashes whenever I open reports.",
    "I want to cancel my plan before the next renewal.",
    "Customer records are not syncing between my devices.",
    "How can I connect your platform to our CRM using the API?",
    "Please return the money for my unused subscription.",
    "The dashboard takes several minutes to load.",
    "I need to change the administrator of my company account.",
    "I am concerned that an unauthorized person accessed my account.",
    "Can you show me how to create my first project?"
]

# Convert new tickets using the existing TF-IDF vectorizer
new_tickets_tfidf = vectorizer.transform(new_tickets)

# Predict categories
new_predictions = model.predict(new_tickets_tfidf)

# Display predictions
print("\nPREDICTIONS ON NEW TICKETS")
print("--------------------------")

for ticket, prediction in zip(new_tickets, new_predictions):
    print("\nTicket:", ticket)
    print("Predicted category:", prediction)


# Examine prediction confidence

prediction_probabilities = model.predict_proba(new_tickets_tfidf)

print("\nPREDICTION CONFIDENCE")
print("---------------------")

for ticket, probabilities in zip(
    new_tickets, prediction_probabilities
):

    top_indices = np.argsort(probabilities)[-3:][::-1]

    print("\nTicket:", ticket)
    print("Top 3 predictions:")

    for index in top_indices:
        category = model.classes_[index]
        confidence = probabilities[index] * 100

        print(f"{category}: {confidence:.2f}%")


# Generate the confusion matrix

from sklearn.metrics import confusion_matrix
import joblib

# Compare actual categories with predicted categories
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

# Convert the matrix into a readable table
cm_df = pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
)

# Display the confusion matrix
print("\nCONFUSION MATRIX")
print("----------------")

print("Rows = Actual Categories")
print("Columns = Predicted Categories\n")

print(cm_df.to_string())

# Save the trained model and TF-IDF vectorizer

joblib.dump(model, "models/ticket_classifier.pkl")

joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# Calculate training accuracy
y_train_pred = model.predict(X_train_tfidf)
train_accuracy = accuracy_score(y_train, y_train_pred)

print("\nTRAINING ACCURACY:")
print(f"{train_accuracy * 100:.2f}%")

print("\nTESTING ACCURACY:")
print(f"{accuracy * 100:.2f}%")


# ==========================================
# INDIVIDUAL TICKET ACCURACY AND CONFIDENCE
# ==========================================

# Create a results table
ticket_results = pd.DataFrame({
    "Ticket Description": X_test.values,
    "Actual Category": y_test.values,
    "Predicted Category": y_pred
})

# Check whether each prediction is correct
ticket_results["Correct"] = (
    ticket_results["Actual Category"] ==
    ticket_results["Predicted Category"]
)

# Calculate prediction confidence
probabilities = model.predict_proba(X_test_tfidf)

ticket_results["Confidence"] = (
    probabilities.max(axis=1) * 100
)

# Display the first 20 ticket results
print("\nINDIVIDUAL TICKET EVALUATION")
print("--------------------------------")

for _, row in ticket_results.head(20).iterrows():

    print("\nTicket:", row["Ticket Description"])
    print("Actual Category:", row["Actual Category"])
    print("Predicted Category:", row["Predicted Category"])
    print(f"Confidence: {row['Confidence']:.2f}%")

    if row["Correct"]:
        print("Result: CORRECT")
    else:
        print("Result: INCORRECT")

# Overall individual evaluation summary
print("\nTICKET EVALUATION SUMMARY")
print("--------------------------------")

print("Total tickets evaluated:", len(ticket_results))

print("Correct predictions:",
      ticket_results["Correct"].sum())

print("Incorrect predictions:",
      (~ticket_results["Correct"]).sum())

print("Overall accuracy:",
      f"{ticket_results['Correct'].mean() * 100:.2f}%")
