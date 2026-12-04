import pandas as pd
from pathlib import Path

# Define the location of our sentiment dataset
DATA_PATH = Path(
    "data/processed/support_tickets_with_sentiment.csv"
)

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Display basic information
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 tickets:")
print(
    df[
        ["issue_description_clean", "priority", "sentiment"]
    ].head()
)

# Analyze existing ticket priority distribution

print("\nTICKET PRIORITY DISTRIBUTION")
print("----------------------------")

priority_counts = df["priority"].value_counts()

print(priority_counts)

# Calculate priority percentages

print("\nPRIORITY PERCENTAGES")
print("--------------------")

priority_percentages = (
    df["priority"].value_counts(normalize=True) * 100
)

print(priority_percentages.round(2))

# Analyze the relationship between sentiment and priority

print("\nSENTIMENT VS PRIORITY")
print("---------------------")

sentiment_priority = pd.crosstab(
    df["priority"],
    df["sentiment"]
)

print(sentiment_priority)

# Calculate percentages within each priority level

print("\nSENTIMENT PERCENTAGES WITHIN EACH PRIORITY")
print("-------------------------------------------")

sentiment_priority_percent = pd.crosstab(
    df["priority"],
    df["sentiment"],
    normalize="index"
) * 100

print(sentiment_priority_percent.round(2))

# Identify tickets with both high priority and negative sentiment

df["urgency_flag"] = (
    df["priority"].isin(["High", "Urgent"]) &
    (df["sentiment"] == "Negative")
)

print("\nHIGH-PRIORITY TICKETS WITH NEGATIVE SENTIMENT")
print("---------------------------------------------")

print(df["urgency_flag"].value_counts())

print("\nURGENCY FLAG PERCENTAGES")
print("------------------------")

print(
    (df["urgency_flag"].value_counts(normalize=True) * 100).round(2)
)

# Save the dataset with urgency indicators

output_path = "data/processed/support_tickets_with_urgency.csv"

df.to_csv(output_path, index=False)

print(f"\nDataset saved successfully: {output_path}")

# Verify the saved urgency dataset

check_df = pd.read_csv(output_path)

print("\nSAVED DATASET VERIFICATION")
print("--------------------------")

print("Dataset shape:", check_df.shape)

print("\nUrgency flag column:")
print(check_df["urgency_flag"].value_counts())

print("\nMissing values in urgency_flag:")
print(check_df["urgency_flag"].isnull().sum())