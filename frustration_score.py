
import pandas as pd

# Load the dataset containing sentiment, urgency and cluster results
df = pd.read_csv(
    "data/processed/support_tickets_with_clusters.csv"
)

print("DATASET LOADED SUCCESSFULLY")
print("--------------------------------")

print("Dataset shape:", df.shape)

# Check the columns required for our frustration score
required_columns = [
    "ticket_id",
    "sentiment",
    "priority",
    "previous_tickets",
    "reopen_count"
]

print("\nREQUIRED COLUMNS CHECK")
print("----------------------")

for column in required_columns:
    if column in df.columns:
        print(f"{column}: Available")
    else:
        print(f"{column}: MISSING")

# Display sample records
print("\nSAMPLE DATA")
print("-----------")

print(df[required_columns].head(10).to_string(index=False))

# Check missing values
print("\nMISSING VALUES")
print("--------------")

print(df[required_columns].isnull().sum())


# -----------------------------------------
# CUSTOMER FRUSTRATION SCORE CALCULATION
# -----------------------------------------

# 1. Sentiment score (maximum 30)
sentiment_points = {
    "Negative": 30,
    "Neutral": 10,
    "Positive": 0
}

df["sentiment_score"] = df["sentiment"].map(sentiment_points)


# 2. Priority score (maximum 25)
priority_points = {
    "Urgent": 25,
    "High": 20,
    "Medium": 10,
    "Low": 0
}

df["priority_score"] = df["priority"].map(priority_points)


# 3. Previous ticket score (maximum 25)
def calculate_previous_ticket_score(count):
    if count == 0:
        return 0
    elif count <= 2:
        return 5
    elif count <= 4:
        return 15
    else:
        return 25


df["previous_ticket_score"] = (
    df["previous_tickets"].apply(calculate_previous_ticket_score)
)


# 4. Reopen count score (maximum 20)
def calculate_reopen_score(count):
    if count == 0:
        return 0
    elif count == 1:
        return 5
    elif count == 2:
        return 10
    else:
        return 20


df["reopen_score"] = df["reopen_count"].apply(calculate_reopen_score)


# 5. Calculate final frustration score
df["frustration_score"] = (
    df["sentiment_score"]
    + df["priority_score"]
    + df["previous_ticket_score"]
    + df["reopen_score"]
)

print("\nFRUSTRATION SCORE CALCULATED")
print("----------------------------")

print(
    df[
        [
            "sentiment_score",
            "priority_score",
            "previous_ticket_score",
            "reopen_score",
            "frustration_score"
        ]
    ].head(10).to_string(index=False)
)

print("\nFRUSTRATION SCORE SUMMARY")
print("-------------------------")

print(df["frustration_score"].describe())


# -----------------------------------------
# FRUSTRATION LEVEL CLASSIFICATION
# -----------------------------------------

def classify_frustration(score):

    if score < 30:
        return "Low"

    elif score < 60:
        return "Moderate"

    elif score < 80:
        return "High"

    else:
        return "Critical"


df["frustration_level"] = (
    df["frustration_score"].apply(classify_frustration)
)


# Display frustration level distribution
print("\nFRUSTRATION LEVEL DISTRIBUTION")
print("--------------------------------")

level_counts = df["frustration_level"].value_counts()

print(level_counts)

print("\nFRUSTRATION LEVEL PERCENTAGES")
print("--------------------------------")

level_percentages = (
    df["frustration_level"].value_counts(normalize=True) * 100
)

print(level_percentages.round(2))


# -----------------------------------------
# FRUSTRATION SCORE EXPLANATIONS
# -----------------------------------------


def generate_frustration_explanation(row):

    reasons = []

    # Sentiment explanation
    if row["sentiment"] == "Negative":
        reasons.append("Negative sentiment (+30)")

    elif row["sentiment"] == "Neutral":
        reasons.append("Neutral sentiment (+10)")

    # Priority explanation
    if row["priority"] == "Urgent":
        reasons.append("Urgent priority (+25)")

    elif row["priority"] == "High":
        reasons.append("High priority (+20)")

    elif row["priority"] == "Medium":
        reasons.append("Medium priority (+10)")

    # Previous ticket history
    if row["previous_tickets"] >= 5:
        reasons.append("Frequent previous tickets (+25)")

    elif row["previous_tickets"] >= 3:
        reasons.append("Multiple previous tickets (+15)")

    elif row["previous_tickets"] >= 1:
        reasons.append("Previous ticket history (+5)")

    # Reopen count
    if row["reopen_count"] >= 3:
        reasons.append("Repeated reopenings (+20)")

    elif row["reopen_count"] == 2:
        reasons.append("Reopened twice (+10)")

    elif row["reopen_count"] == 1:
        reasons.append("Reopened once (+5)")

    if not reasons:
        return "No additional escalation points"

    return "; ".join(reasons)



df["frustration_explanation"] = df.apply(
    generate_frustration_explanation,
    axis=1
)


print("\nFRUSTRATION SCORE EXPLANATION SAMPLES")
print("-------------------------------------")

print(
    df[
        [
            "ticket_id",
            "frustration_score",
            "frustration_level",
            "frustration_explanation"
        ]
    ].head(10).to_string(index=False)
)


# -----------------------------------------
# FINAL SCORE VALIDATION
# -----------------------------------------

calculated_total = (
    df["sentiment_score"]
    + df["priority_score"]
    + df["previous_ticket_score"]
    + df["reopen_score"]
)

print("\nFINAL SCORE VALIDATION")
print("----------------------")

print(
    "All scores match:",
    (calculated_total == df["frustration_score"]).all()
)

print(
    "Missing frustration scores:",
    df["frustration_score"].isnull().sum()
)

# -----------------------------------------
# SAVE FINAL DATASET
# -----------------------------------------

output_path = (
    "data/processed/support_tickets_with_frustration.csv"
)

df.to_csv(output_path, index=False)

print("\nFRUSTRATION DATASET SAVED")
print("-------------------------")
print("File:", output_path)
print("Dataset shape:", df.shape)

