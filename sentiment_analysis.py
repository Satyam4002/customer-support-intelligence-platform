import pandas as pd
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Define the dataset location
DATA_PATH = Path("data/processed/cleaned_support_tickets.csv")

# Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Initialize the VADER sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

print("\nVADER sentiment analyzer initialized successfully!")

# Test VADER on sample support tickets

sample_tickets = [
    "I am very happy with your excellent customer support!",
    "I am extremely frustrated. Nothing is working!",
    "I have a question about my monthly invoice."
]

print("\nSAMPLE SENTIMENT ANALYSIS")
print("-------------------------")

for ticket in sample_tickets:

    scores = analyzer.polarity_scores(ticket)

    print("\nTicket:", ticket)
    print("Sentiment scores:", scores)

# Function to classify sentiment

def classify_sentiment(compound_score):

    if compound_score >= 0.05:
        return "Positive"

    elif compound_score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# Test sentiment classification

print("\nSENTIMENT CLASSIFICATION")
print("------------------------")

for ticket in sample_tickets:

    scores = analyzer.polarity_scores(ticket)

    sentiment = classify_sentiment(scores["compound"])

    print("\nTicket:", ticket)
    print("Compound score:", scores["compound"])
    print("Sentiment:", sentiment)

# Apply sentiment analysis to the complete dataset

print("\nAnalyzing sentiment for all support tickets...")

# Calculate sentiment scores for every ticket
scores = df["issue_description_clean"].apply(
    lambda text: analyzer.polarity_scores(str(text))
)

# Convert sentiment scores into separate columns
scores_df = pd.DataFrame(scores.tolist(), index=df.index)

# Add sentiment scores to the original dataset
df = pd.concat([df, scores_df], axis=1)

# Assign sentiment labels using compound scores
df["sentiment"] = df["compound"].apply(classify_sentiment)

print("Sentiment analysis completed!")

# Display sentiment distribution
print("\nSENTIMENT DISTRIBUTION")
print("----------------------")

print(df["sentiment"].value_counts())

# Display a few analyzed tickets
print("\nSAMPLE ANALYZED TICKETS")

print(
    df[
        ["issue_description_clean", "compound", "sentiment"]
    ].head(10).to_string(index=False)
)

# Save sentiment analysis results

OUTPUT_PATH = Path(
    "data/processed/support_tickets_with_sentiment.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nSentiment dataset saved successfully!")
print("Saved location:", OUTPUT_PATH)
print("Final dataset shape:", df.shape)