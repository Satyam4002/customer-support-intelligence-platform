import pandas as pd
from pathlib import Path

# 1. Define the input and output file paths
input_path = Path("data/raw/support_tickets_english.csv")
output_path = Path("data/processed/cleaned_support_tickets.csv")

# 2. Check whether the original dataset exists
if not input_path.exists():
    raise FileNotFoundError("Original dataset not found!")

# 3. Load the original dataset
df = pd.read_csv(input_path)

print("Original number of rows:", len(df))

# 4. Remove duplicate tickets using ticket_id
df = df.drop_duplicates(subset="ticket_id")


# 5. Create a separate cleaned text column for NLP
df["issue_description_clean"] = (
    df["issue_description"]
    .astype("string")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

# 6. Convert created_at into a proper date and time format
df["created_at"] = pd.to_datetime(
    df["created_at"],
    errors="coerce"
)

# 7. Convert numeric columns into numeric data types
numeric_columns = [
    "previous_tickets",
    "reopen_count",
    "customer_satisfaction_score"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 8. Remove rows with missing essential information
df = df.dropna(
    subset=[
        "ticket_id",
        "created_at",
        "issue_description",
        "category",
        "priority"
    ]
)

# 9. Create the processed data folder if it doesn't exist
output_path.parent.mkdir(parents=True, exist_ok=True)

# 10. Save the cleaned dataset
df.to_csv(output_path, index=False)

print("\nCleaning completed!")
print("Final number of rows:", len(df))
print("Total columns:", len(df.columns))
print("Saved to:", output_path)
print("\nRemaining missing values:")
print(df.isnull().sum())