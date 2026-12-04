
import pandas as pd
from pathlib import Path

# 1. Locate the downloaded dataset
file_path = Path("data/raw/support_tickets_english.csv")

# 2. Check whether the file exists
if not file_path.exists():
    raise FileNotFoundError("Dataset file not found!")

# 3. Load the dataset
df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

# 4. Basic information
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

# 5. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Check duplicate tickets
print("\n========== DUPLICATE CHECK ==========")
print("Duplicate ticket IDs:", df["ticket_id"].duplicated().sum())

# 7. Check language-independent data quality
print("\n========== CATEGORY DISTRIBUTION ==========")
print(df["category"].value_counts())

print("\n========== PRIORITY DISTRIBUTION ==========")
print(df["priority"].value_counts())

# 8. Check dates
print("\n========== DATE RANGE ==========")
df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
print("Earliest date:", df["created_at"].min())
print("Latest date:", df["created_at"].max())

# 9. Check repeat-contact information
print("\n========== REPEAT CONTACT ==========")
print("Previous tickets:")
print(df["previous_tickets"].value_counts().sort_index())

print("\nReopened tickets:")
print(df["reopen_count"].value_counts().sort_index())

print("\n========== VERIFICATION COMPLETE ==========")
