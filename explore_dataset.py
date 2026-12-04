import pandas as pd
from pathlib import Path

# 1. Load the cleaned dataset
file_path = Path("data/processed/cleaned_support_tickets.csv")

df = pd.read_csv(file_path)

# 2. Display basic dataset information
print("\n========== DATASET OVERVIEW ==========")
print("Total tickets:", len(df))
print("Total categories:", df["category"].nunique())

# 3. Count tickets in each category
print("\n========== TICKET CATEGORY DISTRIBUTION ==========")

category_counts = df["category"].value_counts()

print(category_counts)

# 4. Count tickets by priority
print("\n========== TICKET PRIORITY DISTRIBUTION ==========")

priority_counts = df["priority"].value_counts()

print(priority_counts)

# 5. Analyze ticket volume over time
print("\n========== TICKET VOLUME BY YEAR ==========")

df["created_at"] = pd.to_datetime(df["created_at"])

df["year"] = df["created_at"].dt.year

yearly_counts = df["year"].value_counts().sort_index()

print(yearly_counts)

# 6. Analyze ticket volume by month
print("\n========== MONTHLY TICKET VOLUME ==========")

df["month"] = df["created_at"].dt.to_period("M")

monthly_counts = df["month"].value_counts().sort_index()

print(monthly_counts)

# 7. Analyze repeat customer contacts
print("\n========== PREVIOUS TICKETS DISTRIBUTION ==========")

previous_ticket_counts = df["previous_tickets"].value_counts().sort_index()

print(previous_ticket_counts)

print("\n========== REOPENED TICKETS DISTRIBUTION ==========")

reopen_counts = df["reopen_count"].value_counts().sort_index()

print(reopen_counts)

# 8. Analyze customer satisfaction
print("\n========== CUSTOMER SATISFACTION DISTRIBUTION ==========")

satisfaction_counts = (
    df["customer_satisfaction_score"]
    .value_counts()
    .sort_index()
)

print(satisfaction_counts)

print("\n========== SATISFACTION SUMMARY ==========")

print(
    df["customer_satisfaction_score"].describe()
)

# 9. Average satisfaction by ticket category

print("\n========== SATISFACTION BY CATEGORY ==========")

category_satisfaction = (
    df.groupby("category")["customer_satisfaction_score"]
    .mean()
    .sort_values(ascending=False)
)

print(category_satisfaction.round(2))