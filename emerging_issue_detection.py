
import pandas as pd

# Load the dataset containing cluster assignments

df = pd.read_csv(
    "data/processed/support_tickets_with_clusters.csv"
)

print("DATASET LOADED SUCCESSFULLY")
print("---------------------------")

print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

# Convert ticket creation date into datetime format

df["created_at"] = pd.to_datetime(df["created_at"])

# Create a year-month column

df["year_month"] = df["created_at"].dt.to_period("M")

print("\nDate range:")
print("Start:", df["created_at"].min())
print("End:", df["created_at"].max())

print("\nSample records:")
print(df[["created_at", "year_month", "cluster"]].head())


# CALCULATE MONTHLY TICKET COUNTS FOR EACH CLUSTER

monthly_cluster_counts = pd.crosstab(
    df["year_month"],
    df["cluster"]
)

print("\nMONTHLY TICKET COUNTS BY CLUSTER")
print("--------------------------------")

print(monthly_cluster_counts.to_string())

print("\nMonthly data shape:", monthly_cluster_counts.shape)


# CALCULATE MONTHLY CLUSTER PERCENTAGES

monthly_cluster_percentages = (
    monthly_cluster_counts
    .div(monthly_cluster_counts.sum(axis=1), axis=0)
    * 100
)

print("\nMONTHLY CLUSTER DISTRIBUTION (%)")
print("--------------------------------")

print(monthly_cluster_percentages.round(2).to_string())


# CALCULATE MONTH-OVER-MONTH PERCENTAGE CHANGES

monthly_percentage_change = monthly_cluster_percentages.diff()

print("\nMONTH-OVER-MONTH CLUSTER PERCENTAGE CHANGE")
print("------------------------------------------")

print(monthly_percentage_change.round(2).to_string())

print("\nLATEST MONTH'S PERCENTAGE CHANGE")
print("--------------------------------")

print(monthly_percentage_change.tail(3).round(2).to_string())

print("\nSEPTEMBER 2023 CLUSTER PERCENTAGE CHANGE")
print("----------------------------------------")

september_change = monthly_percentage_change.loc[
    pd.Period("2023-09", freq="M")
]

print(september_change.round(2))

# Calculate rolling 3-month average for each cluster
rolling_cluster_percentages = monthly_cluster_percentages.rolling(
    window=3
).mean()

print("\nROLLING 3-MONTH CLUSTER PERCENTAGES")
print("-----------------------------------")
print(rolling_cluster_percentages.tail(6).round(2))

# Calculate month-over-month change in rolling averages
rolling_percentage_change = rolling_cluster_percentages.diff()

print("\nCHANGE IN ROLLING 3-MONTH AVERAGES")
print("---------------------------------")
print(rolling_percentage_change.tail(6).round(2))

# Compare the latest 3 months with the previous 3 months

baseline_percentages = monthly_cluster_percentages.iloc[-6:-3].mean()

recent_percentages = monthly_cluster_percentages.iloc[-3:].mean()

# Calculate percentage-point increase
percentage_point_increase = recent_percentages - baseline_percentages

# Count tickets in the latest 3 months
recent_ticket_counts = monthly_cluster_counts.iloc[-3:].sum()

# Define alert conditions
emerging_issue_alerts = (
    (percentage_point_increase >= 5) &
    (recent_ticket_counts >= 50)
)

print("\nEMERGING ISSUE DETECTION")
print("-----------------------")

results = pd.DataFrame({
    "baseline_percentage": baseline_percentages,
    "recent_percentage": recent_percentages,
    "percentage_point_increase": percentage_point_increase,
    "recent_ticket_count": recent_ticket_counts,
    "emerging_issue_alert": emerging_issue_alerts
})

# Display all columns without truncation
print(results.round(2).to_string())

print("\nALERT SUMMARY")
print("-------------")

if emerging_issue_alerts.any():
    for cluster_id in emerging_issue_alerts[emerging_issue_alerts].index:
        increase = percentage_point_increase[cluster_id]
        ticket_count = recent_ticket_counts[cluster_id]

        print(
            f"ALERT: Cluster {cluster_id} is showing emerging activity. "
            f"Share increased by {increase:.2f} percentage points, "
            f"with {ticket_count} tickets in the recent period."
        )
else:
    print("No emerging issues detected in the latest comparison period.")

# Save emerging issue detection results

output_path = "data/processed/emerging_issue_results.csv"

results.to_csv(output_path, index=True)

print("\nEMERGING ISSUE RESULTS SAVED")
print("----------------------------")
print("File location:", output_path)