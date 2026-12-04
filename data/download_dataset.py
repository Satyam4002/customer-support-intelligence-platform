
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# 1. Dataset details
DATASET_NAME = "s2pidape/support-ticket-dataset"
CONFIG_NAME = "humans_only"
SPLIT_NAME = "train"

TARGET_TICKETS = 15000

# 2. Output location
OUTPUT_PATH = Path("data/raw/support_tickets_english.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Connecting to Hugging Face...")
print("Loading the support ticket dataset...")

# 3. Load dataset in streaming mode
dataset = load_dataset(
    DATASET_NAME,
    CONFIG_NAME,
    split=SPLIT_NAME,
    streaming=True
)

# 4. Shuffle the stream to avoid taking only the earliest tickets
dataset = dataset.shuffle(
    seed=42,
    buffer_size=100000
)

# 5. Collect English tickets only
selected_tickets = []

print("Collecting English tickets...")

for ticket in dataset:
    if ticket.get("language") == "English":

        # Keep useful project columns only.
        # Exclude names, emails and other personal details.
        selected_tickets.append({
            "ticket_id": ticket.get("ticket_id"),
            "created_at": ticket.get("created_at"),
            "issue_description": ticket.get("issue_description"),
            "category": ticket.get("category"),
            "issue_type_id": ticket.get("issue_type_id"),
            "product": ticket.get("product"),
            "channel": ticket.get("channel"),
            "region": ticket.get("region"),
            "priority": ticket.get("priority"),
            "previous_tickets": ticket.get("previous_tickets"),
            "reopen_count": ticket.get("reopen_count"),
            "customer_satisfaction_score": ticket.get(
                "customer_satisfaction_score"
            )
        })

        if len(selected_tickets) % 1000 == 0:
            print(f"Collected {len(selected_tickets):,} tickets")

        if len(selected_tickets) >= TARGET_TICKETS:
            break

# 6. Check whether enough tickets were collected
if not selected_tickets:
    raise RuntimeError("No English tickets were found.")

# 7. Convert to DataFrame and save as CSV
df = pd.DataFrame(selected_tickets)

df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

# 8. Display download summary
print("\nDownload completed!")
print(f"Total tickets: {len(df):,}")
print(f"Total columns: {len(df.columns)}")
print(f"Saved file: {OUTPUT_PATH}")
print("\nFirst five tickets:")
print(df.head())
