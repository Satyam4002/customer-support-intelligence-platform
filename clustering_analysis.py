
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


# ==========================================================
# 1. LOAD THE DATASET
# ==========================================================

df = pd.read_csv(
    "data/processed/support_tickets_with_urgency.csv"
)

print("CLUSTERING DATASET")
print("------------------")

print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nOriginal sample ticket descriptions:")
print(df["issue_description_clean"].head())


# ==========================================================
# 2. REMOVE REPETITIVE TEMPLATE PHRASES
# ==========================================================


template_phrases = [
    # Previously identified repetitive endings
    "let me know what you need from me",
    "this is fairly urgent for us",
    "we're a bit stuck",
    "happy to share more detail",
    "it's been happening since yesterday",
    "please advise",
    "thanks in advance",

    # Repetitive greetings
    "hi there",
    "hi team",
    "hello",
    "good morning",
    "hey",

    # Repetitive opening templates
    "i'm having an issue",
    "been struggling with this",
    "not sure this is the right place",
    "reaching out because",
    "need some help here",
    "hoping you can help",
    "quick question"
]

df["issue_description_for_clustering"] = (
    df["issue_description_clean"]
)

for phrase in template_phrases:

    df["issue_description_for_clustering"] = (
        df["issue_description_for_clustering"]
        .str.replace(phrase, "", regex=False)
    )


# ==========================================================
# 3. CLEAN THE MODIFIED DESCRIPTIONS
# ==========================================================


# Clean extra spaces and leftover punctuation

df["issue_description_for_clustering"] = (
    df["issue_description_for_clustering"]
    .str.replace(r"[.,:;!?-]+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)


print("\nTEMPLATE CLEANING RESULTS")
print("-------------------------")

print("Original description:")
print(df["issue_description_clean"].iloc[0])

print("\nDescription prepared for clustering:")
print(df["issue_description_for_clustering"].iloc[0])


# ==========================================================
# 4. CHECK FOR EMPTY DESCRIPTIONS
# ==========================================================

empty_descriptions = (
    df["issue_description_for_clustering"].isna()
    | df["issue_description_for_clustering"].eq("")
)

print("\nEmpty descriptions:", empty_descriptions.sum())

if empty_descriptions.any():
    print("Removing empty descriptions for clustering...")
    df = df.loc[~empty_descriptions].copy()

print("Dataset shape after checking descriptions:", df.shape)


# ==========================================================
# 5. CONVERT TEXT INTO TF-IDF FEATURES
# ==========================================================

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

tfidf_matrix = vectorizer.fit_transform(
    df["issue_description_for_clustering"]
)

print("\nTF-IDF VECTORIZATION")
print("--------------------")

print("TF-IDF matrix shape:", tfidf_matrix.shape)

print(
    "Number of unique features:",
    len(vectorizer.get_feature_names_out())
)


# ==========================================================
# 6. FIND A SUITABLE NUMBER OF CLUSTERS
#    USING THE ELBOW METHOD
# ==========================================================

inertia_values = []

cluster_range = range(2, 13)

print("\nTESTING DIFFERENT NUMBERS OF CLUSTERS")
print("-------------------------------------")

for k in cluster_range:

    kmeans_test = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans_test.fit(tfidf_matrix)

    inertia_values.append(kmeans_test.inertia_)

    print(
        f"Clusters: {k}, "
        f"Inertia: {kmeans_test.inertia_:.2f}"
    )


# ==========================================================
# 7. PLOT THE ELBOW METHOD
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(cluster_range),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.xticks(list(cluster_range))
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================================
# 8. TRAIN THE FINAL K-MEANS MODEL
#    K = 6 IS AN EXPERIMENTAL STARTING VALUE
# ==========================================================

kmeans = KMeans(
    n_clusters=6,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(tfidf_matrix)
# Compare clusters with the original ticket categories

print("\nCLUSTER VS ORIGINAL CATEGORY")
print("-----------------------------")

cluster_category_table = pd.crosstab(
    df["cluster"],
    df["category"]
)

print(cluster_category_table.to_string())

print("\nCATEGORY DISTRIBUTION WITHIN EACH CLUSTER (%)")
print("----------------------------------------------")

cluster_category_percentage = pd.crosstab(
    df["cluster"],
    df["category"],
    normalize="index"
) * 100

print(cluster_category_percentage.round(2).to_string())


print("\nCLUSTER ASSIGNMENT RESULTS")
print("-------------------------")

cluster_counts = df["cluster"].value_counts().sort_index()

print(cluster_counts)

print("\nCLUSTER PERCENTAGES")
print("-------------------")

print(
    (cluster_counts / len(df) * 100).round(2)
)


# ==========================================================
# 9. DISPLAY THE MOST IMPORTANT WORDS
#    IN EACH CLUSTER
# ==========================================================

terms = vectorizer.get_feature_names_out()

print("\nTOP WORDS IN EACH CLUSTER")
print("-------------------------")

for cluster_number in range(6):

    center = kmeans.cluster_centers_[cluster_number]

    top_indices = center.argsort()[-10:][::-1]

    top_words = [
        terms[index]
        for index in top_indices
    ]

    print(f"\nCluster {cluster_number}:")
    print(", ".join(top_words))


# ==========================================================
# 10. INSPECT SAMPLE TICKETS FROM EACH CLUSTER
# ==========================================================

print("\nSAMPLE TICKETS FROM EACH CLUSTER")
print("--------------------------------")

for cluster_number in range(6):

    print("\n" + "=" * 60)
    print(f"CLUSTER {cluster_number}")
    print("=" * 60)

    cluster_tickets = df[
        df["cluster"] == cluster_number
    ]

    samples = cluster_tickets.sample(
        n=min(5, len(cluster_tickets)),
        random_state=42
    )

    for index, row in samples.iterrows():

        print("\nTicket:", row["ticket_id"])

        print(
            "Description:",
            row["issue_description_for_clustering"]
        )


# ==========================================================
# 11. ANALYZE REPEATED TEMPLATE PHRASES
# ==========================================================

print("\nREPEATED TEMPLATE PHRASE ANALYSIS")
print("---------------------------------")

original_df = pd.read_csv(
    "data/processed/support_tickets_with_urgency.csv"
)

for phrase in template_phrases:

    count = original_df["issue_description_clean"].str.contains(
        phrase,
        regex=False,
        na=False
    ).sum()

    percentage = (
        count / len(original_df)
    ) * 100

    print(
        f"{phrase}: {count} tickets "
        f"({percentage:.2f}%)"
    )


print("\nCLUSTERING ANALYSIS COMPLETED")
print("-----------------------------")


# TEMPORARY ANALYSIS: COMMON OPENING PHRASES

opening_phrases = [
    "hi there",
    "hi team",
    "hello",
    "good morning",
    "good afternoon",
    "hey",
    "i'm having an issue",
    "i am having an issue",
    "i'm struggling with this",
    "been struggling with this",
    "not sure this is the right place",
    "reaching out because",
    "need some help here",
    "hoping you can help",
    "quick question"
]

print("\nCOMMON OPENING PHRASE ANALYSIS")
print("--------------------------------")

for phrase in opening_phrases:

    count = df["issue_description_clean"].str.contains(
        phrase,
        regex=False,
        na=False
    ).sum()

    percentage = count / len(df) * 100

    print(
        f"{phrase}: {count} tickets "
        f"({percentage:.2f}%)"
    )

# SAVE DATASET WITH CLUSTER ASSIGNMENTS

output_path = "data/processed/support_tickets_with_clusters.csv"

df.to_csv(output_path, index=False)

print("\nCLUSTERED DATASET SAVED")
print(f"File location: {output_path}")
print(f"Dataset shape: {df.shape}")

# VISUALIZE CLUSTER SIZES

import matplotlib.pyplot as plt

cluster_counts = df["cluster"].value_counts().sort_index()

plt.figure(figsize=(10, 6))

plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

plt.title("Customer Support Ticket Distribution Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Number of Tickets")

plt.tight_layout()
plt.savefig("data/processed/cluster_distribution.png", dpi=300)

plt.show()
