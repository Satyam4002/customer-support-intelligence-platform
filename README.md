# AI-Powered Customer Support Intelligence Platform

An end-to-end customer support analytics project that combines Python, Natural Language Processing (NLP), machine learning, Power BI, and Streamlit to turn support ticket data into actionable insights.

The project analyzes ticket categories, customer sentiment, urgency, recurring complaint themes, repeat-contact patterns, and changes in issue activity over time.

**Live Streamlit application:** https://customer-support-intelligence-platform-bpcfwjrpkxzmqg3umfd95v.streamlit.app/

## Project Overview

Customer support teams handle large volumes of tickets. Important patterns can be difficult to identify when ticket descriptions, customer history, priority, and satisfaction data are reviewed separately.

This platform brings those signals together through a reproducible Python analysis workflow, a Power BI report, and an interactive five-page Streamlit application.

## Key Features

### 1. Support Ticket Classification
- Converts ticket descriptions into numerical features using TF-IDF.
- Uses Logistic Regression to classify tickets into 11 predefined issue categories.
- Includes a saved classifier and TF-IDF vectorizer for application-time predictions.

### 2. Customer Sentiment Analysis
- Uses VADER sentiment analysis.
- Classifies ticket descriptions as Positive, Negative, or Neutral.
- Retains sentiment scores for further analysis.

### 3. Urgency Identification
- Combines ticket priority with sentiment.
- Flags tickets with High or Urgent priority and Negative sentiment.
- Provides a transparent, rule-based indicator for cases that may need attention.

### 4. Complaint Clustering
- Uses TF-IDF features and K-Means clustering.
- Groups similar ticket descriptions into six exploratory clusters.
- Helps surface recurring themes beyond the predefined ticket categories.

### 5. Emerging Issue Detection
- Compares recent complaint-cluster activity with an earlier baseline period.
- Uses a rolling three-month comparison.
- Raises an alert when a cluster's share increases by at least five percentage points and the recent period contains at least 50 tickets.

### 6. Customer Frustration Scoring
A transparent, rule-based score combines four signals:
- Sentiment
- Ticket priority
- Previous ticket history
- Reopen count

Each ticket receives a score from 0 to 100, along with an explanation of the contributing factors. Scores are grouped into Low, Moderate, High, and Critical levels.

This is an experimental escalation indicator, not a validated measure of customer emotion or a production decision system.

## Streamlit Application

The Streamlit application provides five interactive pages:

| Page | Purpose |
|---|---|
| **Support Overview** | High-level ticket volume, sentiment, priority, and frustration indicators |
| **Customer Experience** | Customer sentiment, repeat-contact patterns, satisfaction, and frustration analysis |
| **Issue Intelligence** | Complaint clusters and emerging issue activity |
| **Ticket Explorer** | Filter and inspect individual support tickets |
| **Live Ticket Analysis** | Analyze a new ticket using the saved classifier and scoring logic |

The interface includes animated visual elements and responsive dashboard styling. Animation effects are progressive enhancements; the dashboard's core data and analysis should remain usable when browser motion features are unavailable or reduced-motion preferences are enabled.

### Run the Streamlit application locally

1. Clone the repository:

   ```bash
   git clone https://github.com/Satyam4002/customer-support-intelligence-platform.git
   cd customer-support-intelligence-platform
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows PowerShell:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

The application expects the processed CSV files and saved model files shown in the project structure below to be present.

## Power BI Dashboard

The Power BI report provides three analytical pages:

**Support Overview**
- Total support tickets
- Average frustration score
- High and Critical frustration tickets
- Customer sentiment and ticket priority distributions
- Issue category distribution
- Monthly ticket trends

**Customer Experience**
- Sentiment by ticket priority
- Reopened ticket distribution
- Previous ticket history
- Average satisfaction by issue category
- Average customer satisfaction KPI

**Issue Intelligence**
- Emerging issue detection table and alert KPI
- Ticket distribution across clusters
- Monthly cluster trends
- Cluster activity changes

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and analysis |
| Pandas and NumPy | Data cleaning and numerical operations |
| Scikit-learn | TF-IDF, classification, and clustering |
| Logistic Regression | Ticket classification |
| K-Means | Complaint clustering |
| VADER Sentiment | Sentiment analysis |
| Matplotlib and Plotly | Data visualization |
| Streamlit | Interactive web application |
| Power BI | Business intelligence reporting |
| Joblib | Saving and loading trained models |
| Git and GitHub | Version control and project hosting |

## Dataset

The project uses the Support Ticket Dataset available on Hugging Face:

https://huggingface.co/datasets/s2pidape/support-ticket-dataset

- Dataset configuration: `humans_only`
- Project sample: 15,000 English-language support tickets

The selected records include ticket descriptions, timestamps, issue categories, priority levels, product information, previous ticket counts, reopen counts, and customer satisfaction ratings.

The dataset is synthetic. Results demonstrate an analytical workflow and should not be interpreted as findings about actual customers or a real company's support operations.

## Project Structure

```text
customer-support-intelligence-platform/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── download_dataset.py
│   ├── raw/
│   │   └── support_tickets_english.csv
│   └── processed/
│       ├── cleaned_support_tickets.csv
│       ├── support_tickets_with_sentiment.csv
│       ├── support_tickets_with_urgency.csv
│       ├── support_tickets_with_clusters.csv
│       ├── support_tickets_with_frustration.csv
│       └── emerging_issue_results.csv
│
├── models/
│   ├── ticket_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── app.py
├── clean_dataset.py
├── explore_dataset.py
├── prepare_tfidf.py
├── train_classifier.py
├── test_saved_model.py
├── sentiment_analysis.py
├── urgency_analysis.py
├── clustering_analysis.py
├── emerging_issue_detection.py
├── frustration_score.py
├── verify_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Analysis Workflow

The analysis scripts can be run individually in the following general order:

```bash
python clean_dataset.py
python explore_dataset.py
python prepare_tfidf.py
python train_classifier.py
python sentiment_analysis.py
python urgency_analysis.py
python clustering_analysis.py
python emerging_issue_detection.py
python frustration_score.py
```

These scripts generate the processed datasets and model files consumed by the dashboard. Run the workflow from the repository root so the relative data paths resolve correctly.

## Important Methodological Notes

- The classifier achieved 100% accuracy on the current held-out test split. This unusually high result requires caution because the dataset is synthetic and contains recurring text patterns.
- Manually written test examples have shown that some predictions can have low confidence or incorrect semantic classifications.
- VADER is a general-purpose sentiment tool and may misinterpret context in customer support messages.
- Urgency identification is rule-based rather than a separately trained predictive model.
- Complaint clusters are exploratory groups and do not necessarily represent six distinct business issues.
- Emerging issue detection uses transparent threshold-based rules and has not been validated as a production alerting system.
- The frustration score is an experimental escalation indicator, not a clinically or operationally validated measure.
- Missing customer satisfaction ratings are preserved rather than artificially filled.
- Saved scikit-learn models should be loaded with a compatible scikit-learn version. Keep the model training and application environments aligned when changing dependency versions.

## Future Improvements

- Evaluate model generalization with additional real-world or independently sourced data.
- Improve complaint cluster interpretability.
- Validate emerging issue alerts against additional time periods and independently reviewed examples.
- Improve monitoring and evaluation of the frustration scoring approach.
- Add automated tests for data processing, model inference, and dashboard behavior.

## Project Objective

The objective is to demonstrate how data engineering, NLP, machine learning, and business intelligence can work together to convert unstructured customer support information into structured insights that support better investigation and decision-making.

## Author

**Satyam**

GitHub: https://github.com/Satyam4002
