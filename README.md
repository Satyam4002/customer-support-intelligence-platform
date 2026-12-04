# AI-Powered Customer Support Intelligence Platform

An end-to-end data analytics and machine learning project that analyzes customer support tickets to uncover recurring issues, understand customer sentiment, identify potentially urgent cases, and monitor changes in support trends.

The project combines Python, Natural Language Processing (NLP), Machine Learning, and Power BI to transform raw support ticket data into useful operational insights.

## Project Overview

Customer support teams handle large volumes of tickets every day. Identifying common problems, understanding customer concerns, and recognizing repeated support interactions can be challenging when information is spread across thousands of records.

This project explores how data analysis and machine learning can help organize support tickets and highlight patterns that may require attention.

The platform currently includes ticket classification, sentiment analysis, urgency flagging, complaint clustering, emerging issue monitoring, and a customer frustration scoring system.

## Key Features

### 1. Support Ticket Classification
- Uses TF-IDF to convert ticket descriptions into numerical features.
- Uses Logistic Regression to classify tickets into predefined issue categories.
- Supports 11 issue categories.

### 2. Customer Sentiment Analysis
- Uses VADER sentiment analysis.
- Classifies ticket descriptions as Positive, Negative, or Neutral.
- Calculates sentiment scores for further analysis.

### 3. Urgency Identification
- Combines ticket priority with sentiment results.
- Flags tickets that have High or Urgent priority and Negative sentiment.
- Provides a preliminary method for identifying tickets that may need attention.

### 4. Complaint Clustering
- Uses TF-IDF features and K-Means clustering.
- Groups similar ticket descriptions into six clusters.
- Helps explore recurring themes that may not be immediately visible from predefined categories.

### 5. Emerging Issue Detection
- Compares recent complaint-cluster activity with an earlier baseline period.
- Uses a rolling three-month comparison.
- Raises an alert when the cluster share increases by at least five percentage points and the recent period contains at least 50 tickets.

### 6. Customer Frustration Scoring
A rule-based scoring system that combines four signals:

- Sentiment
- Ticket priority
- Previous ticket history
- Reopen count

Each ticket receives a score between 0 and 100, with an explanation of the factors contributing to its score.

Frustration levels are grouped into Low, Moderate, High, and Critical.

### 7. Power BI Dashboard

The Power BI report contains three analytical pages:

**Support Overview**
- Total support tickets
- Average frustration score
- High and Critical frustration tickets
- Customer sentiment distribution
- Ticket priority distribution
- Issue category distribution
- Monthly ticket trends

**Customer Experience**
- Sentiment by ticket priority
- Reopened ticket distribution
- Previous ticket history
- Average satisfaction by issue category
- Average customer satisfaction KPI

**Issue Intelligence**
- Emerging issue detection table
- Emerging issue alert KPI
- Ticket distribution across clusters
- Monthly cluster trends
- Cluster activity changes

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and analysis |
| Pandas | Data cleaning and manipulation |
| Scikit-learn | Machine learning and clustering |
| TF-IDF | Text feature extraction |
| Logistic Regression | Ticket classification |
| K-Means | Complaint clustering |
| VADER | Sentiment analysis |
| Matplotlib | Data visualization |
| Power BI | Interactive analytics dashboard |
| Git and GitHub | Version control and project hosting |
| Streamlit | Planned interactive application interface |

## Dataset

The project uses the Support Ticket Dataset available on Hugging Face:

https://huggingface.co/datasets/s2pidape/support-ticket-dataset

Dataset configuration: `humans_only`

The project uses a sample of 15,000 English-language support tickets.

The selected records contain ticket descriptions, timestamps, issue categories, priority levels, product information, previous ticket counts, reopen counts, and customer satisfaction ratings.

The dataset is synthetic. Therefore, the results demonstrate the analytical workflow and should not be interpreted as findings about actual customers or a real company's support operations.

## Project Structure

```text
customer_support_intelligence/
│
├── data/
│   ├── raw/
│   │   └── support_tickets_english.csv
│   │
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
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Satyam4002/customer-support-intelligence-platform.git
```

### 2. Navigate to the project folder

```bash
cd customer-support-intelligence-platform
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the analysis scripts

The scripts can be executed individually in the appropriate processing order.

For example:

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

The scripts generate processed datasets and model files used by the analysis workflow.

## Important Methodological Notes

- The classification model achieved 100% accuracy on the current held-out test split. This unusually high result requires caution, particularly because the dataset is synthetic and contains recurring text patterns.
- Manually written test examples have shown that some predictions can have low confidence or incorrect semantic classifications.
- VADER is a general-purpose sentiment tool and may misinterpret context in customer support messages.
- Urgency identification is currently rule-based rather than a separately trained predictive model.
- Complaint clusters are exploratory groups and do not necessarily represent six distinct business issues.
- Emerging issue detection uses transparent threshold-based rules and has not been validated as a production alerting system.
- The frustration score is an experimental escalation indicator, not a clinically or operationally validated measure of customer frustration.
- Missing customer satisfaction ratings are preserved rather than artificially filled.

## Future Improvements

- Develop an interactive Streamlit application.
- Improve ticket classification using more robust NLP techniques.
- Evaluate model generalization with additional real-world or independently sourced data.
- Improve complaint cluster interpretability.
- Add interactive ticket-level exploration and filtering.
- Introduce more advanced anomaly detection for emerging issues.
- Improve monitoring and evaluation of the frustration scoring approach.

## Project Objective

The objective is to demonstrate how data engineering, NLP, machine learning, and business intelligence can work together to convert unstructured customer support information into structured insights that support better investigation and decision-making.

## Author

**Satyam**

GitHub: https://github.com/Satyam4002
