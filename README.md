# IMDb Movie Review Sentiment Analysis

A Natural Language Processing (NLP) and Machine Learning project that classifies movie reviews as **positive** or **negative** using the IMDb Large Movie Review Dataset.

## Live Demo

🚀 [Try IMDb Sentiment Analysis](YOUR_STREAMLIT_APP_URL)

## Project Overview

This project explores how machine learning algorithms can understand textual movie reviews and classify their sentiment.

The workflow includes:
- Dataset loading and exploratory data analysis
- Text preprocessing and cleaning
- Text vectorization using Bag of Words and TF-IDF
- Model training using Multinomial Naive Bayes and Logistic Regression
- Model evaluation and comparison
- Saving the selected model using Joblib
- Building an interactive Streamlit application

## Dataset

**Source:** IMDb Large Movie Review Dataset (Maas et al.)

The original archive contains labelled training and testing reviews, along with an additional unlabelled collection. This project uses the labelled positive and negative reviews for supervised classification.

| Dataset split | Positive | Negative | Total |
|---|---:|---:|---:|
| Training | 12,500 | 12,500 | 25,000 |
| Testing | 12,500 | 12,500 | 25,000 |
| **Total** | **25,000** | **25,000** | **50,000** |

The unlabelled reviews are excluded from model training and evaluation.

### Dataset fields

| Column | Description |
|---|---|
| `review` | Original movie review text |
| `sentiment` | Sentiment label (`pos` or `neg`) |
| `split` | Original dataset partition (`train` or `test`) |

## Exploratory Data Analysis

The notebook examines:
- Dataset dimensions and data types
- Missing values
- Sentiment class distribution
- Positive and negative review examples
- Review length distribution
- Duplicate reviews and overlap between training and testing data

The labelled dataset is balanced, with 25,000 positive and 25,000 negative reviews.

## Text Preprocessing

The preprocessing function performs:

1. HTML tag removal using BeautifulSoup
2. URL removal using regular expressions
3. Lowercase conversion
4. Punctuation removal
5. Extra whitespace removal

The original review text is retained alongside the cleaned review.

## Feature Extraction

Two text vectorization techniques are explored:

**CountVectorizer (Bag of Words)**
- Converts text into word-frequency features.
- Represents each review using word counts.

**TfidfVectorizer**
- Assigns weights based on term frequency and inverse document frequency.
- Reduces the relative influence of words that are common across documents.

Both approaches use a maximum vocabulary size of 20,000 features in the model comparison experiments.

## Machine Learning Models

Four model combinations were evaluated:

1. CountVectorizer + Multinomial Naive Bayes
2. TF-IDF + Multinomial Naive Bayes
3. CountVectorizer + Logistic Regression
4. TF-IDF + Logistic Regression

Scikit-learn Pipelines combine feature extraction and classification.

## Model Performance

Results from the original notebook evaluation:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Count + Naive Bayes | 81.76% | 85.91% | 75.98% | 80.64% |
| TF-IDF + Naive Bayes | 83.47% | 87.14% | 78.52% | 82.61% |
| Count + Logistic Regression | 86.50% | 87.19% | 85.57% | 86.37% |
| **TF-IDF + Logistic Regression** | **88.32%** | **88.23%** | **88.44%** | **88.33%** |

Precision, recall and F1-score in this comparison are calculated for the positive class.

## Model Evaluation

### Model Comparison

![Model Comparison](assets/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)

### Selected model

**TF-IDF + Logistic Regression**

- Accuracy: 88.32%
- Precision: 88.23%
- Recall: 88.44%
- F1-score: 88.33%

The confusion matrix from the notebook:

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 11,025 | 1,475 |
| Positive | 1,445 | 11,055 |

## Evaluation Considerations

The original notebook compares all four model combinations using the official test split and selects the highest-performing model from those results.

It also identifies 123 review texts shared between the training and testing partitions. Consequently, the reported results should be interpreted as the original experiment's results, not as a duplicate-cleaned final benchmark.

A stronger follow-up experiment would select models using validation data and reserve an untouched test set for final evaluation, while investigating duplicate overlap.

## Streamlit Application

The trained pipeline is used in an interactive web application.

Users can enter a movie review and receive a predicted sentiment.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- NLTK
- BeautifulSoup
- Scikit-learn
- TF-IDF and CountVectorizer
- Logistic Regression
- Multinomial Naive Bayes
- Joblib
- Streamlit

## Project Structure

## Application Preview

![IMDb Sentiment Analysis App](assets/app_preview.png)

```text
IMDb-Sentiment-Analysis/
│
├── app.py
├── sentiment_model.joblib
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   └── IMDb_Sentiment_Analysis.ipynb
│
├── assets/
│   ├── sentiment_distribution.png
│   ├── review_length_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
│
└── data/
    └── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/MadeKarthik/IMDb-Sentiment-Analysis.git
cd IMDb-Sentiment-Analysis
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## Future Improvements

- Perform validation-based model selection.
- Investigate and handle duplicate reviews across splits.
- Experiment with n-grams and alternative text representations.
- Explore additional classification algorithms.
- Improve the Streamlit dashboard and prediction explanations.

## Author

**Karthikeya**

IMDb Movie Review Sentiment Analysis | NLP | Machine Learning

GitHub: [MadeKarthik](https://github.com/MadeKarthik)
