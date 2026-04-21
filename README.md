## Misinformation Risk Scoring Tool (MRST)

------------------------------------------------------------------------

## 📌 Project Overview

This project implements a **Misinformation Risk Scoring Tool (MRST)**
that evaluates text (e.g., WhatsApp messages, news snippets, social
media posts) and assigns a **risk score between 0 and 1** indicating the
likelihood that the content may be misleading or emotionally
manipulative.

⚠️ Important:
This system does NOT perform fact-checking.
It estimates risk probability, not truth or falsehood.

------------------------------------------------------------------------

## 🎯 Objective

The goal of this project is to:

-   Detect potentially misleading or manipulative content.
-   Combine machine learning with emotional and topic-based signals.
-   Provide an explainable risk score.
-   Promote awareness about misinformation in digital communication.
-   Demonstrate responsible AI deployment in society.

------------------------------------------------------------------------

## 🏗️ System Architecture

User Input Text

↓

Text Preprocessing

↓

Logistic Regression Model (Primary Risk)

↓

Emotional Intensity Scoring

↓

Topic Sensitivity Detection

↓

Weighted Risk Aggregation

↓

Final Risk Score (0--1)

------------------------------------------------------------------------

## 🧩 Components of the System

### 1️⃣ Text Preprocessing

-   Lowercasing
-   Removal of punctuation
-   Stopword removal
-   TF-IDF vectorization

Purpose:
To convert raw text into numerical features suitable for machine
learning.

------------------------------------------------------------------------

### 2️⃣ Machine Learning Model

Model Used: - Logistic Regression

Why Logistic Regression? - Simple
- Interpretable
- Efficient for text classification
- Produces probability scores

Input: - TF-IDF features

Output: - Probability of misinformation

------------------------------------------------------------------------

### 3️⃣ Emotional Intensity Score

The system measures emotional manipulation signals such as:

-   Number of exclamation marks (!)
-   ALL CAPS words
-   Question marks (?)
-   Strong emotional keywords

Purpose:
Highly emotional content often correlates with misinformation spread.

------------------------------------------------------------------------

### 4️⃣ Topic Sensitivity Score

The system checks for high-risk topics like:

-   Elections
-   Vaccines
-   Government
-   Health cures
-   Conspiracies

Sensitive topics increase the overall risk score.

------------------------------------------------------------------------

### 5️⃣ Final Risk Score Calculation

Final Risk Score =
(0.6 × Model Probability)
+ (0.2 × Emotional Score)
+ (0.2 × Topic Sensitivity Score)

Default weights: - 60% Machine Learning
- 20% Emotional Intensity
- 20% Topic Sensitivity

The result is a value between 0 and 1.

------------------------------------------------------------------------

## 🖥️ User Interface (Streamlit App)

The notebook builds a Streamlit web application with:

-   Text input box
-   Real-time risk scoring
-   Risk level indicator (Low / Medium / High)
-   Visualizations (bar charts, feature breakdown)
-   Batch processing mode (CSV upload)
-   Downloadable results

------------------------------------------------------------------------

## 📊 Risk Interpretation

0.00--0.33 → Low Risk
0.34--0.66 → Medium Risk
0.67--1.00 → High Risk

Again:
This is risk estimation, not verification of truth.

------------------------------------------------------------------------

## 📁 Dataset Used

The system is trained on publicly available misinformation datasets such
as:

-   Fake news datasets
-   COVID misinformation datasets
-   Political misinformation datasets

These datasets are used to train the logistic regression classifier.

------------------------------------------------------------------------

## ⚙️ Technologies Used

-   Python
-   Scikit-learn
-   Pandas
-   NumPy
-   Matplotlib / Plotly
-   Streamlit
-   TF-IDF Vectorization
-   Logistic Regression

------------------------------------------------------------------------

## 🚀 How to Run the Project

### Step 1: Install Dependencies

pip install streamlit scikit-learn pandas numpy matplotlib

### Step 2: Open the Notebook

Run: MIST.ipynb

Execute all cells sequentially.

or 

Execute python files one-by-one.

### Step 3: Launch Streamlit App

streamlit run app.py

------------------------------------------------------------------------

## 🔍 Features

✔ Multi-signal risk scoring
✔ Explainable AI output
✔ Emotional intensity detection
✔ Topic sensitivity analysis
✔ Batch scoring capability
✔ Downloadable results
✔ Interactive web interface

------------------------------------------------------------------------

## ⚖️ Ethical Considerations

This tool:

-   Does NOT censor content.
-   Does NOT label content as "true" or "false."
-   Does NOT replace professional fact-checking.
-   Is intended for awareness and research.

Limitations:

-   May produce false positives.
-   May not detect subtle misinformation.
-   Topic detection is keyword-based.
-   Cultural and contextual nuances may not be fully captured.

------------------------------------------------------------------------

## 📌 Final Note

This project represents a step toward building responsible AI systems
that assist humans in identifying potentially harmful content while
preserving freedom of expression.

It is an educational and research-focused implementation of
misinformation risk scoring.
