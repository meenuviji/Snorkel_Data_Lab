#  Fake News Classification using Snorkel: Weak Supervision, Augmentation, and Slicing

##  The Significance of Data Labeling and the Role of Snorkel in Enhancing Machine Learning

In machine learning (ML) and artificial intelligence (AI), data is the foundation upon which intelligent systems are built. However, raw data alone is insufficient — it must be **labeled**, **structured**, and **contextualized** to train effective models. This process, called **data labeling**, transforms unstructured text into meaningful signals for ML algorithms.

### Why Labeling Matters
- **Foundation for Learning:** Supervised learning relies on labeled datasets to map inputs to outputs. Without them, models cannot learn relationships or make meaningful predictions.  
- **Ground Truth Creation:** Labeled data enables benchmarking and evaluation of model accuracy.  
- **Domain Insight Extraction:** Labels help extract actionable patterns — from fake news detection to sentiment analysis — empowering informed decision-making.

However, manual labeling is slow, expensive, and often inconsistent. Enter **Snorkel** — an open-source framework that enables **programmatic labeling** through **weak supervision**.

---

##  Snorkel: Programmatic Data Labeling for Efficient ML Pipelines

`Snorkel` allows users to define **labeling functions** (LFs) — heuristic rules, patterns, or external signals — that automatically assign labels to raw text. These noisy labels are then combined via a **probabilistic Label Model**, reducing noise and producing a high-quality labeled dataset without manual annotation.

This project adapts the original Snorkel **Spam Classification Tutorials** to a **Fake News Detection** problem.  
We follow the same three-stage process: **Labeling → Augmentation → Slicing**, but using real-world fake/true news articles instead of spam emails.

---

##  Project Overview: Fake News Classification

We replicate Snorkel’s pipeline using two datasets — one containing **Fake** news articles and one containing **True** news articles — to train and evaluate a text classification model capable of identifying misinformation.

###  Dataset
- **Source:** Kaggle Fake and True News Dataset  
- **Files:**  
  - `Fake.csv` → Articles labeled as **fake**  
  - `True.csv` → Articles labeled as **real**  
- **Merged Output:** `weak_labeled_fake_news.csv` (generated after labeling)

###  Labels
| Label | Meaning |
|--------|----------|
| 0 | Fake News |
| 1 | Real News |
| -1 | Abstain / Uncertain |

---

##  Notebook Structure

| Notebook | Title | Description |
|-----------|--------|-------------|
| **01_fake_news_labeling.ipynb** | *Weak Supervision with Snorkel Labeling Functions* | Builds labeling functions (keyword and pattern-based) to identify fake vs real news. Uses Snorkel’s `PandasLFApplier` and `LabelModel` to generate weak labels and trains a baseline classifier. |
| **02_fake_news_augmentation.ipynb** | *Text Augmentation for Class Balance* | Performs synonym-based augmentation using `WordNet`. Expands underrepresented “Real” class data, retrains the model, and compares F1 and recall scores. |
| **03_fake_news_slicing.ipynb** | *Data Slicing and Error Analysis* | Defines slicing functions to evaluate performance on subsets like “political,” “clickbait,” or “exaggerated” news. Visualizes slice-level accuracy and identifies areas needing model improvement. |

---

##  Technical Stack

| Category | Tools / Libraries |
|-----------|-------------------|
| **Language** | Python 3.12 |
| **Core Libraries** | pandas, numpy, matplotlib, seaborn |
| **Machine Learning** | scikit-learn (Logistic Regression, TF-IDF Vectorizer) |
| **Weak Supervision** | Snorkel 0.9.9 (Labeling, Transformation, Slicing) |
| **Text Processing** | nltk (WordNet for synonym generation), regex |
| **Utility** | tqdm, joblib |
| **Visualization** | seaborn & matplotlib for result comparisons |

---

##  Workflow Summary

1. **Data Loading & Cleaning**  
   - Combine `Fake.csv` and `True.csv` into a single DataFrame  
   - Remove HTML tags, punctuation, and extra spaces  
   - Convert text to lowercase  

2. **Weak Label Generation (Snorkel)**  
   - Define labeling functions based on linguistic patterns and keywords  
   - Apply with `PandasLFApplier`  
   - Train a `LabelModel` to aggregate weak signals into final labels  

3. **Data Augmentation**  
   - Use `WordNet`-based synonym replacement  
   - Generate augmented “Real” samples to balance dataset  
   - Retrain and evaluate classifier  

4. **Data Slicing & Analysis**  
   - Define slices (Political, Clickbait, Exaggeration)  
   - Analyze model performance per slice  
   - Visualize F1-scores and recall across slices  

5. **Results & Export**  
   - Save intermediate datasets:
     - `weak_labeled_fake_news.csv`  
     - `augmented_fake_news.csv`  
   - Export trained models and visualizations  

---

##  Example Results

| Model | Accuracy | F1-Score | Recall (Real) |
|--------|-----------|----------|---------------|
| **Baseline (Weak Labels)** | 0.98 | 0.97 | 0.04 |
| **After Augmentation** | 0.98 | 0.97 | 0.56 |
| **Improvement (Δ)** | — | — | +0.52 |

 Significant improvement in recall for the “Real” class after augmentation.

---

##  Project Structure

├── 01_fake_news_labeling.ipynb
├── 02_fake_news_augmentation.ipynb
├── 03_fake_news_slicing.ipynb
├── utils.py
├── requirements.txt
├── README.md
└── data/
├── Fake.csv
├── True.csv
├── weak_labeled_fake_news.csv
└── augmented_fake_news.csv

---

##  Installation & Setup

### 1️⃣ Create Environment
```bash
conda create -n sklearn_env python=3.12 -y
conda activate sklearn_env
```

2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
3️⃣ Download NLTK Resources
```bash
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```
4️⃣ Run the Notebooks in Order
	1.	01_fake_news_labeling.ipynb → Generate weak labels
	2.	02_fake_news_augmentation.ipynb → Augment and retrain model
	3.	03_fake_news_slicing.ipynb → Slice and analyze performance

⸻

🎯 Key Takeaways
	•	Snorkel automates large-scale data labeling via weak supervision
	•	Weak labels + augmentation can outperform small manually labeled datasets
	•	Slicing reveals hidden biases and model weaknesses
	•	The workflow provides a scalable foundation for real-world misinformation detection


