import random
import re
from collections import OrderedDict
from nltk.corpus import wordnet
import pandas as pd

# ---------------------------------------------------
# 🧩 Synonym Replacement Utility
# ---------------------------------------------------
def synonym_replacement(text, n=1):
    """
    Replace up to n words in a text with WordNet synonyms.
    Used for data augmentation in text classification.
    """
    words = text.split()
    new_words = words.copy()
    random.shuffle(words)
    replaced = 0

    for word in words:
        synonyms = wordnet.synsets(word)
        if synonyms:
            synonym = synonyms[0].lemmas()[0].name().replace("_", " ")
            if synonym.isalpha() and synonym != word:
                new_words = [synonym if w == word else w for w in new_words]
                replaced += 1
        if replaced >= n:
            break
    return " ".join(new_words)

# ---------------------------------------------------
# 🔄 Transformation Preview Utility
# ---------------------------------------------------
def preview_transformations(df, transformations, sample_size=5):
    """
    Preview Snorkel transformations applied to a sample of the dataset.

    Args:
        df (pd.DataFrame): DataFrame containing text samples.
        transformations (list): List of Snorkel transformation functions.
        sample_size (int): Number of samples per transformation to preview.

    Returns:
        pd.DataFrame: Comparison of original vs transformed text.
    """
    examples = []
    for tf in transformations:
        for _, row in df.sample(n=sample_size, random_state=42).iterrows():
            transformed = tf(row)
            if transformed:
                examples.append(
                    OrderedDict({
                        "TF Name": tf.name,
                        "Original Text": row.cleaned_review,
                        "Transformed Text": transformed.cleaned_review
                    })
                )
                break
    return pd.DataFrame(examples)

# ---------------------------------------------------
# 🧹 Text Cleaning Utility
# ---------------------------------------------------
def clean_text(text):
    """
    Remove HTML tags, punctuation, and extra spaces.
    Converts to lowercase and trims whitespace.
    """
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text