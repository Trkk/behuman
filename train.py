import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import json
import sys
from pathlib import Path

TEST_SIZE = 0.20
RANDOM_STATE = 42


def split_messages(path):
    df = pd.read_csv(path, encoding='latin-1')
    df = df[['v1', 'v2']].dropna()
    df = df.rename(columns={
        'v1': 'label',
        'v2': 'text'
    })

    # Clean the messages before splitting so duplicates can't end up in both sets.
    df['label'] = df['label'].str.lower().str.strip()
    df['text'] = df['text'].str.lower().str.split().str.join(' ')
    df = df[df['text'] != '']
    df = df.drop_duplicates()

    # If the same message has two different labels, remove both copies.
    df = df.drop_duplicates(subset='text', keep=False)
    if set(df['label']) != {'ham', 'spam'}:
        raise ValueError("Expected 'ham' and 'spam' in the label column.")
    # Use the same 80/20 split for training and verification.
    return train_test_split(
        df['text'],
        df['label'],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df['label']
    )


def export_model(pipeline):
    # Save the values the website needs to make predictions in JavaScript.
    tfidf = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['classifier']
    ham, spam = classifier.class_log_prior_
    terms = {}

    # Each word or word pair has an IDF value and a weight favoring spam or ham.
    for i, term in enumerate(tfidf.get_feature_names_out()):
        ham_weight = classifier.feature_log_prob_[0, i]
        spam_weight = classifier.feature_log_prob_[1, i]
        terms[term] = [tfidf.idf_[i], spam_weight - ham_weight]

    model = {
        'stop': sorted(ENGLISH_STOP_WORDS),
        'bias': spam - ham,
        'terms': terms
    }

    Path('docs').mkdir(exist_ok=True)
    with open('docs/model.json', 'w', encoding='utf-8') as file:
        json.dump(model, file, separators=(',', ':'))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'spam.csv'
    train_mess, _, train_label, _ = split_messages(path)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True,
                                  ngram_range=(1, 2), min_df=2, max_df=0.95)),
        ('classifier', MultinomialNB(alpha=0.1))
    ])

    pipeline.fit(train_mess, train_label)
    joblib.dump(pipeline, "spam_detector.pkl")
    export_model(pipeline)


if __name__ == "__main__":
    main()
