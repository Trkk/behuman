import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import json
import sys
from pathlib import Path

TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5


# verify.py uses this function too so both scripts test the same messages.
def read_messages(path):
    df = pd.read_csv(path, encoding='latin-1')
    df = df[['v1', 'v2']]
    df = df.rename(columns={
        'v1': 'label',
        'v2': 'text'
    })

    # Clean the messages before splitting so duplicates can't end up in both sets.
    df = df.dropna()
    df['label'] = df['label'].str.lower().str.strip()
    df['text'] = df['text'].str.lower().str.split().str.join(' ')
    df = df[df['text'] != '']
    df = df.drop_duplicates()

    # If the same message has two different labels, remove both copies.
    df = df.drop_duplicates(subset='text', keep=False)
    if set(df['label']) != {'ham', 'spam'}:
        raise ValueError("Expected 'ham' and 'spam' in the v1 column.")
    return df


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
    df = read_messages(path)

    # 1. Split the data into Training (80%) and Testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'],
        df['label'],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df['label']
    )

    # 2. Build the Machine Learning Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True,
                                  ngram_range=(1, 2), min_df=2, max_df=0.95)),
        ('classifier', MultinomialNB(alpha=0.1))
    ])

    print("Training the model...")
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, "spam_detector.pkl")
    pipeline = joblib.load("spam_detector.pkl")
    export_model(pipeline)

    # 3. Cross Validation
    scores = cross_val_score(pipeline, X_train, y_train, cv=CV_FOLDS)
    print("Cross Validation Scores:", scores)
    print(f"Average CV Accuracy: {scores.mean():.2%}")

    # 4. Make predictions on the test set
    print("Evaluating the model...\n")
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2%}")

    # 5. Output the official results
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # 6. Test custom messages
    new_messages = [
        "See you tomorrow.",
        "Can you pick up milk?",
        "Congratulations! You won $5000!",
        "Click here to claim your reward.",
        "Meeting starts at 3 PM.",
        "URGENT! Verify your bank account now."
    ]

    print("\n--- Testing Custom Messages ---")
    custom_predictions = pipeline.predict(new_messages)
    probabilities = pipeline.predict_proba(new_messages)

    for msg, pred, prob in zip(new_messages, custom_predictions, probabilities):
        confidence = max(prob)
        print(msg)
        print("Prediction:", pred)
        print(f"Confidence: {confidence:.2%}\n")

    classes = pipeline.classes_
    for msg, probs in zip(new_messages, probabilities):
        print(msg)
        for label, p in zip(classes, probs):
            print(f"{label}: {p:.2%}")


if __name__ == "__main__":
    main()
