"""Run python train.py spam.csv or python train.py SMSSpamCollection."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import f1_score, classification_report, confusion_matrix, make_scorer, recall_score
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def read_messages(path):
    if path.suffix.lower() == '.csv':
        df = pd.read_csv(path, encoding='latin-1')[['v1', 'v2']].copy()
        df.columns = ['label', 'text']
    else:
        rows = [line.split('\t', 1) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
        df = pd.DataFrame(rows, columns=['label', 'text'])
    df = df.dropna().copy()
    df['label'] = df.label.str.lower().str.strip()
    if set(df.label) != {'spam', 'ham'}:
        raise ValueError('Expected spam and ham labels')
    df['text'] = df.text.str.lower().str.split().str.join(' ')
    df = df[df.text != ''].drop_duplicates()
    return df.drop_duplicates('text', keep=False)  # discard conflicting labels


def export_model(model):
    # Store the spam minus ham log likelihood for each feature.
    vectorizer, nb = model.steps[0][1], model.steps[1][1]
    assert list(nb.classes_) == ['ham', 'spam']
    weights = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    data = dict(stop=sorted(ENGLISH_STOP_WORDS),
                bias=float(nb.class_log_prior_[1] - nb.class_log_prior_[0]),
                terms={term: [idf, weight] for term, idf, weight in
                       zip(vectorizer.get_feature_names_out(), vectorizer.idf_, weights)})
    Path('docs').mkdir(exist_ok=True)
    Path('docs/model.json').write_text(json.dumps(data, separators=(',', ':')), encoding='utf8')


def main(path):
    df = read_messages(path)
    x_train, x_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=.20, random_state=42, stratify=df.label)
    model = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2),
                                  min_df=2, max_df=.95)),
        ('classifier', MultinomialNB(alpha=.1))
    ])
    # Rank both smoothing settings using training folds only.
    metrics = {'accuracy': 'accuracy',
               'recall': make_scorer(recall_score, pos_label='spam'),
               'f1': make_scorer(f1_score, pos_label='spam')}
    print('Unique messages', len(df))
    candidates = {}
    for alpha in (.5, .1):
        model.set_params(classifier__alpha=alpha)
        scores = cross_validate(model, x_train, y_train, cv=5, scoring=metrics)
        means = {key: float(scores['test_' + key].mean()) for key in metrics}
        print(alpha, means)
        candidates[alpha] = means['f1']
    best = max(candidates, key=candidates.get)
    model.set_params(classifier__alpha=best)
    print('Selected alpha', best)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    print(confusion_matrix(y_test, predicted, labels=['ham', 'spam']))
    print(classification_report(y_test, predicted, digits=4, zero_division=0))
    joblib.dump(model, 'spam_detector.pkl')
    export_model(model)


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else 'spam.csv'))
