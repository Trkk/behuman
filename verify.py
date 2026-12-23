"""Compare the JS model against the local Python model after training."""
import json
import subprocess
import sys

import joblib
from sklearn.model_selection import cross_val_score
from train import split_messages

path = sys.argv[1] if len(sys.argv) > 1 else 'spam.csv'
train_mess, test_mess, train_label, test_label = split_messages(path)

# Load only the local model created by train.py.
model = joblib.load('spam_detector.pkl')
cv_scores = cross_val_score(model, train_mess, train_label, cv=5)
accuracy = model.score(test_mess, test_label)

js = """
const predict = require('./docs/model.js');
const model = require('./docs/model.json');
const messages = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(messages.map(t => predict(t, model))));
"""
scores = json.loads(subprocess.check_output(
    ['node', '-e', js], input=json.dumps(test_mess.tolist()).encode()))
# A message without any known terms should have no JavaScript score.
expected = model.predict_proba(test_mess)[:, 1]
features = model.named_steps['tfidf'].transform(test_mess).getnnz(axis=1)
for score, probability, count in zip(scores, expected, features, strict=True):
    if count == 0:
        if score is not None:
            raise ValueError('Expected no score for an unknown message')
    elif score is None or abs(score - probability) >= 1e-10:
        raise ValueError('JavaScript and Python scores differ')

print(f'Verified {len(scores)} messages. CV accuracy {cv_scores.mean():.2%}, test accuracy {accuracy:.2%}.')
