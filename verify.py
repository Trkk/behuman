"""Compare the JS model against the local Python model after training."""
import json
import subprocess
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split
from train import read_messages

df = read_messages(Path(sys.argv[1] if len(sys.argv) > 1 else 'spam.csv'))
_, test, _, labels = train_test_split(
    df.text, df.label, test_size=.2, random_state=42, stratify=df.label)
# Load only the local model created by train.py.
model = joblib.load('spam_detector.pkl')
js = """
const predict = require('./docs/model.js');
const model = require('./docs/model.json');
const messages = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(messages.map(t => predict(t, model))));
"""
scores = json.loads(subprocess.check_output(
    ['node', '-e', js], input=json.dumps(test.tolist()).encode()))
counts = {}
for score, expected, label, nnz in zip(scores, model.predict_proba(test)[:, 1],
                                       labels, model[0].transform(test).getnnz(axis=1)):
    assert (score is None) == (nnz == 0)
    if score is not None:
        assert abs(score - expected) < 1e-10
    result = 'inconclusive' if score is None or abs(score-.5) < .1 else (
        'spam' if score >= .5 else 'ham')
    counts[label, result] = counts.get((label, result), 0) + 1
print('Verified', len(scores), 'messages')
print(counts)
