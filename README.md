# BeHuman

Check an English SMS or a cropped screenshot in your browser. Tesseract.js extracts editable text. A TF-IDF and multinomial Naive Bayes pipeline scores words and word pairs. Messages and screenshots stay local. The classifier can miss new scams and cannot verify a link or sender.

## GitHub Pages

Create a blank public repository named behuman. Upload the contents of the extracted project so docs/index.html sits directly under docs at the repository root. Commit to main. Under Settings → Pages, select Deploy from a branch, main and /docs, then Save. Use Visit site after deployment. Keep the entire docs folder together, including the OCR files. The CSV and Python model are unnecessary for hosting.

## Try locally

Run this from the directory containing README.md and open http://localhost:8000/docs/ in a modern browser.

    python -m http.server 8000 --bind 127.0.0.1

Try “Congratulations! You won $5000!” and “See you tomorrow.” Paste a screenshot and correct OCR errors before scanning.

## Training and testing

Use Python 3.11 or 3.12 in a virtual environment and Node.js 20+ for verification. Place a Latin-1 CSV with v1 (ham/spam) and v2 (message) beside train.py. Keep the CSV and pickle private. The exported model contains readable vocabulary. Use only data suitable for public distribution.

    python -m pip install -r requirements.txt
    python train.py spam.csv
    python verify.py spam.csv

Training lowercases text, normalizes spacing, removes duplicates and conflicting labels, then uses a stratified 80/20 split with seed 42. Five-fold training validation selects smoothing by spam F1. Commit the updated docs/model.json to redeploy. verify.py compares JavaScript predictions with the locally trained pickle.

| Smoothing | Mean CV accuracy | Mean spam recall | Mean spam F1 |
|---|---:|---:|---:|
| 0.5 | 98.01% | 84.04% | 91.31% |
| 0.1 | 98.45% | 89.30% | 93.46% |

The included model used 5,157 unique messages from 5,572 rows. On 1,032 held-out messages the selected binary model achieved 98.64% accuracy, 98.31% spam precision, 90.625% spam recall and 94.31% spam F1. These results exclude OCR.

The interface returns inconclusive for missing vocabulary or scores within 0.1 of 0.5. Scores are uncalibrated. Applying this rule to the same test messages gave the following results.

| Actual | Likely spam | Likely not spam | Inconclusive |
|---|---:|---:|---:|
| Spam | 115 | 9 | 4 |
| Ordinary | 2 | 883 | 19 |

## Credits

Related dataset: Almeida and Hidalgo, SMS Spam Collection, UCI, https://doi.org/10.24432/C5CC84 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The provided CSV was cleaned and transformed into model parameters. Tesseract.js 6.0.1, Tesseract.js-core and English trained data from @tesseract.js-data/eng (Apache 2.0). See the licenses in docs.
