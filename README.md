# BeHuman

I built BeHuman to help people identify potentially suspicious text messages. Users can either paste a message or upload a screenshot, and the website will check whether the message looks like spam.

I started this project by building a spam classifier in Python. I later added a web interface so people could try it without having to install Python or run my code themselves.


# Features
- Check text messages for spam.
- Extract text from screenshots using Tesseract.js.
- Review and edit extracted text before checking it.
- Process messages directly in the browser without uploading them to a server.

# How it works
I used TF-IDF to convert text messages into numerical features and Multinomial Naive Bayes to classify them as spam or legitimate.

Before training, I cleaned the dataset and removed duplicate messages to prevent the same message from appearing in both the training and testing sets.

I used 80% of the dataset to train the model and the remaining 20% to test it. I also used five-fold cross-validation to see how consistently the model performed across different subsets of the training data.

After training, I exported the model parameters to JSON so the website could make predictions using JavaScript.

# Results
I tested the model on 1,032 messages and achieved 98.64% accuracy. It correctly identified 116 out of 128 spam messages and incorrectly flagged two legitimate messages.

One thing I learned while working on this project was that accuracy alone can be misleading, especially when most messages in the dataset are legitimate.

# Limitations
- The model may struggle with newer scams or unfamiliar wording.
- Screenshot recognition can introduce spelling errors.
- The website cannot verify whether a sender or URL is trustworthy.
- The website returns an inconclusive result when there is insufficient evidence to make a prediction.
The reported performance measures the text classifier before applying the website's inconclusive rule.

# Technologies
- Python
- Pandas
- Scikit-learn
- JavaScript
- HTML and CSS
- Tesseract.js
- GitHub Pages

# Future improvements
- Expand the dataset to include more recent phishing messages.
- Add suspicious URL detection.
- Improve screenshot text recognition.
- Explore AI-generated video detection.

# Credits
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) – Dataset used to train and evaluate the spam classifier.
