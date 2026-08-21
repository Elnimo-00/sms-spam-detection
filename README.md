# SMS Spam Detection

A Naive Bayes classifier on the UCI SMS Spam Collection dataset, sorting messages into
spam or ham.

## How it works

```mermaid
flowchart LR
    RAW["5,572 SMS messages<br/>UCI SMS Spam Collection"]
    DED["deduplicate<br/>403 removed, 5,169 left"]
    VEC["text vectorisation"]
    NB["multinomial Naive Bayes<br/>alpha tuned, 5-fold CV"]
    OUT(["spam or ham<br/>97.78% accuracy"])

    RAW --> DED --> VEC --> NB --> OUT

    style OUT fill:#b4552d,stroke:#b4552d,color:#ffffff
```

## Requirements

```
pip install -r requirements.txt
```

## Dataset

Download the dataset from https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip

Extract the zip and place the `SMSSpamCollection` file inside a folder called `sms_spam_collection/` in the project root:

```
sms-spam-detection/
└── sms_spam_collection/
    └── SMSSpamCollection
```

## Usage

```
python src/train.py
```

Saves the model to `results/spam_detection_model.joblib`.

## Results

Ran on 5,169 records (after removing 403 duplicates) with an 80/20 train-test split.
Grid search over alpha with 5-fold cross-validation.

| | precision | recall | f1 | accuracy |
|---|---|---|---|---|
| ham | 0.98 | 0.99 | 0.99 | |
| spam | 0.95 | 0.89 | 0.92 | |
| overall | | | | 0.9778 |

Recall on spam is lower because the dataset is imbalanced: 4,825 ham against 747 spam.
