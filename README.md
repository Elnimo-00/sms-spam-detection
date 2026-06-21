# sms spam detection

naive bayes classifier on the UCI SMS Spam Collection dataset. classifies messages as spam or ham.

## requirements

```
pip install -r requirements.txt
```

## dataset

download the dataset from https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip

extract the zip and place the `SMSSpamCollection` file inside a folder called `sms_spam_collection/` in the project root:

```
sms-spam-detection/
└── sms_spam_collection/
    └── SMSSpamCollection
```

## usage

```
python src/train.py
```

saves the model to `results/spam_detection_model.joblib`

## results

ran on 5,169 records (after removing 403 duplicates) with an 80/20 train-test split. grid search over alpha with 5-fold CV.

| | precision | recall | f1 | accuracy |
|---|---|---|---|---|
| ham | 0.98 | 0.99 | 0.99 | |
| spam | 0.95 | 0.89 | 0.92 | |
| overall | | | | 0.9778 |

recall on spam is lower because the dataset is imbalanced — 4,825 ham vs 747 spam
