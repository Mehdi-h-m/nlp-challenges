# NLP Challenges

My workspace for Kaggle NLP challenges. It covers multi-label classification, phrase similarity, and text span extraction.

## Results

Scores come from Kaggle's submission history. A dash means Kaggle did not report a score. Duplicate entries with the same result are listed once. Notebook versions are shown where the submitted version could be verified.

| Challenge | Model | Kaggle public | Kaggle private |
| --- | --- | ---: | ---: |
| [Jigsaw Toxic Comment Classification](Jiggsaw/) | [TF-IDF + logistic regression](Jiggsaw/notebooks/toxic-comments-baseline-tf-idf-logreg-lb-0-9755.ipynb) | 0.97550 | 0.97577 |
| [Jigsaw Toxic Comment Classification](Jiggsaw/) | [DistilBERT](Jiggsaw/notebooks/fine-tune-distilbert-on-a-4gb-gpu-lb-0-984.ipynb) | 0.98404 | 0.98449 |
| [U.S. Patent Phrase to Phrase Matching](PatentPhraseMatching/) | [DistilBERT regression](PatentPhraseMatching/patent-phrase-matching-distilbert.ipynb) | 0.7339 | 0.7507 |
| [Tweet Sentiment Extraction](TweetSentimentExtraction/) | [DistilBERT span extraction](TweetSentimentExtraction/tweet-sentiment-extraction-distilbert.ipynb) | 0.69202 | 0.69449 |
| [CommonLit Readability Prize](CommonLitReadability/) | [DistilBERT v30](CommonLitReadability/commonlit-readability-distilbert-baseline.ipynb) | 0.560 | 0.554 |
| [Jigsaw Rate Severity of Toxic Comments](JigsawToxicSeverity/) | [Siamese ranking v50](JigsawToxicSeverity/jigsaw-toxic-severity-siamese-ranking-baseline.ipynb) | 0.77108 | 0.77303 |
| [Google QUEST Q&A Labeling](GoogleQuest/) | [DistilBERT v36](GoogleQuest/google-quest-distilbert-soft-bce-baseline.ipynb) | 0.30649 | 0.28973 |
| [Quora Insincere Questions Classification](QuoraInsincereQuestions/) | [TF-IDF v17](QuoraInsincereQuestions/quora-insincere-tf-idf-baseline.ipynb) | 0.62972 | 0.63881 |
| [Jigsaw Multilingual Toxic Comment Classification](JigsawMultilingual/) | [DistilBERT](JigsawMultilingual/jigsaw-multilingual-distilbert-baseline.ipynb) | 0.8787 | 0.8803 |
| [Spooky Author Identification](SpookyAuthorIdentification/) | [DistilBERT](SpookyAuthorIdentification/submission.ipynb) | 0.46405 | 0.41786 |
| [Sentiment Analysis on Movie Reviews](MovieReviewSentiment/) | [DistilBERT](MovieReviewSentiment/submission.ipynb) | 0.68652 | 0.68652 |
| [Natural Language Processing with Disaster Tweets](DisasterTweets/) | [DistilBERT](DisasterTweets/submission.ipynb) | 0.82929 | — |
| [CrowdFlower Weather Twitter](CrowdFlowerWeatherTwitter/) | [TF-IDF + ridge regression](CrowdFlowerWeatherTwitter/submission.ipynb) | 0.15768 | 0.15806 |
| [Bag of Words Meets Bags of Popcorn](BagOfWordsMeetsBagsOfPopcorn/) | [TF-IDF + logistic regression](BagOfWordsMeetsBagsOfPopcorn/submission.ipynb) | 0.90648 | 0.90648 |
| [Name That LLM](NameThatLLM/) | [Stylometric baseline v2](NameThatLLM/name-that-llm-stylometric-baseline-submission.ipynb) | 0.075 | — |
| [Name That LLM](NameThatLLM/) | [TF-IDF + CatBoost + SVM v3](NameThatLLM/name-that-llm-tf-idf-catboost-svm-ensemble.ipynb) | 0.311 | — |
| [Jigsaw Unintended Bias in Toxicity Classification](JigsawUnintendedBias/) | [DistilBERT v9](JigsawUnintendedBias/jigsaw-unintended-bias-distilbert-baseline.ipynb) | 0.00000* | 0.91335 |
| [LLM Classification Fine-tuning](LLMClassificationFineTuning/) | [TF-IDF v2](LLMClassificationFineTuning/llm-pairwise-preference-tf-idf-baseline.ipynb) | 1.22239 | — |

\* Kaggle returned 0.00000 in the Jigsaw Unintended Bias public score field. The private score was 0.91335. Kaggle did not indicate whether a public evaluation ran.

Earlier local validation scores were 0.9812 and 0.9906 mean ROC AUC for the Jigsaw TF-IDF and DistilBERT models, respectively, 0.76278 Pearson correlation for Patent Matching, and 0.69082 mean word-level Jaccard for Tweet Sentiment Extraction.

Patent Matching and Tweet Sentiment have local training and submission instructions in their project READMEs. The packaging script builds their Kaggle notebooks and attaches the model weights as an offline input. [Patent Matching](PatentPhraseMatching/) · [Tweet Sentiment](TweetSentimentExtraction/) · [Kaggle packaging script](package_kaggle.py)
