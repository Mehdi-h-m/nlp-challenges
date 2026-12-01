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
| [CommonLit Readability Prize](KaggleNotebooks/commonlitreadabilityprize/) | [DistilBERT v30](KaggleNotebooks/commonlitreadabilityprize/commonlit-readability-distilbert-baseline.ipynb) | 0.560 | 0.554 |
| [Jigsaw Rate Severity of Toxic Comments](KaggleNotebooks/jigsaw-toxic-severity-rating/) | [Siamese ranking v50](KaggleNotebooks/jigsaw-toxic-severity-rating/jigsaw-toxic-severity-siamese-ranking-baseline.ipynb) | 0.77108 | 0.77303 |
| [Google QUEST Q&A Labeling](KaggleNotebooks/google-quest-challenge/) | [DistilBERT v36](KaggleNotebooks/google-quest-challenge/google-quest-distilbert-soft-bce-baseline.ipynb) | 0.30649 | 0.28973 |
| [Quora Insincere Questions Classification](KaggleNotebooks/quora-insincere-questions-classification/) | [TF-IDF v17](KaggleNotebooks/quora-insincere-questions-classification/quora-insincere-tf-idf-baseline.ipynb) | 0.62972 | 0.63881 |
| [Jigsaw Multilingual Toxic Comment Classification](KaggleNotebooks/jigsaw-multilingual-toxic-comment-classification/) | [DistilBERT](KaggleNotebooks/jigsaw-multilingual-toxic-comment-classification/jigsaw-multilingual-distilbert-baseline.ipynb) | 0.8787 | 0.8803 |
| [Spooky Author Identification](KaggleNotebooks/spooky-author-identification/) | [DistilBERT](KaggleNotebooks/spooky-author-identification/submission.ipynb) | 0.46405 | 0.41786 |
| [Sentiment Analysis on Movie Reviews](KaggleNotebooks/sentiment-analysis-on-movie-reviews/) | [DistilBERT](KaggleNotebooks/sentiment-analysis-on-movie-reviews/submission.ipynb) | 0.68652 | 0.68652 |
| [Natural Language Processing with Disaster Tweets](KaggleNotebooks/nlp-getting-started/) | [DistilBERT](KaggleNotebooks/nlp-getting-started/submission.ipynb) | 0.82929 | — |
| [CrowdFlower Weather Twitter](KaggleNotebooks/crowdflower-weather-twitter/) | [TF-IDF + ridge regression](KaggleNotebooks/crowdflower-weather-twitter/submission.ipynb) | 0.15768 | 0.15806 |
| [Bag of Words Meets Bags of Popcorn](KaggleNotebooks/word2vec-nlp-tutorial/) | [TF-IDF + logistic regression](KaggleNotebooks/word2vec-nlp-tutorial/submission.ipynb) | 0.90648 | 0.90648 |
| [Name That LLM](KaggleNotebooks/name-that-llm/) | [Stylometric baseline v2](KaggleNotebooks/name-that-llm/name-that-llm-stylometric-baseline-submission.ipynb) | 0.075 | — |
| [Jigsaw Unintended Bias in Toxicity Classification](KaggleNotebooks/jigsaw-unintended-bias-in-toxicity-classification/) | [DistilBERT](KaggleNotebooks/jigsaw-unintended-bias-in-toxicity-classification/jigsaw-unintended-bias-distilbert-baseline.ipynb) | — | — |
| [LLM Classification Fine-tuning](KaggleNotebooks/llm-classification-finetuning/) | [TF-IDF](KaggleNotebooks/llm-classification-finetuning/llm-pairwise-preference-tf-idf-baseline.ipynb) | — | — |

See the [competition index](KaggleNotebooks/) for challenge descriptions and notebook links.

Earlier local validation scores were 0.9812 and 0.9906 mean ROC AUC for the Jigsaw TF-IDF and DistilBERT models, respectively, 0.76278 Pearson correlation for Patent Matching, and 0.69082 mean word-level Jaccard for Tweet Sentiment Extraction.

Patent Matching and Tweet Sentiment have local training and submission instructions in their project READMEs. The packaging script builds their Kaggle notebooks and attaches the model weights as an offline input. [Patent Matching](PatentPhraseMatching/) · [Tweet Sentiment](TweetSentimentExtraction/) · [Kaggle packaging script](package_kaggle.py)
