# NLP Challenges

My workspace for Kaggle NLP challenges. It covers multi-label classification, phrase similarity, and text span extraction.

## Results

Scores come from Kaggle's submission history. A dash means Kaggle did not report a score. Duplicate entries with the same result are listed once. Notebook versions are shown where the submitted version could be verified.

| Challenge | Model | Kaggle public | Kaggle private | Submission ID |
| --- | --- | ---: | ---: | --- |
| [Jigsaw Toxic Comment Classification](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge) | [TF-IDF + logistic regression](KaggleNotebooks/toxic-comments-baseline-tf-idf-logreg-lb-0-9755.ipynb) | 0.97550 | 0.97577 | `58622163` |
| [Jigsaw Toxic Comment Classification](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge) | [DistilBERT](KaggleNotebooks/fine-tune-distilbert-on-a-4gb-gpu-lb-0-984.ipynb) | 0.98404 | 0.98449 | `58634677` |
| [U.S. Patent Phrase to Phrase Matching](https://www.kaggle.com/competitions/us-patent-phrase-to-phrase-matching) | [DistilBERT regression](KaggleNotebooks/patent-phrase-matching-distilbert.ipynb) | 0.7339 | 0.7507 | `58635351` |
| [Tweet Sentiment Extraction](https://www.kaggle.com/competitions/tweet-sentiment-extraction) | [DistilBERT span extraction](KaggleNotebooks/tweet-sentiment-extraction-distilbert.ipynb) | 0.69202 | 0.69449 | `58635350` |
| [CommonLit Readability Prize](https://www.kaggle.com/competitions/commonlitreadabilityprize) | [DistilBERT v30](KaggleNotebooks/commonlit-readability-distilbert-baseline.ipynb) | 0.560 | 0.554 | `59209341` |
| [Jigsaw Rate Severity of Toxic Comments](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating) | [Siamese ranking v50](KaggleNotebooks/jigsaw-toxic-severity-siamese-ranking-baseline.ipynb) | 0.77108 | 0.77303 | `59209424` |
| [Google QUEST Q&A Labeling](https://www.kaggle.com/competitions/google-quest-challenge) | [DistilBERT v36](KaggleNotebooks/google-quest-distilbert-soft-bce-baseline.ipynb) | 0.30649 | 0.28973 | `59206070` |
| [Quora Insincere Questions Classification](https://www.kaggle.com/competitions/quora-insincere-questions-classification) | [TF-IDF v17](KaggleNotebooks/quora-insincere-tf-idf-baseline.ipynb) | 0.62972 | 0.63881 | `59210306` |
| [Jigsaw Multilingual Toxic Comment Classification](https://www.kaggle.com/competitions/jigsaw-multilingual-toxic-comment-classification) | [DistilBERT](KaggleNotebooks/jigsaw-multilingual-distilbert-baseline.ipynb) | 0.8787 | 0.8803 | `59208790` |
| [Spooky Author Identification](https://www.kaggle.com/competitions/spooky-author-identification) | DistilBERT | 0.46405 | 0.41786 | `59099491` |
| [Sentiment Analysis on Movie Reviews](https://www.kaggle.com/competitions/sentiment-analysis-on-movie-reviews) | DistilBERT | 0.68652 | 0.68652 | `59104508` |
| [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) | DistilBERT | 0.82929 | — | `59099758` |
| [CrowdFlower Weather Twitter](https://www.kaggle.com/competitions/crowdflower-weather-twitter) | TF-IDF + ridge regression | 0.15768 | 0.15806 | `59123808` |
| [Bag of Words Meets Bags of Popcorn](https://www.kaggle.com/competitions/word2vec-nlp-tutorial) | TF-IDF + logistic regression | 0.90648 | 0.90648 | `59123622` |
| [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) | [Stylometric baseline v2](KaggleNotebooks/name-that-llm-stylometric-baseline-submission.ipynb) | 0.075 | — | `59153475` |
| [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification) | [DistilBERT](KaggleNotebooks/jigsaw-unintended-bias-distilbert-baseline.ipynb) | — | — | No scored entry |
| [LLM Classification Fine-tuning](https://www.kaggle.com/competitions/llm-classification-finetuning) | [TF-IDF](KaggleNotebooks/llm-pairwise-preference-tf-idf-baseline.ipynb) | — | — | No scored entry |

See the [Kaggle notebook archive](KaggleNotebooks/) for source copies and links back to Kaggle.

Earlier local validation scores were 0.9812 and 0.9906 mean ROC AUC for the Jigsaw TF-IDF and DistilBERT models, respectively, 0.76278 Pearson correlation for Patent Matching, and 0.69082 mean word-level Jaccard for Tweet Sentiment Extraction.

Patent Matching and Tweet Sentiment have local training and submission instructions in their project READMEs. The packaging script builds their Kaggle notebooks and attaches the model weights as an offline input. [Patent Matching](PatentPhraseMatching/) · [Tweet Sentiment](TweetSentimentExtraction/) · [Kaggle packaging script](package_kaggle.py)

## Jigsaw Toxic Comment Classification

The target labels are `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`. A comment can have multiple labels. The notebooks compare models using mean per-label ROC AUC.

| Notebook | What it covers |
| --- | --- |
| [01 · Exploratory data analysis](Jiggsaw/notebooks/01_eda_visualize.ipynb) | Class imbalance, label co-occurrence, comment lengths, and common terms. |
| [02 · TF-IDF + logistic regression](Jiggsaw/notebooks/02_baseline_tfidf_logreg.ipynb) | Word unigrams and bigrams, one classifier per label, held-out validation, and Kaggle submission. |
| [04 · DistilBERT fine-tuning](Jiggsaw/notebooks/04_distilbert_finetune.ipynb) | Fine-tunes `distilbert-base-uncased` for multi-label classification and compares each label with the baseline. |

Duplicate or near-duplicate comments across the training and validation split may make the validation scores optimistic. The figures include per-label results for the TF-IDF baseline and plots from exploratory analysis. [Jigsaw figures](Jiggsaw/figures/)

See the [Kaggle competition](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge) for the task and data. Rob Mulla’s [Kaggle EDA notebook](https://www.kaggle.com/code/robikscube/jiggsaw-toxic-comments-eda-twitch-stream/notebook) is a reference for the challenge.

### Run the Jigsaw notebooks

1. Download the competition data from the [Kaggle data page](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data). Extract `train.csv` and `test.csv` into `Jiggsaw/data/`.
2. In a Python environment, install the notebook and baseline dependencies.

   ```bash
   python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn wordcloud
   ```

3. For DistilBERT, also install PyTorch and Transformers in that environment. Use a CUDA-enabled PyTorch build if training on an NVIDIA GPU.
4. From `Jiggsaw/`, start Jupyter and open the notebooks under `notebooks/`.

   ```bash
   python -m jupyter notebook
   ```

5. The modeling notebooks write prediction CSVs to `Jiggsaw/submissions/`. Run the optional upload cells only if you want to submit to Kaggle and have configured the Kaggle CLI.

Some notebook outputs contain offensive language from the dataset.
