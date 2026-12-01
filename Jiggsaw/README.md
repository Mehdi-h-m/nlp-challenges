# Jigsaw Toxic Comment Classification

The target labels are `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`. A comment can have multiple labels. The notebooks compare models using mean per-label ROC AUC.

| Notebook | What it covers |
| --- | --- |
| [01 · Exploratory data analysis](notebooks/01_eda_visualize.ipynb) | Class imbalance, label co-occurrence, comment lengths, and common terms. |
| [02 · TF-IDF + logistic regression](notebooks/02_baseline_tfidf_logreg.ipynb) | Word unigrams and bigrams, one classifier per label, held-out validation, and Kaggle submission. |
| [04 · DistilBERT fine-tuning](notebooks/04_distilbert_finetune.ipynb) | Fine-tunes `distilbert-base-uncased` for multi-label classification and compares each label with the baseline. |

Duplicate or near-duplicate comments across the training and validation split may make the validation scores optimistic. The figures include per-label results for the TF-IDF baseline and plots from exploratory analysis. [Jigsaw figures](figures/)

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

## Notebooks and Kaggle results

| Notebook | Public score | Private score |
| --- | ---: | ---: |
| [TF-IDF + logistic regression](notebooks/toxic-comments-baseline-tf-idf-logreg-lb-0-9755.ipynb) ([Kaggle](https://www.kaggle.com/code/hamaimehdi/toxic-comments-baseline-tf-idf-logreg-lb-0-9755)) | 0.97550 | 0.97577 |
| [DistilBERT](notebooks/fine-tune-distilbert-on-a-4gb-gpu-lb-0-984.ipynb) ([Kaggle](https://www.kaggle.com/code/hamaimehdi/fine-tune-distilbert-on-a-4gb-gpu-lb-0-984)) | 0.98404 | 0.98449 |

[Kaggle EDA export](notebooks/jigsaw-toxic-comments-annotated-eda-7-charts.ipynb) ([Kaggle](https://www.kaggle.com/code/hamaimehdi/jigsaw-toxic-comments-annotated-eda-7-charts))
