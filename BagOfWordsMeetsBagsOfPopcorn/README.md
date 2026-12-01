# Bag of Words Meets Bags of Popcorn

Predict positive or negative sentiment from IMDb film reviews. The baseline uses word n-grams and logistic regression.

[Competition and data on Kaggle](https://www.kaggle.com/competitions/word2vec-nlp-tutorial)

## Notebooks and Kaggle results

| Notebook | Public score | Private score |
| --- | ---: | ---: |
| [TF-IDF + logistic regression](submission.ipynb) | 0.90648 | 0.90648 |

Extract the files listed in the notebook into `data/`. Run the notebook from this repo to write predictions under `submissions/`.

Install pandas, NumPy, scikit-learn, and PyTorch. DistilBERT notebooks also require Transformers and access to the model weights.
