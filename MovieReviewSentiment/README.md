# Sentiment Analysis on Movie Reviews

Classify Rotten Tomatoes review phrases into five ordered sentiment categories, from negative to positive.

[Competition and data on Kaggle](https://www.kaggle.com/competitions/sentiment-analysis-on-movie-reviews)

## Notebooks and Kaggle results

| Notebook | Public score | Private score |
| --- | ---: | ---: |
| [DistilBERT](submission.ipynb) | 0.68652 | 0.68652 |

Extract the files listed in the notebook into `data/`. Run the notebook from this repo to write predictions under `submissions/`.

Install pandas, NumPy, scikit-learn, and PyTorch. DistilBERT notebooks also require Transformers and access to the model weights.
