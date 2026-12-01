# Spooky Author Identification

Predict whether a passage was written by Edgar Allan Poe, H. P. Lovecraft, or Mary Shelley. The output contains one probability per author.

[Competition and data on Kaggle](https://www.kaggle.com/competitions/spooky-author-identification)

## Notebooks and Kaggle results

| Notebook | Public score | Private score |
| --- | ---: | ---: |
| [DistilBERT](submission.ipynb) | 0.46405 | 0.41786 |

Extract the files listed in the notebook into `data/`. Run the notebook from this repo to write predictions under `submissions/`.

Install pandas, NumPy, scikit-learn, and PyTorch. DistilBERT notebooks also require Transformers and access to the model weights.
