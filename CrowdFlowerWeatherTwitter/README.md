# CrowdFlower Weather Twitter

Predict sentiment, timing, and weather attributes from tweets about the weather. The model estimates each target with a separate ridge regression.

[Competition and data on Kaggle](https://www.kaggle.com/competitions/crowdflower-weather-twitter)

## Notebooks and Kaggle results

| Notebook | Public score | Private score |
| --- | ---: | ---: |
| [TF-IDF + ridge regression](submission.ipynb) | 0.15768 | 0.15806 |

Extract the files listed in the notebook into `data/`. Run the notebook from this repo to write predictions under `submissions/`.

Install pandas, NumPy, scikit-learn, and PyTorch. DistilBERT notebooks also require Transformers and access to the model weights.
