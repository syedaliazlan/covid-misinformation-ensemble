# An Ensemble Machine-Learning Framework for Detecting COVID-19 Misinformation on Social Media

This repository contains the research code accompanying my MSc Cyber Security dissertation at Edge Hill University (2022 to 2023, supervised by Dr Vinh-Thong Ta). The project trains and compares seven classical machine-learning classifiers on the CONSTRAINT shared-task dataset and combines them through a voting ensemble, with the goal of detecting English-language COVID-19 misinformation in tweets and short news articles.

The code is small and intentionally so. The contribution is empirical, on the side of classification performance rather than novel architectures or interpretability claims, and the repository should be read as a faithful reproduction of the thesis pipeline rather than as a state-of-the-art system.

## What the project does

1. **Preprocessing.** Tweets and short articles are cleaned with `tweet-preprocessor` (URLs, mentions, hashtags, emojis, smileys, reserved words, and numbers stripped), lower-cased, punctuation removed, and English stopwords filtered out.
2. **Feature extraction.** Cleaned text is vectorised with TF-IDF.
3. **Classification.** Seven classical classifiers from scikit-learn are trained on the same vectorised text: Multinomial Naive Bayes, Random Forest, AdaBoost, Support Vector Machine, Logistic Regression, Gradient Boosting, and K-Nearest Neighbours.
4. **Ensemble.** A voting ensemble combines the seven predictors. The implementation sums the integer-encoded predictions (fake = 0, real = 1) across classifiers and integer-divides by the number of classifiers, as in the thesis. With seven classifiers this is a unanimity rule, not a majority vote: the ensemble predicts "real" only when all seven classifiers predict "real".
5. **Evaluation.** This code reports accuracy, macro precision, macro recall, macro F1 and ROC-AUC for each classifier and for the ensemble on the CONSTRAINT validation split. The test split has no labels, so only the ensemble's test predictions are saved. The thesis itself reported precision, recall and F1 per class on the validation split (table below); it did not report accuracy or ROC-AUC.

## Repository layout

```
covid-misinformation-ensemble/
├── README.md
├── requirements.txt
├── run.py                       Entry point. Runs the full pipeline.
├── data/
│   ├── README.md                Where to obtain the CONSTRAINT dataset.
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         Text cleaning pipeline.
│   ├── features.py              TF-IDF feature extraction.
│   ├── models.py                Seven classifier definitions.
│   ├── ensemble.py              Hard-vote ensemble.
│   └── evaluate.py              Metrics including ROC-AUC.
└── results/
    ├── README.md                What appears here after a run.
    └── .gitkeep
```

## Reproducibility

All randomised classifiers (Random Forest, AdaBoost, Gradient Boosting, SVM with `probability=True`, Logistic Regression where applicable) are seeded with a single fixed seed of `42`. With the same Python version and pinned library versions in `requirements.txt`, results should be reproducible to within floating-point tolerance on the same hardware.

The CONSTRAINT dataset is not redistributed in this repository. See `data/README.md` for instructions on obtaining it from the original challenge organisers.

## How to run

This project targets Python 3.10. Set up the environment and run the full pipeline as follows:

```
python -m venv .venv
source .venv/bin/activate                # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader stopwords
python run.py --data-dir data --output-dir results
```

`run.py` will preprocess the CONSTRAINT splits, fit and evaluate each individual classifier on the validation set, fit the ensemble, and write per-model and ensemble metrics to `results/`. Test-set ensemble predictions are saved alongside the original test rows in `results/test_with_ensemble_predictions.csv`.

## Outputs

After a successful run, `results/` will contain:

* `per_model_metrics.csv`: accuracy, precision, recall, F1 and ROC-AUC for each classifier on the validation set.
* `ensemble_metrics.csv`: the same metrics for the voting ensemble on the validation set.
* `per_model_classification_reports.txt`: full scikit-learn classification reports for each classifier.
* `test_with_ensemble_predictions.csv`: the test set with the ensemble's predicted label appended.

## Headline findings (thesis Table 2)

| Model | Precision (fake) | Recall (fake) | F1 (fake) | Precision (real) | Recall (real) | F1 (real) |
|---|---|---|---|---|---|---|
| SVM | 0.93 | 0.90 | 0.92 | 0.91 | 0.94 | 0.93 |
| Logistic Regression | 0.92 | 0.89 | 0.91 | 0.90 | 0.93 | 0.92 |
| Random Forest | 0.89 | 0.91 | 0.90 | 0.91 | 0.90 | 0.91 |
| Naive Bayes | 0.94 | 0.84 | 0.89 | 0.87 | 0.95 | 0.91 |
| AdaBoost | 0.89 | 0.87 | 0.88 | 0.88 | 0.91 | 0.89 |
| Gradient Boosting | 0.89 | 0.87 | 0.88 | 0.88 | 0.91 | 0.89 |
| K-Nearest Neighbours | 0.89 | 0.87 | 0.88 | 0.88 | 0.90 | 0.89 |
| Voting ensemble | 0.81 | 0.98 | 0.89 | 0.98 | 0.79 | 0.88 |

Numbers are for the CONSTRAINT validation split (n=2140). The best single model is SVM (F1 0.92 for fake, 0.93 for real). The ensemble did not improve on it (F1 0.89 and 0.88). Its pattern, very high recall for fake (0.98) but low recall for real (0.79), follows from the unanimity rule described above: one dissenting classifier is enough to label a post fake. A true majority vote or a soft-vote ensemble is the obvious next comparison.

## Limitations and known issues

* TF-IDF features are surface-level. Misinformation that paraphrases truthful content and vice versa is harder to separate at this representation level.
* The dataset is single-language (English) and single-event (COVID-19); generalisation to other domains and languages is not evaluated here.
* The ensemble uses a unanimity rule (see above) and does not use class probabilities. A majority vote, a soft-vote variant or a stacking meta-classifier should be compared against it. `src/ensemble.py` includes a `soft_vote` helper for this, not used by the default pipeline.
* No adversarial robustness analysis is included in this repository. That direction is being explored in a separate project, FakeRevealer, where I implemented FGSM and PGD attacks against a multi-modal deepfake detection framework.

## Citation

If you use this repository, please cite the underlying dissertation:

> Azlan, S. A. (2023). MSc Cyber Security Research and Development Project report (COVID-19 misinformation detection with classical machine learning), Edge Hill University. Supervisor: Dr Vinh-Thong Ta.

## Licence

This repository is released for research and educational purposes.

## Contact

Ali Azlan, syd.aliazlan@gmail.com, [aliazlan.net/blog](https://aliazlan.net/blog)
