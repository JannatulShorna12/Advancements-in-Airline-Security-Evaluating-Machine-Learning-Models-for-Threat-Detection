# Advancements in Airline Security: Evaluating Machine Learning Models for Threat Detection

[![TAJET 2024](https://img.shields.io/badge/TAJET-2024-1f6feb)](https://doi.org/10.37547/tajet/Volume06Issue10-10)
[![DOI](https://img.shields.io/badge/DOI-10.37547%2Ftajet%2FVolume06Issue10--10-blue)](https://doi.org/10.37547/tajet/Volume06Issue10-10)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection/blob/main/notebooks/reproduce_paper.ipynb)
[![Tests](https://github.com/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection/actions/workflows/tests.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)](requirements.txt)
[![Data: COMPASS-XP](https://img.shields.io/badge/data-COMPASS--XP%20(CC%20BY%204.0)-e67e22)](https://doi.org/10.5281/zenodo.2654887)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

F. Mahmud, Badruddowza, M. S. U. Sarker, A. Al Mamun, M. K. Alam, M. T. Hasan, M. Z. M. E. Choudhury
and J. F. Shorna, "Advancements in Airline Security: Evaluating Machine Learning Models for Threat
Detection," *The American Journal of Engineering and Technology*, vol. 6, no. 10, pp. 86–99, 2024,
doi: [10.37547/tajet/Volume06Issue10-10](https://doi.org/10.37547/tajet/Volume06Issue10-10).

This repository is an independent reproduction of the paper, made by Jannatul Ferdous Shorna, one of
its authors. It is not the paper's original code, and it does not use the paper's data. It runs the
paper's pipeline (Decision Tree, Random Forest, SVM and a 20-128-64-2 neural network; Min-Max scaling,
chi-square tests and RFE from 30 to 20 features; grid search with 5-fold cross-validation; a 70/30
split) on a public X-ray dataset, under the paper's own random split and under a corrected split that
keeps every physical object on one side. It recreates Table 1 and Chart 1 and adds bootstrap
confidence intervals, paired model tests, learning curves and twelve further figures.

**[Paper](https://doi.org/10.37547/tajet/Volume06Issue10-10)** | **[Data availability](#data-availability)** |
**[Results](#results)** | **[Figures](#figures)** | **[Run](#run)** | **[Provenance](#provenance)** |
**[Limitations](#limitations)** | **[How to cite](#how-to-cite)** | **[Related work](#related-work-by-the-authors)**

![The paper's Chart 1 next to this study, on objects never seen in training](figures/chart1_object.png)

<details>
<summary>Abstract and keywords of the paper (verbatim, p. 87)</summary>

This study assessed the performance of four machine learning algorithms—Decision Tree (DT), Random
Forest (RF), Support Vector Machine (SVM), and Neural Network (NN)—for predicting airline security
threats using a dataset of 100,000 entries with 30 features. The models were evaluated based on
accuracy, precision, recall, F1-Score, and AUC-ROC. The Neural Network achieved the highest
performance, with an accuracy of 88%, precision of 86%, recall of 85%, F1-Score of 85.5%, and
AUC-ROC of 0.90, demonstrating superior capability in capturing complex, non-linear patterns. The
Random Forest model followed, with an accuracy of 85%, precision of 83%, recall of 82%, F1-Score of
82.5%, and AUC-ROC of 0.87, offering a robust and generalizable solution. The SVM model attained an
accuracy of 81%, precision of 80%, recall of 78%, F1-Score of 79%, and AUC-ROC of 0.84, showing
effective binary classification but with higher computational costs. The Decision Tree model, while
interpretable, had the lowest performance metrics: accuracy of 78%, precision of 76%, recall of 72%,
F1-Score of 74%, and AUC-ROC of 0.79. The results indicate that Neural Networks and Random Forests
are the most effective models for airline security threat detection, with Neural Networks providing
the highest overall accuracy and AUC-ROC.

**Keywords:** Machine Learning, Decision Tree (DT), Random Forest (RF), Support Vector Machine (SVM),
Neural Network (NN), Airline Security, Predictive Modeling, Classification Algorithms.

</details>

| Author (paper, p. 86) | Affiliation |
|---|---|
| Fuad Mahmud | Department of Information Assurance and Cybersecurity, Gannon University, USA |
| Badruddowza | Department of Computer & Info Science, Gannon University, Erie, Pennsylvania, USA |
| Md Shohail Uddin Sarker | Department of Computer & Info Science, Gannon University, Erie, Pennsylvania, USA |
| Abdullah Al Mamun | Department of Computer & Info Science, Gannon University, Erie, Pennsylvania, USA |
| Md Khorshed Alam | Department of Professional Security Studies, New Jersey City University, Jersey City, New Jersey, USA |
| Md Tarek Hasan | Department of Professional Security Studies, New Jersey City University, Jersey City, New Jersey, USA |
| Mashaeikh Zaman Md. Eftakhar Choudhury | Master of Social Science in Security Studies, Bangladesh University of Professional (BUP), Dhaka, Bangladesh |
| Jannatul Ferdous Shorna | College of Engineering and Computer Science, Florida Atlantic University, Boca Raton, Florida, USA |

## Data availability

The original study used a dataset that "was derived from diverse sources, encompassing public and
private airline security records, passenger screening data, and behavioral analytics" and "contains
100,000 entries and 30 features" (Mahmud et al., 2024, pp. 88–89) that is not publicly available; the
[journal-linked Zenodo deposit](https://zenodo.org/records/13981482) holds only the article PDF. To
make the analysis reproducible, this repository applies the paper's preprocessing, models and
evaluation protocol to a publicly available real-world benchmark: COMPASS-XP (Griffin, Caldwell and
Andrews, 2019, [doi: 10.5281/zenodo.2654887](https://doi.org/10.5281/zenodo.2654887), CC BY 4.0).
It contains 1,901 labelled dual-energy X-ray scans of 501 physical objects from 369 categories, 258 of
them (13.6 %) labelled dangerous for aviation, in five X-ray renditions (version 1.0.0, 2019). Each
scan is first turned into 30 numeric features (frozen CNN features reduced by PCA) so that the paper's
30-feature pipeline applies. Because the data differ, the results reported here are not a direct
replication of the published figures. They test whether the published methodology and its conclusions
hold on independent real-world data.

**Getting the data.** The data is not redistributed here. Download `COMPASS-XP.zip` (5.9 GB,
version 1.0.0) from Zenodo and unpack `meta.txt` and the five X-ray folders into `data/compass-xp/`
(the photographs in the archive are not needed):

```bash
curl -L -o COMPASS-XP.zip 'https://zenodo.org/records/2654887/files/COMPASS-XP.zip?download=1'
md5sum COMPASS-XP.zip    # 4890fc31c562886511d375a5e7baa3e0 (on macOS: md5 COMPASS-XP.zip)
unzip -q COMPASS-XP.zip 'COMPASS-XP/meta.txt' 'COMPASS-XP/Colour/*' 'COMPASS-XP/Density/*' \
    'COMPASS-XP/Grey/*' 'COMPASS-XP/High/*' 'COMPASS-XP/Low/*'
mkdir -p data && mv COMPASS-XP data/compass-xp
```

[extract_features.py](scripts/extract_features.py) reads `data/compass-xp/` (or `--data <path>`),
checks the counts (1,901 labelled scans, 258 dangerous, 501 objects, 369 categories) and the SHA-256 of
`meta.txt` and of all 1,901 × 5 images against the values in [data.py](src/airsec/data.py), and stops
if anything differs. The feature kernel behind the stored results ran these download, check and unpack
steps ([its console log](results/logs/kaggle_log_features.json)).
[results/features/meta.csv](results/features/meta.csv) lists each scan's file name, category, object
and dangerous/safe label from `meta.txt`; the bootstrap needs it to keep the scans of one object
together. No image is included.

We found no public dataset of passenger records with threat labels (searched: Kaggle, Hugging Face,
Zenodo, DataCite, GitHub, DHS/TSA open data). Public airport-security data is either aggregate (TSA
checkpoint counts, claims) or image based (body scans, X-ray baggage sets). COMPASS-XP is the closest
openly licensed, real, labelled alternative we found.

## Method

Section names and page numbers refer to the paper. Where the paper gives no value, the setting below
is this repository's choice.

```
X-ray scan ──> frozen ImageNet CNN (DenseNet-201 or DINOv2, chosen by CV), 4-flip average
           ──> 30 features (PCA, fitted on training rows)   [or 30 hand-crafted intensity features]
           ──> Min-Max scaling ──> chi-square ──> RFE ──> 20 features
           ──> Decision Tree | Random Forest | SVM (RBF) | NN 20-128-64-2 softmax (Adam, early stopping)
           ──> grid search, 5-fold cross-validation on the 70 % training split
           ──> accuracy, precision, recall, F1, ROC AUC on the 30 % test split
```

### Preprocessing (Data Preprocessing, p. 89)

| Step | Paper | This repository | Code |
|---|---|---|---|
| 30 input features | 30 tabular columns | first 30 principal components of frozen CNN features (DenseNet-201 or DINOv2 ViT-B/14, averaged over 4 flips), fitted on training rows; a second view uses 30 hand-crafted intensity descriptors | [embed.py](src/airsec/embed.py), [preprocess.py](src/airsec/preprocess.py), [handcrafted.py](src/airsec/handcrafted.py) |
| Missing values | mean for numerical, mode for categorical features | mean imputation; COMPASS-XP has no gaps and no categorical inputs | [preprocess.py](src/airsec/preprocess.py) |
| Encoding | One-Hot / Label Encoding | not needed: every input is numeric | – |
| Normalisation | Min-Max Scaling | `MinMaxScaler(clip=True)` fitted on training rows | [preprocess.py](src/airsec/preprocess.py) |
| Feature selection | chi-square tests and Recursive Feature Elimination, 30 → 20 | `SelectKBest(chi2, k=25)`, then `RFE(LogisticRegression)` to 20 | [preprocess.py](src/airsec/preprocess.py) |
| Order | not stated | every step is fitted inside each training split, and again inside each cross-validation fold; the test rows never reach a fitted step before scoring. No resampling is used (class weights instead) | [pipeline.py](src/airsec/pipeline.py) |
| Split | 70 % training set, 30 % test set | stratified 70/30 under the protocols below, 10 splits each | [splits.py](src/airsec/splits.py) |

### Models (Model Selection, pp. 89–90; model descriptions, pp. 91–93)

| Model | Paper | This repository | Code |
|---|---|---|---|
| Decision Tree | Gini impurity; tune maximum depth and minimum samples to split | `DecisionTreeClassifier(criterion="gini")`, depth 3, 5, 8, 12 or unlimited × minimum split 2, 10 or 30 (15 settings) | [models.py](src/airsec/models.py) |
| Random Forest | majority vote of trees; tune number of trees, depth, minimum samples per leaf, features per split | `RandomForestClassifier`, 200 or 500 trees × depth unlimited or 12 × leaf 1 or 3 × features `sqrt` or 0.5 (16 settings) | [models.py](src/airsec/models.py) |
| SVM | RBF kernel; tune C and γ | `SVC(kernel="rbf")`, C 0.3–30 × γ `scale`, 0.1, 0.3 or 1 (20 settings) | [models.py](src/airsec/models.py) |
| Neural network | two hidden layers of 128 and 64 neurons, ReLU, softmax output, Adam, early stopping; tune layers and neurons, learning rate, batch size, epochs | PyTorch 20-128-64-2 network, Adam, early stopping on a grouped hold-back of the training rows; hidden layers 128-64, 256-128 or 64-32 × learning rate 1e-3 or 3e-4 × batch 32 or 64 (12 settings). Reported twice: with the size searched, and restricted to the paper's 128-64 | [mlp.py](src/airsec/mlp.py), [models.py](src/airsec/models.py) |

### Training and evaluation (Model Training, p. 90; Model Evaluation, pp. 90–91; Hyperparameter Optimization and Performance Comparison, p. 91)

| Step | Paper | This repository | Code |
|---|---|---|---|
| Tuning | grid search with 5-fold cross-validation on the training set | 5-fold (grouped) cross-validation; the winner has the highest mean fold ROC AUC. The feature view is searched like any other hyperparameter: 8 CNN views per run | [pipeline.py](src/airsec/pipeline.py) |
| Class imbalance | not stated | balanced class weights in every model | [models.py](src/airsec/models.py), [mlp.py](src/airsec/mlp.py) |
| Decision threshold | not stated | the cut-off that maximises F1 on out-of-fold training scores, placed halfway to the next lower score; each model's default rule is reported as well | [metrics.py](src/airsec/metrics.py) |
| Metrics | accuracy, precision, recall, F1-score, AUC-ROC, confusion matrices, ROC curves | the same, plus balanced accuracy, specificity and PR AUC; one metric function for every model and baseline | [metrics.py](src/airsec/metrics.py) |
| Repetitions | one split | 10 splits per protocol (seeds 0–9); mean ± SD over splits, 95 % cluster-bootstrap intervals, paired model comparisons with the corrected resampled t-test (Nadeau and Bengio) and Holm adjustment | [report.py](src/airsec/report.py) |
| Learning curve | not in the paper | each model's chosen setting is refit, preprocessing included, on nested 10, 20, 40, 60 and 80 % shares of the training objects (categories under the class protocol, scans under the random split), drawn separately for dangerous and safe, and scored on the same test split; 100 % is the reported result | [pipeline.py](src/airsec/pipeline.py), [splits.py](src/airsec/splits.py) |

### Protocols

| Protocol | Rule | Role |
|---|---|---|
| **view** | plain random split of scans, as in the paper | **paper-literal.** Optimistic here: other poses of a test object are seen in training |
| **object** | a physical object is entirely in train or entirely in test | **corrected, main result:** no object leaks across the split |
| class | an object category is entirely in train or entirely in test | harder: new kinds of item |

Within each run, preprocessing, feature selection, hyperparameters, feature view and decision
threshold are fitted on that run's training split only, inside cross-validation where needed; test
labels are used only for scoring. There is no separate improved model: the two additions (the feature
view chosen by cross-validation and the searched network size) are part of every run, and the network
restricted to the paper's size is shown next to the searched one.

**Confidence intervals.** Each replicate of the bootstrap draws the dataset's objects (categories under
the class protocol) with replacement, weights every test scan of every split by how often its object
was drawn, and averages the metric over the 10 splits (1,000 replicates, percentile interval,
[report.py](src/airsec/report.py)). Scans of one object are not independent, so they move together.
The models are not refit, so the interval shows how much the result depends on which scans happened
to be tested; the SD over splits shows how much it moves when the split, and with it the training,
changes.

## Results

All numbers: [results/tables/](results/tables/), rebuilt from the stored runs by
[make_report.py](scripts/make_report.py). Each cell: paper / this study, **mean ± SD over 10 splits**,
with the 95 % bootstrap interval below. Accuracy, precision, recall and F1 in %. Decisions use the
F1-tuned cut-off.

### Table 1 (p. 94), corrected protocol: unseen objects

[table1_object.csv](results/tables/table1_object.csv)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 78 / **82.0 ± 3.6**<br>[79.8, 84.2] | 76 / **37.4 ± 6.2**<br>[28.0, 47.5] | 72 / **49.9 ± 24.9**<br>[43.6, 55.4] | 74 / **39.2 ± 14.4**<br>[31.9, 45.1] | 0.79 / **0.778 ± 0.041**<br>[0.739, 0.812] |
| Random Forest | 85 / **89.8 ± 2.8**<br>[87.8, 91.9] | 83 / **64.1 ± 12.4**<br>[54.4, 72.3] | 82 / **62.2 ± 15.7**<br>[54.8, 69.5] | 82.5 / **61.3 ± 9.0**<br>[53.2, 67.9] | 0.87 / **0.888 ± 0.048**<br>[0.847, 0.928] |
| SVM (RBF) | 81 / **88.3 ± 2.1**<br>[86.2, 90.7] | 80 / **55.5 ± 6.5**<br>[45.5, 64.6] | 78 / **69.1 ± 12.2**<br>[60.0, 78.3] | 79 / **60.7 ± 5.3**<br>[51.5, 68.2] | 0.84 / **0.892 ± 0.039**<br>[0.849, 0.931] |
| NN, layer sizes searched | 88 / **87.6 ± 2.8**<br>[85.4, 89.9] | 86 / **54.2 ± 9.6**<br>[44.1, 63.3] | 85 / **69.3 ± 10.9**<br>[60.0, 78.0] | 85.5 / **59.6 ± 4.8**<br>[50.4, 67.2] | 0.90 / **0.889 ± 0.041**<br>[0.849, 0.929] |
| NN, paper's 20-128-64-2 | 88 / **87.8 ± 3.9**<br>[85.7, 89.9] | 86 / **56.8 ± 13.1**<br>[46.9, 65.2] | 85 / **65.8 ± 12.1**<br>[57.3, 74.1] | 85.5 / **59.0 ± 6.5**<br>[50.6, 65.6] | 0.90 / **0.888 ± 0.038**<br>[0.847, 0.928] |
| Always "safe" | — / **86.7 ± 1.9** | — / **0.0** | — / **0.0** | — / **0.0** | — / **0.500** |

### Table 1 (p. 94), paper-literal protocol: random scan split

[table1_view.csv](results/tables/table1_view.csv)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 78 / **82.8 ± 5.0**<br>[80.8, 84.7] | 76 / **37.8 ± 15.5**<br>[31.0, 44.5] | 72 / **51.2 ± 21.3**<br>[45.6, 56.2] | 74 / **42.1 ± 15.6**<br>[36.3, 47.2] | 0.79 / **0.815 ± 0.034**<br>[0.786, 0.842] |
| Random Forest | 85 / **91.3 ± 1.2**<br>[89.4, 93.2] | 83 / **69.3 ± 7.1**<br>[60.2, 77.6] | 82 / **67.8 ± 10.4**<br>[59.0, 75.6] | 82.5 / **67.6 ± 3.7**<br>[60.0, 74.3] | 0.87 / **0.931 ± 0.016**<br>[0.906, 0.955] |
| SVM (RBF) | 81 / **90.5 ± 1.1**<br>[88.7, 92.2] | 80 / **63.3 ± 4.6**<br>[54.4, 71.6] | 78 / **72.5 ± 7.0**<br>[64.9, 78.9] | 79 / **67.3 ± 3.5**<br>[60.3, 73.4] | 0.84 / **0.935 ± 0.014**<br>[0.914, 0.953] |
| NN, layer sizes searched | 88 / **89.8 ± 2.5**<br>[87.8, 91.6] | 86 / **62.5 ± 9.1**<br>[53.2, 70.6] | 85 / **70.1 ± 6.1**<br>[61.7, 77.4] | 85.5 / **65.4 ± 4.2**<br>[57.9, 71.4] | 0.90 / **0.921 ± 0.014**<br>[0.894, 0.943] |
| NN, paper's 20-128-64-2 | 88 / **90.4 ± 1.6**<br>[88.3, 92.2] | 86 / **64.1 ± 7.7**<br>[54.9, 72.7] | 85 / **70.1 ± 7.7**<br>[61.6, 77.7] | 85.5 / **66.3 ± 3.6**<br>[58.3, 72.8] | 0.90 / **0.922 ± 0.010**<br>[0.895, 0.946] |
| Always "safe" | — / **86.5 ± 0.0** | — / **0.0** | — / **0.0** | — / **0.0** | — / **0.500** |

These scores are higher than the corrected ones because other poses of a test object are in the
training set (the protocol gap below). They are not a better model.

### ROC AUC and F1 under the three protocols

[bootstrap_ci.csv](results/tables/bootstrap_ci.csv), [summary.csv](results/tables/summary.csv);
the unseen-categories Table 1 is in [table1_class.csv](results/tables/table1_class.csv).

| ROC AUC | Paper | Random scans (paper-literal) | Unseen objects (corrected) | Unseen categories |
|---|---:|---:|---:|---:|
| Decision Tree | 0.79 | 0.815 ± 0.034 [0.786, 0.842] | 0.778 ± 0.041 [0.739, 0.812] | 0.773 ± 0.053 [0.734, 0.812] |
| Random Forest | 0.87 | 0.931 ± 0.016 [0.906, 0.955] | 0.888 ± 0.048 [0.847, 0.928] | 0.858 ± 0.042 [0.803, 0.906] |
| SVM (RBF) | 0.84 | 0.935 ± 0.014 [0.914, 0.953] | 0.892 ± 0.039 [0.849, 0.931] | 0.874 ± 0.037 [0.826, 0.918] |
| NN, layer sizes searched | 0.90 | 0.921 ± 0.014 [0.894, 0.943] | 0.889 ± 0.041 [0.849, 0.929] | 0.879 ± 0.037 [0.831, 0.920] |
| NN, paper's 20-128-64-2 | 0.90 | 0.922 ± 0.010 [0.895, 0.946] | 0.888 ± 0.038 [0.847, 0.928] | 0.875 ± 0.040 [0.827, 0.915] |

| F1 (%) | Paper | Random scans (paper-literal) | Unseen objects (corrected) | Unseen categories |
|---|---:|---:|---:|---:|
| Decision Tree | 74 | 42.1 ± 15.6 [36.3, 47.2] | 39.2 ± 14.4 [31.9, 45.1] | 45.5 ± 8.5 [34.5, 53.4] |
| Random Forest | 82.5 | 67.6 ± 3.7 [60.0, 74.3] | 61.3 ± 9.0 [53.2, 67.9] | 55.9 ± 8.1 [42.3, 64.9] |
| SVM (RBF) | 79 | 67.3 ± 3.5 [60.3, 73.4] | 60.7 ± 5.3 [51.5, 68.2] | 57.3 ± 9.8 [43.8, 66.6] |
| NN, layer sizes searched | 85.5 | 65.4 ± 4.2 [57.9, 71.4] | 59.6 ± 4.8 [50.4, 67.2] | 58.2 ± 8.1 [44.6, 66.9] |
| NN, paper's 20-128-64-2 | 85.5 | 66.3 ± 3.6 [58.3, 72.8] | 59.0 ± 6.5 [50.6, 65.6] | 54.3 ± 11.6 [40.8, 62.9] |

### Compared with the paper

- **Ranking quality (AUC) is in the paper's range.** On unseen objects RF, SVM and the networks reach
  0.888–0.892, inside the paper's 0.84–0.90, and the Decision Tree is the weakest model, as in the
  paper (0.778 against 0.79). This is a comparison across different data, not a confirmation of the
  paper's numbers.
- **Only the Decision Tree gap is significant.** The Decision Tree is below RF, SVM and the network in
  all 10 splits of every protocol (corrected resampled t-test, Holm-adjusted p ≤ 0.042,
  [model_tests_*.csv](results/tables/model_tests_object.csv)). RF, SVM and the network differ by at
  most 0.021 AUC and no difference among them is significant (unadjusted p > 0.26), so the paper's
  order NN > RF > SVM is not reproduced, and no model among the three is best here.
- **Precision and F1 are lower than the paper's** (F1 59–61 % against 79–85.5 % on unseen objects).
  13.6 % of COMPASS-XP scans are dangerous, against about 43.5 % implied by the paper's Table 1
  ([report.py](src/airsec/report.py), `paper_prevalence`). At the same detection quality, a rarer
  positive class gives more false alarms per detection. Accuracy says little here: always answering
  "safe" scores 86.7 %.
- **Most of the precision gap is the threat share.** Re-weighting each split's measured recall and
  specificity to the paper's threat share gives RF, SVM and the networks precision 85–90 % (paper:
  80–86 %) and F1 72–76 % (paper: 79–85.5 %); what remains is recall, 62–69 % against 78–85 %
  ([reweighted_object.csv](results/tables/reweighted_object.csv)). This is arithmetic on our
  confusion matrices, not a measurement on the paper's data.
- **The paper's random split flatters every model.** Letting other poses of a test object into
  training raises the RF/SVM/NN mean AUC from 0.890 to 0.929 ([protocol_gap.png](figures/protocol_gap.png)).
  The paper used a random split; whether its passenger data had a similar dependence between rows is
  not stated.
- **New kinds of item are harder.** Holding out whole categories gives AUC 0.86–0.88 for RF, SVM and
  the networks.
- **Deep features matter; the backbone matters less.** On 30 hand-crafted intensity features the same
  pipeline reaches AUC 0.784 on unseen objects (RF/SVM/NN mean), against 0.883–0.896 for each of the
  eight CNN views ([feature_views_object.csv](results/tables/feature_views_object.csv)).
  Cross-validation picked a high-resolution view with all five X-ray renditions in 88 of 150
  model-runs ([selected_models.csv](results/tables/selected_models.csv)).
- **The tuned cut-off can fail for the Decision Tree.** In 2 of its 30 runs (unseen objects seed 3,
  random scans seed 5) the cut-off from cross-validation leaves recall under 15 % where the default
  rule still detects threats ([all_metrics.csv](results/tables/all_metrics.csv)); with the default rule
  the tree's F1 on unseen objects is 44.4 ± 4.8 ([table1_object_default_rule.csv](results/tables/table1_object_default_rule.csv)).

### Results by split

Unseen objects, ROC AUC / F1 (%) of each model on each split
([all_metrics.csv](results/tables/all_metrics.csv)). The spread between splits (RF 0.792–0.952) is
larger than the differences between RF, SVM and the networks.

| Seed | DT | RF | SVM | NN (size searched) | NN 20-128-64-2 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.775 / 47.5 | 0.891 / 59.8 | 0.865 / 59.2 | 0.872 / 61.8 | 0.872 / 61.8 |
| 1 | 0.777 / 40.0 | 0.908 / 59.2 | 0.906 / 56.0 | 0.916 / 59.5 | 0.920 / 64.4 |
| 2 | 0.770 / 40.9 | 0.868 / 67.6 | 0.868 / 63.5 | 0.871 / 59.7 | 0.868 / 62.0 |
| 3 | 0.717 / 4.3 | 0.834 / 42.0 | 0.856 / 51.3 | 0.834 / 53.3 | 0.834 / 54.0 |
| 4 | 0.791 / 26.0 | 0.929 / 61.6 | 0.929 / 63.2 | 0.910 / 55.0 | 0.910 / 55.0 |
| 5 | 0.739 / 48.8 | 0.876 / 59.9 | 0.890 / 62.8 | 0.902 / 62.2 | 0.903 / 51.1 |
| 6 | 0.797 / 50.7 | 0.915 / 64.1 | 0.907 / 66.7 | 0.918 / 67.1 | 0.915 / 66.7 |
| 7 | 0.802 / 49.2 | 0.919 / 66.2 | 0.939 / 68.2 | 0.921 / 66.3 | 0.901 / 64.9 |
| 8 | 0.745 / 37.1 | 0.792 / 56.1 | 0.822 / 55.3 | 0.813 / 54.2 | 0.822 / 47.6 |
| 9 | 0.865 / 47.4 | 0.952 / 76.9 | 0.940 / 61.3 | 0.939 / 57.3 | 0.938 / 62.5 |

### Learning curves

[learning_curves.csv](results/tables/learning_curves.csv) (every protocol), per split in
[results/learning_curves/](results/learning_curves/), figure
[learning_curves.png](figures/learning_curves.png). Unseen objects, test ROC AUC, mean ± SD over 10
splits; the training counts are means over the splits.

| Training objects used | DT | RF | SVM | NN (size searched) | NN 20-128-64-2 |
|---|---:|---:|---:|---:|---:|
| 10 % (36 objects, 138 scans) | 0.625 ± 0.078 | 0.783 ± 0.087 | 0.831 ± 0.066 | 0.817 ± 0.076 | 0.802 ± 0.121 |
| 20 % (71, 271) | 0.686 ± 0.059 | 0.828 ± 0.058 | 0.862 ± 0.050 | 0.824 ± 0.083 | 0.848 ± 0.045 |
| 40 % (141, 537) | 0.738 ± 0.061 | 0.854 ± 0.045 | 0.876 ± 0.048 | 0.876 ± 0.038 | 0.870 ± 0.038 |
| 60 % (212, 802) | 0.767 ± 0.044 | 0.870 ± 0.045 | 0.881 ± 0.040 | 0.872 ± 0.043 | 0.873 ± 0.039 |
| 80 % (282, 1,066) | 0.760 ± 0.028 | 0.873 ± 0.039 | 0.881 ± 0.037 | 0.876 ± 0.037 | 0.873 ± 0.038 |
| 100 % (351, 1,331) | 0.778 ± 0.041 | 0.888 ± 0.048 | 0.892 ± 0.039 | 0.889 ± 0.041 | 0.888 ± 0.038 |

- **On unseen objects the curves still rise a little at the end.** From 80 % to 100 % of the training
  objects the AUC of RF, SVM and both networks rises by 0.011–0.016, in 8 or 9 of the 10 splits for
  each model ([results/learning_curves/](results/learning_curves/)), after a change of at most 0.004
  from 60 % to 80 %. The rise is small next to the SD over splits (about 0.04), so more distinct
  objects might help, but not by much.
- **Under the random split and on unseen categories they are flat from 80 %:** the mean change from
  80 % to 100 % is between −0.006 and +0.004 for RF, SVM and the networks.
- **Small training sets.** With 10 % of the training objects SVM has the highest mean AUC (0.831), as
  it does at 10 % under the other two protocols; the Decision Tree is the lowest at every share under
  every protocol. With 10 % of the training categories (about 27) the networks vary most between
  splits (SD 0.18–0.19).
- The settings are those chosen on the full training split and are not tuned again on the smaller
  shares, so the curves show what fewer training examples cost a fixed setting. The 100 % point is the
  test AUC of Table 1.

### Paper → output

| Paper | Output |
|---|---|
| Table 1 (p. 94), published values | `PAPER_TABLE1` in [config.py](src/airsec/config.py) |
| Table 1 (p. 94), re-run | [table1_object.csv](results/tables/table1_object.csv) (corrected), [table1_view.csv](results/tables/table1_view.csv) (paper-literal), [table1_class.csv](results/tables/table1_class.csv); default decision rule: `table1_*_default_rule.csv` |
| Chart 1 (p. 95) | [chart1_object.png](figures/chart1_object.png), [chart1_view.png](figures/chart1_view.png), [chart1_class.png](figures/chart1_class.png) |
| Confusion matrices and ROC curves (Model Evaluation, pp. 90–91) | `figures/confusion_*_seed0.png`, `figures/roc_*_seed0.png`; every test score in [results/predictions/](results/predictions/) |
| Data Preprocessing (p. 89) | [preprocess.py](src/airsec/preprocess.py), [splits.py](src/airsec/splits.py); the 20 selected features of every run in `results/runs/*.json` (`selected_features`) |
| Model Selection and Hyperparameter Optimization (pp. 89–91) | [models.py](src/airsec/models.py), [mlp.py](src/airsec/mlp.py), [pipeline.py](src/airsec/pipeline.py); chosen settings in [selected_models.csv](results/tables/selected_models.csv), all 567 candidates per run in `results/runs/*.json` (`candidates`) |
| Not in the paper | bootstrap intervals, threat-share re-weighting, fixed feature views, paired tests, learning curves ([learning_curves.csv](results/tables/learning_curves.csv), [results/learning_curves/](results/learning_curves/)): the other files in [results/tables/](results/tables/) |

## Figures

Every figure is built by [figures.py](src/airsec/figures.py) from the stored runs, predictions and
tables only, in colours that stay distinct with the common forms of colour blindness.

| Figure | Shows |
|---|---|
| [chart1_object.png](figures/chart1_object.png), [chart1_view.png](figures/chart1_view.png), [chart1_class.png](figures/chart1_class.png) | Chart 1 (p. 95): the paper's values (grey) next to this study, mean ± SD over 10 splits, one per protocol |
| [bootstrap_ci_object.png](figures/bootstrap_ci_object.png), [bootstrap_ci_view.png](figures/bootstrap_ci_view.png), [bootstrap_ci_class.png](figures/bootstrap_ci_class.png) | all five metrics with 95 % bootstrap intervals; the paper's values as grey diamonds |
| [protocol_gap.png](figures/protocol_gap.png) | AUC and F1 under the three protocols, with intervals |
| [seed_stability.png](figures/seed_stability.png) | every split's AUC and F1, per model and protocol |
| [roc_object_seed0.png](figures/roc_object_seed0.png), [roc_view_seed0.png](figures/roc_view_seed0.png), [roc_class_seed0.png](figures/roc_class_seed0.png) | ROC curves on the seed-0 test split |
| [pr_object_seed0.png](figures/pr_object_seed0.png), [pr_view_seed0.png](figures/pr_view_seed0.png), [pr_class_seed0.png](figures/pr_class_seed0.png) | precision-recall curves and average precision on the seed-0 test split |
| [confusion_object_seed0.png](figures/confusion_object_seed0.png), [confusion_view_seed0.png](figures/confusion_view_seed0.png), [confusion_class_seed0.png](figures/confusion_class_seed0.png) | confusion matrices on the seed-0 test split, F1-tuned cut-off |
| [threshold_object_seed0.png](figures/threshold_object_seed0.png) | test precision, recall and F1 at every cut-off, with the cut-off chosen on training folds |
| [calibration_object.png](figures/calibration_object.png) | reliability diagram over all test scans of the 10 splits (SVM gives a margin, not a probability) |
| [scores_object.png](figures/scores_object.png) | test score distributions of safe and threat scans |
| [learning_curves.png](figures/learning_curves.png) | test AUC of each chosen setting refit on 10–100 % of the training scans, objects or categories, mean ± SD over 10 splits; the counts in the panel titles are means over the splits |

<p align="center"><img src="figures/protocol_gap.png" width="90%"></p>
<p align="center"><img src="figures/bootstrap_ci_object.png" width="100%"></p>
<p align="center"><img src="figures/seed_stability.png" width="100%"></p>
<p align="center"><img src="figures/learning_curves.png" width="100%"></p>
<p align="center"><img src="figures/roc_object_seed0.png" width="45%"> <img src="figures/pr_object_seed0.png" width="45%"></p>
<p align="center"><img src="figures/threshold_object_seed0.png" width="100%"></p>
<p align="center"><img src="figures/calibration_object.png" width="45%"> <img src="figures/confusion_object_seed0.png" width="100%"></p>

With balanced class weights, the tree and the networks give threat probabilities that are too high
for most scans (their curves lie below the diagonal); the Random Forest's lie closer to it
([calibration_object.png](figures/calibration_object.png)). The cut-off is tuned on training folds,
so this does not change the tables, but the raw probabilities should not be read as threat shares.

## Run

Commands in order, from the repository root.

```bash
# 1. Get the code and the pinned libraries (Python 3.13)
git clone https://github.com/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection.git
cd Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # tables and figures alone need only numpy pandas scipy scikit-learn matplotlib

# 2. Rebuild every table and figure from the stored results (seconds; no data, no training)
python scripts/make_report.py --results results --figures figures

# 3. Unit tests (tiny synthetic data, no download)
python -m pytest -q tests

# 4. Full experiment: get the data (Data availability), then the features (GPU recommended),
#    then the models (CPU)
python scripts/extract_features.py --data data/compass-xp --out features
python scripts/run_paper_pipeline.py --features features --out results
python scripts/make_report.py --results results --figures figures
```

`scripts/run_paper_pipeline.py` runs the unit tests first and stops if one fails. For a quick check,
`scripts/extract_features.py --limit 600` and `scripts/run_paper_pipeline.py --quick --seeds 0` give a
small smoke run. The stored results came from Kaggle kernels running these scripts: one GPU kernel for
step 4's features, then six kernels for the models, each with one protocol and five seeds
(`--protocols object --seeds 0 1 2 3 4`, and so on; [run_info.json](results/run_info.json) lists each
kernel's arguments). Each kernel ran its five seeds side by side on 4 CPU cores: one protocol and seed
took 48–94 minutes, a whole kernel 128–140 minutes.

The Colab notebook [reproduce_paper.ipynb](notebooks/reproduce_paper.ipynb) runs step 2 in the
browser and shows every table and figure.

## Repository layout

```
src/airsec/
  data.py           COMPASS-XP labels, counts and SHA-256 checks
  embed.py          frozen CNN features
  handcrafted.py    30 intensity descriptors (baseline view)
  preprocess.py     paper preprocessing: Min-Max, chi-square, RFE 30 -> 20
  models.py         DT / RF / SVM / NN and their search grids
  mlp.py            the paper's 20-128-64-2 softmax network (PyTorch, scikit-learn API)
  splits.py         grouped 70/30 split, 5-fold CV, learning-curve subsets
  metrics.py        one metric function for every model; F1-tuned cut-off
  pipeline.py       one full run: search, threshold, refit, test, learning curve
  report.py         tables, bootstrap intervals, paired tests, threat-share re-weighting, learning curves
  figures.py        every figure, from stored results only
  config.py         the paper's Table 1, protocols, seeds, feature sets, learning-curve shares
scripts/
  extract_features.py    stage 1: check COMPASS-XP and compute CNN features
  run_paper_pipeline.py  stage 2: the paper's protocol for every split protocol and seed
  make_report.py         rebuild results/tables/ and figures/
tests/              unit tests on tiny synthetic data
notebooks/reproduce_paper.ipynb
                    Colab notebook: rebuild and show every table and figure
results/
  runs/             one JSON per protocol and seed (chosen settings, all CV candidates, test metrics)
  predictions/      per-scan test scores and decisions of every model (.csv.gz)
  learning_curves/  test AUC of each chosen setting refit on 10-100 % of the training groups
  tables/           every table as CSV
  features/         feature-extraction record and the scan labels
  logs/             Kaggle console logs, run records and unit-test logs of each kernel
  run_info.json     the run records compiled: code version, Python, libraries, arguments, timings
  environment.txt   library versions recorded by the runs
figures/            every figure
requirements.in     direct dependencies
requirements.txt    pinned versions
CITATION.cff        how to cite the paper and this repository
.github/workflows/tests.yml
                    unit tests and the rebuild of every table and figure on each push
```

## Provenance

- **Code version of the results.** Every run file records the version of the code it ran: the first
  12 hex digits of the SHA-256 over the `.py` files under `src/`, `scripts/` and `tests/` (sorted by
  path), followed by `requirements.txt`. The feature kernel, the six model kernels and all 30 run files
  record `7b59e4da6465` ([run_info.json](results/run_info.json)), and so do the files in this
  repository (command below).
- **Environment.** Python 3.13.18 in five model kernels, 3.13.16 in the sixth (random scans, seeds
  5–9) and in the feature kernel. The sixth model kernel ran in a GPU session because Kaggle allows five
  CPU sessions at once; its models still trained on the CPU. Library versions:
  [environment.txt](results/environment.txt); pinned for reuse in [requirements.txt](requirements.txt).
- **Runtime.** Model kernels 7,683–8,404 s each (48,303 s in total), 2,866–5,643 s per protocol and
  seed; feature kernel 1,972 s on a GPU, after 2,061 s to download the data from Zenodo.
- **Logs.** Console logs `results/logs/kaggle_log_*.json` (the feature kernel's,
  [kaggle_log_features.json](results/logs/kaggle_log_features.json), includes the data download), run
  records `results/logs/paper_pipeline_*.json`, unit-test logs `results/logs/tests_*.log`, and the
  feature run's record [extract_features.json](results/features/extract_features.json). The Kaggle user
  name in the input paths of the run records is replaced by `<kaggle-user>`.
- **Determinism.** Each seed fixes the split, the cross-validation folds and the model randomness;
  the models trained on the CPU. The stored tables and figures were built on macOS with the pinned
  versions, and rebuilding them there reproduces the CSV files byte for byte. On Linux, as in the
  GitHub workflow, the maths library rounds differently: in the GitHub run 13 of the 20 tables differ
  in the last digit of some numbers, by at most 4.4e-16. On every push the workflow rebuilds the tables
  and checks that every text cell is identical and every number equal to 1e-9.

The code version of a checkout, from the repository root:

```bash
python -c "import hashlib,pathlib as p;f=sorted(x for d in ('src','scripts','tests') for x in p.Path(d).rglob('*.py') if '__pycache__' not in x.parts)+[p.Path('requirements.txt')];print(hashlib.sha256(b''.join(x.read_bytes() for x in f)).hexdigest()[:12])"
```

## Tests

`python -m pytest -q tests` runs 29 unit tests on tiny synthetic data, with no download:

- [test_core.py](tests/test_core.py): the 70/30 split and its grouping (no group on both sides),
  preprocessing fitted on training rows only, 30 → 20 features, the 20-128-64-2 network, the metrics
  against a hand calculation, the F1 cut-off with tied scores, every grid entry, and the learning
  curve (nested shares that keep groups whole and both labels; the 100 % point equals the final refit).
- [test_report.py](tests/test_report.py): threat-share re-weighting, the corrected t-test, the Holm
  adjustment, the bootstrap metrics (unit and integer weights, tied scores in the AUC, repeatable
  draws), and the learning-curve table.
- [test_data.py](tests/test_data.py): label reading and the SHA-256 check.

All 29 passed in each of the six model kernels before the pipeline ran (`results/logs/tests_*.log`),
and they run on GitHub after every push.

## Limitations

- **Different data and task.** The paper's passenger records are not available, so its published
  numbers can be neither confirmed nor refuted here. The comparison shows how the paper's method
  behaves on real security data of another kind: single objects on a tray from one scanner, labelled
  per object category. Real bags are cluttered.
- **The test sets were not untouched during design.** Two pilot runs on the seed-0 splits and an
  earlier full run on seeds 0–4 led to two changes before the final run: adding the high-resolution
  feature views, and placing the cut-off halfway to the next lower score. Test rows of those splits are
  test rows of the final run, so these two choices were made with sight of data that the final
  evaluation treats as unseen. The development runs are not part of this repository.
- **Threat share.** 13.6 % of scans are dangerous, against about 43.5 % implied by the paper's Table 1,
  so accuracy flatters every model (always answering "safe" scores 86.7 %). Precision, recall, F1 and
  AUC are the informative columns.
- **Small differences are noise.** With 1,901 scans and 10 splits, AUC differences of about 0.02
  between models are within noise. The bootstrap intervals hold the models fixed and do not include
  the variation from retraining; the SD over splits does.
- **Feature selection is not tested.** Every run keeps the paper's chi-square and RFE step from 30 to
  20 features, and no run skips it, so what it costs the threat class is not measured. Feature
  selection judged by aggregate scores can understate the damage to a rare class (Ahmed et al., 2026,
  in [Related work](#related-work-by-the-authors)); here the threat class is the rare one.
- **No SHAP values.** The 20 model inputs are principal components of CNN features, fitted and
  selected anew in every run, so attributions to them name no physical property of a scan and do not
  carry over from one run to the next.
- Research code only; not a screening system.

## Licence

Code: MIT, see [LICENSE](LICENSE). The paper and the COMPASS-XP dataset (CC BY 4.0) keep their own
licences.

## How to cite

Please cite the paper:

F. Mahmud, Badruddowza, M. S. U. Sarker, A. Al Mamun, M. K. Alam, M. T. Hasan, M. Z. M. E. Choudhury
and J. F. Shorna, "Advancements in Airline Security: Evaluating Machine Learning Models for Threat
Detection," *The American Journal of Engineering and Technology*, vol. 6, no. 10, pp. 86–99, 2024,
doi: [10.37547/tajet/Volume06Issue10-10](https://doi.org/10.37547/tajet/Volume06Issue10-10).

If you use the code or results of this repository, please cite it as well. When you use the data,
please cite COMPASS-XP.

```bibtex
@article{mahmud2024advancements,
  title   = {Advancements in Airline Security: Evaluating Machine Learning Models for Threat Detection},
  author  = {Mahmud, Fuad and {Badruddowza} and Sarker, Md Shohail Uddin and Al Mamun, Abdullah and
             Alam, Md Khorshed and Hasan, Md Tarek and Choudhury, Mashaeikh Zaman Md. Eftakhar and
             Shorna, Jannatul Ferdous},
  journal = {The American Journal of Engineering and Technology},
  volume  = {6},
  number  = {10},
  pages   = {86--99},
  year    = {2024},
  issn    = {2689-0984},
  doi     = {10.37547/tajet/Volume06Issue10-10}
}

@software{shorna2026airline,
  title  = {Advancements in Airline Security: Evaluating Machine Learning Models for Threat Detection},
  author = {Shorna, Jannatul Ferdous},
  year   = {2026},
  url    = {https://github.com/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection},
  note   = {Independent reproduction on COMPASS-XP: code, results and figures}
}

@misc{griffin2019compassxp,
  title     = {{COMPASS-XP}},
  author    = {Griffin, L. D. and Caldwell, M. and Andrews, J. T. A.},
  publisher = {Zenodo},
  version   = {1.0.0},
  year      = {2019},
  doi       = {10.5281/zenodo.2654887}
}
```

Background on the dataset: M. Caldwell and L. D. Griffin, "Limits on transfer learning from
photographic image data to X-ray threat detection," *Journal of X-Ray Science and Technology*, 27(6),
2019, doi: [10.3233/XST-190545](https://doi.org/10.3233/XST-190545). GitHub's "Cite this repository"
button gives the paper citation from [CITATION.cff](CITATION.cff).

## Related work by the authors

Other published studies by the authors on machine learning for security, fraud and credit data, and
on feature selection:

- T. Ahmed, J. F. Shorna, M. M. R. Akash, M. K. Alam and M. T. Hasan, "DARE-FS: A Selector-Agnostic
  Operator for Detecting and Repairing Class-Specific Feature-Selection Harm," in *2026 IEEE 38th
  International Conference on Tools with Artificial Intelligence (ICTAI)*, Boca Raton, FL, USA,
  pp. 164–171, 2026, doi: [10.1109/ICTAI70596.2026.00031](https://doi.org/10.1109/ICTAI70596.2026.00031).
- M. Islam, S. Rahman, S. A. Niha, M. A. S. Abid, J. F. Shorna, M. T. Hasan and M. S. Jaman,
  "A Data-Driven Leveraging Random Forest Framework for Credit Card Fraud Detection," in *2026 IEEE
  18th International Conference on Computational Intelligence and Communication Networks (CICN)*,
  pp. 1856–1861, 2026, doi: [10.1109/CICN70047.2026.11594295](https://doi.org/10.1109/CICN70047.2026.11594295).
- K. Thakur, M. A. Sayed, S. A. Tisha, M. K. Alam, M. T. Hasan, J. F. Shorna, S. Afrin, M. Z. H. George
  and E. H. Ayon, "Multimodal Deepfake Detection Using Transformer-Based Large Language Models: A Path
  Toward Secure Media and Clinical Integrity," *The American Journal of Engineering and Technology*,
  vol. 7, no. 5, pp. 169–177, 2025, doi: [10.37547/tajet/Volume07Issue05-16](https://doi.org/10.37547/tajet/Volume07Issue05-16).
- A. Al Mamun, A. Nath, S. K. Dey, P. C. Nath, M. M. Rahman, J. F. Shorna and N. Anjum, "Real-Time
  Malware Detection in Cloud Infrastructures Using Convolutional Neural Networks: A Deep Learning
  Framework for Enhanced Cybersecurity," *The American Journal of Engineering and Technology*, vol. 7,
  no. 3, pp. 252–261, 2025, doi: [10.37547/tajet/Volume07Issue03-23](https://doi.org/10.37547/tajet/Volume07Issue03-23).
- Q. G. Nguyen, L. H. Nguyen, M. M. Hosen, M. Rasel, J. F. Shorna, M. S. Mia and S. I. Khan,
  "Enhancing Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models
  for Credit Default Prediction," *The American Journal of Applied Sciences*, vol. 7, no. 1,
  pp. 21–30, 2025, doi: [10.37547/tajas/Volume07Issue01-04](https://doi.org/10.37547/tajas/Volume07Issue01-04).
- M. Al-Imran, E. H. Ayon, M. R. Islam, F. Mahmud, S. Akter, M. K. Alam, M. T. Hasan, S. Afrin,
  J. F. Shorna and M. M. Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
  Detection Systems," *The American Journal of Engineering and Technology*, vol. 6, no. 11, pp. 20–32,
  2024, doi: [10.37547/tajet/Volume06Issue11-04](https://doi.org/10.37547/tajet/Volume06Issue11-04).

## Contact

Jannatul Ferdous Shorna, jshorna2022@fau.edu
