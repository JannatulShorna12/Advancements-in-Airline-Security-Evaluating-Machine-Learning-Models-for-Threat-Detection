"""Constants shared by every stage.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Table 1 (p. 94): PAPER_TABLE1 holds the published values. Data Preprocessing
    (p. 89): 30 features, chi-square and RFE to 20, 70 % training and 30 % test.
    Model Training (p. 90): 5-fold cross-validation. Seeds, split protocols,
    X-ray channels, CNN feature sets and learning-curve shares are this
    repository's settings.
"""

# Table 1 of Mahmud et al. (2024), p. 94. Fractions on a 0-1 scale.
PAPER_TABLE1 = {
    "DT": dict(accuracy=0.78, precision=0.76, recall=0.72, f1=0.74, auc=0.79),
    "RF": dict(accuracy=0.85, precision=0.83, recall=0.82, f1=0.825, auc=0.87),
    "SVM": dict(accuracy=0.81, precision=0.80, recall=0.78, f1=0.79, auc=0.84),
    "NN": dict(accuracy=0.88, precision=0.86, recall=0.85, f1=0.855, auc=0.90),
}
METRICS = ("accuracy", "precision", "recall", "f1", "auc")

# Evaluation protocols. "object": no physical object in both train and test.
# "class": no object category in both (unseen categories).
# "view": random split of scans, as in the paper; poses of one object can
# land on both sides, so this protocol is optimistic.
PROTOCOLS = ("object", "class", "view")
SEEDS = tuple(range(10))
OUTER_FOLDS, TEST_FOLDS = 10, 3  # 3 of 10 stratified (group) folds = 30 % test
INNER_FOLDS = 5
# Learning curves: shares of the training groups (objects, categories or scans) used to refit
# each model's chosen setting; 1.0 is the full training set, i.e. the stored test result.
LEARNING_FRACTIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)

# Paper preprocessing: 30 features -> chi-square -> RFE -> 20 features.
N_FEATURES, K_CHI2, N_SELECTED = 30, 25, 20

CHANNELS = ("Colour", "Density", "Grey", "High", "Low")

# Frozen CNN feature sets: architecture, canvas height x width, pooling, flips averaged, batch.
# 224 x 224 squeezes a 580-pixel-high scan to <= 39 % scale (19 % for the widest);
# the 448 x 912 canvas keeps about 77 %, so small objects survive.
FEATURE_SETS = {
    "densenet201": ("densenet201", 224, 224, "avg", 4, 64),
    "densenet201_hr": ("densenet201", 448, 912, "avgmax", 4, 16),
    "dinov2_vitb14": ("dinov2_vitb14", 224, 224, "clsmean", 4, 64),
    "dinov2_vitb14_hr": ("dinov2_vitb14", 448, 910, "clsmeanmax", 2, 16),
}
