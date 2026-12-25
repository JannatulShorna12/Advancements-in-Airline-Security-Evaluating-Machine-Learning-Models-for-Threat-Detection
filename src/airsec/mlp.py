"""The paper's neural network as a scikit-learn estimator.

20 inputs -> 128 ReLU -> 64 ReLU -> 2 softmax outputs (threat, safe), trained
with Adam and early stopping on a held-back part of the training data. The
loss is class-weighted cross-entropy because dangerous scans are the minority.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Model Selection, Neural Network (p. 90): two hidden layers of 128 and 64
    neurons, ReLU, softmax output, Adam and early stopping. Result, Neural
    Network (p. 93).
"""
from __future__ import annotations

import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


def stopping_split(y, groups, fraction, seed):
    """Training and early-stopping rows. Whole groups stay on one side."""
    idx = np.arange(len(y))
    if groups is None:
        split = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        return next(split.split(idx, y))
    folds = StratifiedGroupKFold(n_splits=max(2, round(1 / fraction)), shuffle=True, random_state=seed)
    return next(folds.split(idx, y, groups))


class PaperMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(128, 64), lr=1e-3, batch_size=32, max_epochs=300, patience=20,
                 weight_decay=0.0, val_fraction=0.15, random_state=0):
        self.hidden = hidden
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _network(self, n_in):
        from torch import nn
        layers, width = [], n_in
        for units in self.hidden:
            layers += [nn.Linear(width, units), nn.ReLU()]
            width = units
        layers.append(nn.Linear(width, 2))  # two logits; softmax applied in predict_proba
        return nn.Sequential(*layers)

    def fit(self, X, y, groups=None):
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        train, stop = stopping_split(y, groups, self.val_fraction, self.random_state)
        counts = np.bincount(y[train], minlength=2)
        weights = torch.tensor(len(train) / (2 * np.maximum(counts, 1)), dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weights)
        xt, yt = torch.from_numpy(X[train]), torch.from_numpy(y[train])
        xv, yv = torch.from_numpy(X[stop]), torch.from_numpy(y[stop])
        net = self._network(X.shape[1])
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        generator = torch.Generator().manual_seed(self.random_state)
        best, best_state, best_epoch, history = np.inf, None, 0, []
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            for batch in torch.randperm(len(xt), generator=generator).split(self.batch_size):
                optimizer.zero_grad()
                criterion(net(xt[batch]), yt[batch]).backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                loss = criterion(net(xv), yv).item()
            history.append(loss)
            if loss < best - 1e-6:
                best, best_state, best_epoch = loss, copy.deepcopy(net.state_dict()), epoch
            elif epoch - best_epoch >= self.patience:
                break
        if best_state is not None:  # None only if every validation loss was NaN
            net.load_state_dict(best_state)
        self.net_, self.best_epoch_, self.history_ = net.eval(), best_epoch, history
        return self

    def predict_proba(self, X):
        import torch
        with torch.no_grad():
            logits = self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
            return logits.softmax(1).numpy().astype(np.float64)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
