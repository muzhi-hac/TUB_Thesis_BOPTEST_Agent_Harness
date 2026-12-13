"""WP1 candidate base models with one interface: fit(X, y, ...) -> predict(X) -> (n, 3) [P10, P50, P90].

All models get the same input features (features.py). Tree models use them as
they are; linear and neural models get a standard preprocessing: hour of day as
sin/cos and z-scoring with training statistics. This is an encoding of the same
information, not extra information.

Early stopping for the neural models uses an inner validation set taken from
the TRAINING data (last two training days of each cycle), so the real
validation set stays reserved for calibration and threshold tuning.
"""
import numpy as np

QUANTILES = (0.1, 0.5, 0.9)


class _Configurable:
    """Hyperparameters are class attributes; the constructor overrides them per instance."""

    def __init__(self, seed=0, **hp):
        self.seed = seed
        for k, v in hp.items():
            if not hasattr(self, k):
                raise ValueError(f"{type(self).__name__} has no hyperparameter {k!r}")
            setattr(self, k, v)


def _sorted_clipped(P):
    return np.clip(np.sort(P, axis=1), 0, None)


class Preprocessor:
    """hour -> sin/cos, then z-score with training mean/std."""

    def fit(self, X):
        Z = self._encode(X)
        self.mean, self.std = Z.mean(0), Z.std(0) + 1e-9
        return self

    @staticmethod
    def _encode(X):
        X = X.copy()
        if "hour" in X:
            X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
            X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
            X = X.drop(columns="hour")
        return X.to_numpy(dtype=float)

    def transform(self, X):
        return (self._encode(X) - self.mean) / self.std


# ---------------------------------------------------------------- linear QR
class LinearQR(_Configurable):
    name = "linear_qr"
    alpha = 0.0          # L1 penalty

    def fit(self, X, y, **_):
        from sklearn.linear_model import QuantileRegressor
        self.pre = Preprocessor().fit(X)
        Z = self.pre.transform(X)
        self.models = [QuantileRegressor(quantile=q, alpha=self.alpha, solver="highs").fit(Z, y) for q in QUANTILES]
        return self

    def predict(self, X):
        Z = self.pre.transform(X)
        return _sorted_clipped(np.column_stack([m.predict(Z) for m in self.models]))


# ---------------------------------------------------------------- LightGBM
class LightGBMQR(_Configurable):
    name = "lightgbm"
    n_estimators, learning_rate, num_leaves, min_child_samples = 400, 0.05, 31, 20

    def fit(self, X, y, **_):
        import lightgbm as lgb
        params = dict(objective="quantile", n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                      num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
                      random_state=self.seed, deterministic=True, force_row_wise=True,
                      num_threads=4, verbose=-1, subsample=0.8, subsample_freq=1, colsample_bytree=0.9)
        self.models = [lgb.LGBMRegressor(alpha=q, **params).fit(X, y) for q in QUANTILES]
        return self

    def predict(self, X):
        return _sorted_clipped(np.column_stack([m.predict(X) for m in self.models]))


# ---------------------------------------------------------------- neural models
def _pinball_torch(pred, y):
    import torch
    q = torch.tensor(QUANTILES, dtype=pred.dtype).view(1, -1)
    diff = y.view(-1, 1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


class _TorchQR(_Configurable):
    """Shared training loop: Adam, mini-batches, early stopping on inner validation."""
    max_epochs, patience, batch_size, lr, weight_decay = 400, 25, 256, 1e-3, 0.0

    def _build(self, n_features):
        raise NotImplementedError

    def _inputs(self, Z, idx):
        raise NotImplementedError

    def fit(self, X, y, inner_val_mask=None, X_context=None, **_):
        import torch
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        y = np.asarray(y, dtype=np.float32)
        idx_all = np.arange(len(y))
        inner = np.zeros(len(y), bool) if inner_val_mask is None else np.asarray(inner_val_mask)
        tr_idx, va_idx = idx_all[~inner], idx_all[inner]
        self._prepare(X, X_context, tr_idx)
        self.y_scale = float(y[tr_idx].std() + 1e-9)
        self.net = self._build(self.n_features)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        yt = torch.tensor(y / self.y_scale)
        best, best_state, wait = np.inf, None, 0
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.max_epochs):
            self.net.train()
            for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // self.batch_size)):
                opt.zero_grad()
                loss = _pinball_torch(self.net(self._inputs(self.Z_fit, b)), yt[b])
                loss.backward()
                opt.step()
            if len(va_idx) == 0:
                continue
            self.net.eval()
            with torch.no_grad():
                v = float(_pinball_torch(self.net(self._inputs(self.Z_fit, va_idx)), yt[va_idx]))
            if v < best - 1e-5:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.epochs_trained = epoch + 1
        return self

    def predict(self, X, X_context=None):
        import torch
        Z = self._prepare_predict(X, X_context)
        self.net.eval()
        with torch.no_grad():
            P = self.net(self._inputs(Z, np.arange(self._n_pred))).numpy() * self.y_scale
        return _sorted_clipped(P)


class MLPQR(_TorchQR):
    name = "mlp"
    hidden, n_layers = 64, 2

    def _prepare(self, X, X_context, tr_idx):
        self.pre = Preprocessor().fit(X.iloc[tr_idx])
        self.Z_fit = self.pre.transform(X).astype(np.float32)
        self.n_features = self.Z_fit.shape[1]

    def _prepare_predict(self, X, X_context):
        Z = self.pre.transform(X).astype(np.float32)
        self._n_pred = len(Z)
        return Z

    def _inputs(self, Z, idx):
        import torch
        return torch.tensor(Z[idx])

    def _build(self, n):
        import torch.nn as nn
        layers, width = [], n
        for _ in range(self.n_layers):
            layers += [nn.Linear(width, self.hidden), nn.ReLU()]
            width = self.hidden
        return nn.Sequential(*layers, nn.Linear(width, 3))


class LSTMQR(_TorchQR):
    """Reads the last 24 h of the same input features (no load history).

    X_context: a feature table in time order that contains every row of X and
    the 23 rows before each of them (matched by index label), so each sample can
    look back 24 hours. Rows before the target only carry input features, never
    loads, so reaching into buffer or earlier rows is not leakage.
    """
    name = "lstm"
    window, hidden = 24, 32

    def _windows(self, X, X_context):
        Zfull = self.pre.transform(X_context)
        pos = X_context.index.get_indexer(X.index)
        if (pos < self.window - 1).any():
            raise ValueError("X_context must contain 23 rows of history for every sample")
        return np.stack([Zfull[p - self.window + 1: p + 1] for p in pos]).astype(np.float32)

    def _prepare(self, X, X_context, tr_idx):
        self.pre = Preprocessor().fit(X.iloc[tr_idx])
        self.Z_fit = self._windows(X, X_context)
        self.n_features = self.Z_fit.shape[2]

    def _prepare_predict(self, X, X_context):
        Z = self._windows(X, X_context)
        self._n_pred = len(Z)
        return Z

    def _inputs(self, Z, idx):
        import torch
        return torch.tensor(Z[idx])

    def _build(self, n):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(n, self.hidden, batch_first=True)
                s.head = nn.Linear(self.hidden, 3)

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(out[:, -1])
        return Net()


# ---------------------------------------------------------------- reference
class SeasonalNaive:
    """Forecasting-only reference: same hour one week earlier; interval from
    training residual quantiles. Needs load history, so it is not a detector."""
    name = "seasonal_naive"
    lag = 168

    def fit(self, y_full, train_rows):
        y_full = np.asarray(y_full)
        rows = np.asarray(train_rows)
        rows = rows[(rows >= self.lag) & np.isin(rows - self.lag, rows)]
        if not len(rows):
            raise ValueError("SeasonalNaive requires training pairs 168 hours apart")
        res = y_full[rows] - y_full[rows - self.lag]
        self.offsets = np.quantile(res, QUANTILES)
        self.y_full = y_full
        return self

    def predict_rows(self, rows):
        base = self.y_full[np.asarray(rows) - self.lag]
        return _sorted_clipped(base[:, None] + self.offsets[None, :])


MODELS = {"linear_qr": LinearQR, "lightgbm": LightGBMQR, "mlp": MLPQR, "lstm": LSTMQR}
