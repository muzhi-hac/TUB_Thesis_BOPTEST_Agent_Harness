"""Persist local model snapshots without training rows. Only load trusted local bundles."""
import hashlib
import json
from pathlib import Path

import numpy as np
from models import MODELS, Preprocessor


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(directory, model, features, config, realized, forecast, kdg, floor):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(schema=1, family=model.name, seed=model.seed, config=config,
                columns=list(features), realized=realized, forecast=forecast,
                kdg=list(kdg), width_floor=floor)
    weights = path/'weights'
    if model.name in ('lstm', 'mlp'):
        import torch
        torch.save(model.net.state_dict(), weights)
        meta.update(mean=model.pre.mean.tolist(), std=model.pre.std.tolist(),
                    n_features=model.n_features, y_scale=model.y_scale)
    else:
        import joblib
        joblib.dump(model, weights)
    meta['sha256'] = digest(weights)
    (path/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False))


def load_bundle(directory, features):
    path = Path(directory)
    meta = json.loads((path/'manifest.json').read_text())
    weights = path/'weights'
    if meta['schema'] != 1 or list(features) != meta['columns'] or digest(weights) != meta['sha256']:
        raise ValueError("WP1 artifact integrity, schema or column order mismatch")
    if meta['family'] in ('lstm', 'mlp'):
        import torch
        model = MODELS[meta['family']](seed=meta['seed'], **meta['config'])
        model.pre = Preprocessor()
        model.pre.mean, model.pre.std = np.array(meta['mean']), np.array(meta['std'])
        model.y_scale, model.n_features = meta['y_scale'], meta['n_features']
        model.net = model._build(model.n_features)
        model.net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        model.net.eval()
    else:
        import joblib
        model = joblib.load(weights)
    return model, meta
