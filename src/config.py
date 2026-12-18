"""Configuration: YAML files -> one attribute-style object, plus environment setup.

A run is configured by one or more experiment YAMLs (later files override earlier ones), a paths YAML,
and optional ``--set key.sub=value`` overrides. ``setup_env`` must run before any Hugging Face import,
because the HF libraries read their cache locations when they are first imported.
"""
import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / 'configs'


class Cfg(dict):
    """dict with attribute access, recursively (cfg.probe.pca_dim == cfg['probe']['pca_dim'])."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e
    __setattr__ = dict.__setitem__

    @staticmethod
    def wrap(x):
        if isinstance(x, dict):
            return Cfg({k: Cfg.wrap(v) for k, v in x.items()})
        if isinstance(x, list):
            return [Cfg.wrap(v) for v in x]
        return x


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def _set(d, dotted, value):
    keys = dotted.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)          # "100" -> int, "[a, b]" -> list, "true" -> bool


def load_config(files=(), paths_file=None, overrides=()):
    """Merge experiment YAMLs, the paths YAML and dotted overrides; resolve and create output folders."""
    files = list(files) or [CONFIG_DIR / 'default.yaml']
    raw = {}
    for f in files:
        _merge(raw, yaml.safe_load(open(f)) or {})
    paths_file = Path(paths_file) if paths_file else CONFIG_DIR / 'paths.yaml'
    if not paths_file.exists():
        paths_file = CONFIG_DIR / 'paths.example.yaml'
        print(f'[config] {CONFIG_DIR / "paths.yaml"} not found, using {paths_file.name}')
    raw['paths'] = yaml.safe_load(open(paths_file))
    for o in overrides:
        k, v = o.split('=', 1)
        _set(raw, k, v)
    cfg = Cfg.wrap(raw)
    p = cfg.paths
    for k in ('hf_cache', 'data_dir', 'out_dir', 'exp0_dir'):
        p[k] = (REPO / p[k]).resolve() if not Path(p[k]).is_absolute() else Path(p[k])
    out = p.out_dir
    cfg.dirs = Cfg(features=out / 'features', tables=out / 'tables', figures=out / 'figures',
                   qa=out / 'qa', flow=out / 'flow')
    for d in cfg.dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    cfg.spec = {m['name']: m for m in cfg.models}
    return cfg


def setup_env(cfg):
    """Point HF caches at paths.hf_cache, log in with HF_TOKEN from .env if present, and seed everything."""
    root = cfg.paths.hf_cache
    os.environ.update(HF_HUB_CACHE=str(root / 'hub'), HF_DATASETS_CACHE=str(root / 'datasets'),
                      HF_MODULES_CACHE=str(root / 'modules'), HF_XET_CACHE=str(root / 'xet'),
                      HF_ASSETS_CACHE=str(root / 'assets'))
    for sub in ('hub', 'datasets'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / '.env', override=True)
    except ImportError:
        pass
    if os.getenv('HF_TOKEN'):
        from huggingface_hub import login
        login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)
    seed_everything(cfg.seed)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
