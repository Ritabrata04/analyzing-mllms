"""Representation experiments on saved features (no model forward passes; a GPU only speeds up the probes).

* ``run_probes``   decodability of every concept at every stage (pcaw / std / white linear probes, MLP, k-NN),
                   position probes, geometry (effective rank, norms, CKA, k-NN overlap), per-concept AUROC deltas
                   with paired-bootstrap CIs, stage transitions, shortcut baselines, null check (noise floor),
                   v1 width-artefact check, size-stratified object change, 2-D LDA concept space
* ``run_logit_lens``  top-k readability of object names / attribute words on image tokens at each depth
* ``explain``      qualitative per-image summaries (Experiment 7)

Probe predictions are saved per model (``features/<model>/probe_preds_v2.pt``) because the QA-link and flow
analyses reuse them.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from extract import load_features
from probes import (auroc_cols, knn_bal_acc, linear_probe, mlp_probe, pca_whitener, score, whitener,
                    zscore_fit_apply)


def _dev():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


# ----------------------------------------------------------------------------------------------------------------
# Building probe matrices
# ----------------------------------------------------------------------------------------------------------------
def task_matrix(task, Fobj, loc, transform, dev):
    """X for a task, rows aligned with task['y']; pairs are [subject; object]. ok marks rows with extracted features."""
    if task['unit'] == 'obj':
        li = loc[task['rows']]
        ok = li >= 0
        return transform(Fobj[torch.as_tensor(li[ok])].to(dev).float()), ok
    ls, lo = loc[task['s']], loc[task['o']]
    ok = (ls >= 0) & (lo >= 0)
    Xs = transform(Fobj[torch.as_tensor(ls[ok])].to(dev).float())
    Xo = transform(Fobj[torch.as_tensor(lo[ok])].to(dev).float())
    return torch.cat([Xs, Xo], 1), ok


def split_xy(X, task, ok, dev):
    y = torch.as_tensor(task['y'][ok], device=dev)
    sp = task['split'][ok]
    m = {k: torch.as_tensor(sp == k, device=dev) for k in ('train', 'val', 'test')}
    return (X[m['train']], y[m['train']], X[m['val']], y[m['val']], X[m['test']], y[m['test']],
            np.flatnonzero(sp == 'test'))


def concept_deltas(data, preds, task_name, sA, sB, protocol, n_boot=300, min_pos=8):
    """Per-concept one-vs-rest AUROC(sB) - AUROC(sA) on the same test items, paired bootstrap 95% CI and a verdict
    (weakened / strengthened if the CI excludes 0, else preserved)."""
    PA, y, _ = preds[(task_name, sA, protocol)]
    PB, yB, _ = preds[(task_name, sB, protocol)]
    assert torch.equal(y, yB)
    K = PA.shape[1]
    Y = F.one_hot(y, K).float()
    aA, aB = auroc_cols(PA, Y, min_pos), auroc_cols(PB, Y, min_pos)
    g = torch.Generator().manual_seed(0)
    boots = []
    for _ in range(n_boot):
        idx = torch.randint(len(y), (len(y),), generator=g)
        boots.append(auroc_cols(PB[idx], Y[idx], 2) - auroc_cols(PA[idx], Y[idx], 2))
    boots = torch.stack(boots).numpy()
    lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)
    t = data.task_info(task_name)
    df = pd.DataFrame({'task': task_name, 'ctype': t['ctype'], 'concept': t['classes'], 'n_test_pos': Y.sum(0).int().numpy(),
                       'auc_A': aA.numpy(), 'auc_B': aB.numpy(), 'delta': (aB - aA).numpy(), 'lo': lo, 'hi': hi,
                       'protocol': protocol})
    if K == 2:   # binary tasks: one row for the task instead of two mirrored classes
        df = df.iloc[[1]].assign(concept=f'{task_name}: ' + '/'.join(t['classes']))
    df['verdict'] = np.where(df.hi < 0, 'weakened', np.where(df.lo > 0, 'strengthened', 'preserved'))
    return df.dropna(subset=['delta'])


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------
def geometry(D, dev, n=6000, k=10):
    """Per stage on random token cells: effective rank (exp spectral entropy), top-1 variance share, mean token norm,
    anisotropy (mean cosine), plus linear CKA and 10-NN overlap against the first and the previous stage."""
    stages = [s for s in D['stages'] if s in D['geom']]
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(D['geom_meta']), generator=g)[:n]
    Xs = {s: D['geom'][s][idx].to(dev).float() for s in stages}
    rows, nbrs = [], {}
    for s, X in Xs.items():
        sv = torch.linalg.svdvals(X - X.mean(0))
        p = sv ** 2 / (sv ** 2).sum()
        Xn = F.normalize(X, dim=-1)
        pi = torch.randperm(len(X), generator=g)[:2000]
        nbrs[s] = (Xn[:3000] @ Xn[:3000].T).fill_diagonal_(-2).topk(k, dim=1).indices
        rows.append({'stage': s, 'dim': X.shape[1], 'eff_rank': torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item(),
                     'top1_var_share': p[0].item(), 'token_norm': X.norm(dim=1).mean().item(),
                     'anisotropy': (Xn[pi[:1000]] @ Xn[pi[1000:]].T).mean().item()})
    geo = pd.DataFrame(rows)

    def cka(A, B):
        A, B = A - A.mean(0), B - B.mean(0)
        return ((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm())).item()
    C = pd.DataFrame([[cka(Xs[a], Xs[b]) for b in stages] for a in stages], index=stages, columns=stages)
    knn = lambda a, b: np.mean([len(set(x.tolist()) & set(y.tolist())) / k for x, y in zip(nbrs[a], nbrs[b])])
    geo['cka_vs_first'] = [C.loc[stages[0], s] for s in stages]
    geo['cka_vs_prev'] = [1.0] + [C.loc[stages[i - 1], stages[i]] for i in range(1, len(stages))]
    geo['knn_overlap_vs_first'] = [knn(stages[0], s) for s in stages]
    geo['knn_overlap_vs_prev'] = [1.0] + [knn(stages[i - 1], stages[i]) for i in range(1, len(stages))]
    return geo


# ----------------------------------------------------------------------------------------------------------------
# Probing one model
# ----------------------------------------------------------------------------------------------------------------
def probe_model(cfg, data, name):
    """All probes for one model. Returns (results df, predictions dict, geometry df, meta, 2-D LDA projections).
    preds[(task, stage, protocol)] = (test probabilities, test labels, objdf rows or geom indices of test items)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    pc, dev = cfg.probe, _dev()
    D = load_features(cfg, data, name)
    loc, objdf = D['loc'], data.objdf
    res, preds, proj2d = [], {}, {}
    tr_li = loc[objdf.row.values[(objdf.split == 'train').values]]
    tr_li = tr_li[tr_li >= 0]
    ot = data.tasks['object']
    top6 = pd.Series(ot['y'][ot['split'] == 'train']).value_counts().index[:6].tolist()
    lp = lambda *a, lams=pc.lambdas: linear_probe(*a, lams=lams, iters=pc.lbfgs_iters)
    for s in D['stages']:
        Fs = D['obj'][s]
        Xtrain = Fs[torch.as_tensor(tr_li)].to(dev).float()
        pmu, PP = pca_whitener(Xtrain, k=pc.pca_dim)
        TF = {'pcaw': lambda Z, m=pmu, P=PP: (Z - m) @ P, 'std': lambda Z: Z}
        if 'white' in pc.protocols:
            wmu, WW = whitener(Xtrain, pc.whiten_shrink)
            TF['white'] = lambda Z, m=wmu, W=WW: (Z - m) @ W
        print(f'{name}/{s}: dim {Fs.shape[1]} -> PCA {PP.shape[1]}', flush=True)
        for tn in data.probe_tasks():
            t = data.tasks[tn]
            K = len(t['classes'])
            for proto in pc.protocols:
                X, ok = task_matrix(t, Fs, loc, TF[proto], dev)
                Xtr, ytr, Xva, yva, Xte, yte, te_idx = split_xy(X, t, ok, dev)
                if proto == 'std':
                    Xtr, Xva, Xte = zscore_fit_apply(Xtr, Xva, Xte)
                P, lam = lp(Xtr, ytr, Xva, yva, Xte, K)
                te_rows = (t['rows'] if t['unit'] == 'obj' else t['s'])[ok][te_idx]
                preds[(tn, s, proto)] = (P.cpu(), yte.cpu(), te_rows)
                base = {'model': name, 'stage': s, 'task': tn, 'ctype': t['ctype'], 'dim': X.shape[1],
                        'n_train': len(ytr), 'n_test': len(yte)}
                res.append({**base, 'probe': f'linear-{proto}', 'lam': lam, **score(P, yte, K, pc.min_pos_test)})
                if proto != 'pcaw':
                    continue
                if pc.run_mlp and tn in pc.mlp_tasks:
                    Ztr, Zva, Zte = zscore_fit_apply(Xtr, Xva, Xte)
                    Pm = mlp_probe(Ztr, ytr, Zva, yva, Zte, K)
                    preds[(tn, s, 'mlp')] = (Pm.cpu(), yte.cpu(), te_rows)
                    res.append({**base, 'probe': 'mlp-pcaw', **score(Pm, yte, K, pc.min_pos_test)})
                if t['unit'] == 'obj':
                    res.append({**base, 'probe': 'knn-pcaw', 'bal_acc': knn_bal_acc(Xte, yte, K), 'macro_auroc': np.nan})
                if tn == 'object':        # 2-D LDA view of the six most frequent classes
                    ytr_np, yte_np = ytr.cpu().numpy(), yte.cpu().numpy()
                    mtr, mte = np.isin(ytr_np, top6), np.isin(yte_np, top6)
                    lda = LinearDiscriminantAnalysis(n_components=2).fit(Xtr.cpu().numpy()[mtr], ytr_np[mtr])
                    proj2d[s] = (lda.transform(Xte.cpu().numpy()[mte]), yte_np[mte],
                                 lda.score(Xte.cpu().numpy()[mte], yte_np[mte]))
        if s in D['geom']:           # position probes on random token cells (quarter of the grid row / column)
            G, gm = D['geom'][s].to(dev).float(), D['geom_meta']
            sp = np.array([data.split[data.sel[i]] for i in gm[:, 0]])
            gmu, gP = pca_whitener(G[torch.as_tensor(sp == 'train')], k=pc.pca_dim)
            Gw = (G - gmu) @ gP
            grid = cfg.image.grid
            for tn, y_np in (('hpos', gm[:, 2] * 4 // grid), ('vpos', gm[:, 1] * 4 // grid)):
                y = torch.as_tensor(y_np, device=dev)
                m = {k: torch.as_tensor(sp == k, device=dev) for k in ('train', 'val', 'test')}
                P, lam = lp(Gw[m['train']], y[m['train']], Gw[m['val']], y[m['val']], Gw[m['test']], 4)
                preds[(tn, s, 'pcaw')] = (P.cpu(), y[m['test']].cpu(), np.flatnonzero(sp == 'test'))
                res.append({'model': name, 'stage': s, 'task': tn, 'ctype': 'position', 'probe': 'linear-pcaw', 'lam': lam,
                            'dim': Gw.shape[1], 'n_train': int(m['train'].sum()), 'n_test': int(m['test'].sum()),
                            **score(P, y[m['test']], 4, pc.min_pos_test)})
        if dev == 'cuda':
            torch.cuda.empty_cache()
    return pd.DataFrame(res), preds, geometry(D, dev), D['meta'], proj2d


def baselines(cfg, data):
    """Model-free shortcut controls: box geometry alone, and object names alone (for attributes / relations)."""
    dev, res = _dev(), []
    for tn in data.probe_tasks():
        t = data.tasks[tn]
        K, ok = len(t['classes']), np.ones(len(t['y']), bool)
        feats = {'box': data.box_feats(t['rows']) if t['unit'] == 'obj' else data.pair_box_feats(t['s'], t['o'])}
        if tn != 'object':
            feats['names'] = (data.name_onehot(t['rows']) if t['unit'] == 'obj'
                              else np.concatenate([data.name_onehot(t['s']), data.name_onehot(t['o'])], 1))
        for bn, Xn in feats.items():
            X = torch.as_tensor(Xn, dtype=torch.float32, device=dev)
            Xtr, ytr, Xva, yva, Xte, yte, _ = split_xy(X, t, ok, dev)
            Xtr, Xva, Xte = zscore_fit_apply(Xtr, Xva, Xte)
            P, _ = linear_probe(Xtr, ytr, Xva, yva, Xte, K, lams=cfg.probe.lambdas, iters=cfg.probe.lbfgs_iters)
            res.append({'model': 'baseline', 'stage': bn, 'task': tn, 'ctype': t['ctype'], 'probe': 'linear-std',
                        **score(P, yte, K, cfg.probe.min_pos_test)})
    return pd.DataFrame(res)


def load_preds(cfg, name):
    return torch.load(cfg.dirs.features / name / 'probe_preds_v2.pt', weights_only=False)


def load_meta(cfg, name):
    return json.load(open(cfg.dirs.features / name / 'meta.json'))


# ----------------------------------------------------------------------------------------------------------------
# Stage: probe
# ----------------------------------------------------------------------------------------------------------------
def run_probes(cfg, data, names):
    """Probe every model with features, then write all representation tables."""
    TAB, pc, llm = cfg.dirs.tables, cfg.probe, list(cfg.extract.llm_probe_fracs)
    baselines(cfg, data).to_csv(TAB / 'probe_baselines.csv', index=False)
    RES, GEO, DELTA, TRANS, PREDS, META, LDA = [], [], [], [], {}, {}, []
    for name in names:
        if not (cfg.dirs.features / name / 'meta.json').exists():
            print('no features for', name)
            continue
        res, preds, geo, meta, proj2d = probe_model(cfg, data, name)
        torch.save(preds, cfg.dirs.features / name / 'probe_preds_v2.pt')
        np.savez(cfg.dirs.features / name / 'lda2d.npz',
                 **{f'{s}_{k}': v for s, (Z, y, acc) in proj2d.items() for k, v in (('Z', Z), ('y', y), ('acc', acc))})
        PREDS[name], META[name] = preds, meta
        RES.append(res)
        GEO.append(geo.assign(model=name))
        LDA += [{'model': name, 'stage': s, 'lda6_acc': v[2]} for s, v in proj2d.items()]
        st = meta['stages']
        pairs = [('FIRST', 'proj'), ('proj', 'llm50')] + ([('vision', 'pool'), ('pool', 'proj')]
                                                          if meta['family'] == 'Gemma' else [])
        for tn in data.probe_tasks() + ['hpos', 'vpos']:
            first = next((x for x in st if (tn, x, pc.main_protocol) in preds), None)
            for a, b in pairs:
                a = first if a == 'FIRST' else a
                for proto in [p for p in pc.protocols if p != 'white']:
                    if a and (tn, a, proto) in preds and (tn, b, proto) in preds:
                        DELTA.append(concept_deltas(data, preds, tn, a, b, proto, pc.n_boot, pc.min_pos_test)
                                     .assign(model=name, transition=f'{a}->{b}'))
        for metric in ('macro_auroc', 'bal_acc'):
            for probe in ('linear-pcaw', 'linear-std', 'mlp-pcaw'):
                r = res[res.probe == probe].pivot_table(index='task', columns='stage', values=metric)
                r = r[[c for c in st + llm if c in r.columns]]
                for i in range(1, r.shape[1]):
                    TRANS.append(pd.DataFrame({'model': name, 'task': r.index, 'probe': probe, 'metric': metric,
                                               'transition': f'{r.columns[i - 1]}->{r.columns[i]}',
                                               'delta': (r.iloc[:, i] - r.iloc[:, i - 1]).values}))
        print(name, 'probed', flush=True)
    RES, GEO = pd.concat(RES, ignore_index=True), pd.concat(GEO, ignore_index=True)
    DELTA, TRANS = pd.concat(DELTA, ignore_index=True), pd.concat(TRANS, ignore_index=True)
    for df, n in ((RES, 'probe_all'), (GEO, 'geometry_all'), (DELTA, 'concept_deltas'), (TRANS, 'stage_transitions'),
                  (pd.DataFrame(LDA), 'concept_space_lda6')):
        df.to_csv(TAB / f'{n}.csv', index=False)
    for name in META:
        table1(RES, META[name], llm).to_csv(TAB / f'table1_{name}.csv')
        GEO[GEO.model == name].to_csv(TAB / f'geometry_{name}.csv', index=False)
    null_check(RES, META).to_csv(TAB / 'null_check.csv', index=False)
    f_v1 = TAB / 'probe_all_v1_whitened.csv'
    art = width_artifact_check(RES, META, pd.read_csv(f_v1) if f_v1.exists() else None)
    if art is not None:
        art.to_csv(TAB / 'v1_dimension_artifact_check.csv', index=False)
    d = DELTA[(DELTA.protocol == pc.main_protocol) & DELTA.transition.str.endswith('->proj')
              & ~DELTA.transition.str.startswith('pool')]
    top = pd.concat([g.nlargest(5, 'delta') for _, g in d.groupby('model')]
                    + [g.nsmallest(5, 'delta') for _, g in d.groupby('model')])
    top.sort_values(['model', 'delta']).to_csv(TAB / 'table3_most_changed_concepts.csv', index=False)
    size_stratified(cfg, data, PREDS, META).to_csv(TAB / 'object_size_stratified.csv', index=False)
    return RES


def table1(RES, meta, llm, probe='linear-pcaw', metric='macro_auroc'):
    """task x stage table for one model."""
    r = RES[(RES.model == meta['name']) & (RES.probe == probe)]
    st = [s for s in meta['stages'] + llm if s in r.stage.unique()]
    return r.pivot_table(index='task', columns='stage', values=metric)[st].round(3)


def null_check(RES, META):
    """Noise floor: Qwen norm->lin1 is a square full-rank map and Gemma norm->proj an injective one, so neither can
    change what is decodable. Their largest |delta| is the floor below which later deltas are reported as n.s."""
    rows = []
    for name, meta in META.items():
        pairs = {'Qwen': [('norm', 'lin1')], 'Gemma': [('norm', 'proj')]}.get(meta['family'], [])
        for a, b in pairs:
            for probe in ('linear-pcaw', 'linear-std', 'mlp-pcaw'):
                r = RES[(RES.model == name) & (RES.probe == probe)].pivot_table(index='task', columns='stage',
                                                                                values='bal_acc')
                if a in r and b in r:
                    rows.append({'model': name, 'transition': f'{a}->{b}', 'probe': probe,
                                 'max_abs_delta_bal_acc': (r[b] - r[a]).abs().max(), 'mean_delta': (r[b] - r[a]).mean()})
    return pd.DataFrame(rows)


def width_artifact_check(RES, META, V1=None):
    """Delta across layers that change width, for the v1 full-width whitened probe vs capacity-matched probes.
    Needs 'white' in probe.protocols, or V1 = an earlier probe_all_v1_whitened.csv with 'linear-white' rows."""
    if (RES.probe == 'linear-white').any():
        V1 = RES
    if V1 is None:
        return None
    rows = []
    trans = {'Qwen': ('act', 'proj'), 'InternVL': ('norm', 'lin1'), 'Gemma': ('norm', 'proj')}
    for name, meta in META.items():
        a, b = trans[meta['family']]
        for tn in ('object', 'color', 'hrel'):
            def d(df, probe):
                r = df[(df.model == name) & (df.task == tn) & (df.probe == probe)].set_index('stage').bal_acc
                return r.get(b, np.nan) - r.get(a, np.nan)
            rows.append({'model': name, 'transition': f'{a}->{b}', 'task': tn, 'v1_whitened': d(V1, 'linear-white'),
                         'v2_pcaw': d(RES, 'linear-pcaw'), 'std': d(RES, 'linear-std'), 'mlp': d(RES, 'mlp-pcaw')})
    return pd.DataFrame(rows)


def size_stratified(cfg, data, PREDS, META):
    """Object accuracy change across a transition, split by object area in tokens (< 1, 1-4, 4 tokens-5%, > 5%)."""
    G, rows = cfg.image.grid, []
    lg = lambda p: torch.log(p.clamp(1e-6, 1 - 1e-6) / (1 - p.clamp(1e-6, 1 - 1e-6)))
    for name, meta in META.items():
        trans = [(meta['stages'][0], 'proj')] + ([('vision', 'pool')] if meta['family'] == 'Gemma' else [])
        for a, b in trans:
            for proto in ('pcaw', 'std'):
                if ('object', a, proto) not in PREDS[name] or ('object', b, proto) not in PREDS[name]:
                    continue
                PA, y, te = PREDS[name][('object', a, proto)]
                PB = PREDS[name][('object', b, proto)][0]
                i = torch.arange(len(y))
                dlog = (lg(PB[i, y]) - lg(PA[i, y])).numpy()
                acc_a, acc_b = (PA.argmax(1) == y).numpy(), (PB.argmax(1) == y).numpy()
                bins = pd.cut(data.objdf.area.values[te], [0, 1 / G ** 2, 4 / G ** 2, 0.05, 1.0],
                              labels=['<1 token', '1-4 tokens', '4 tok-5%', '>5%'])
                for bb in bins.categories:
                    m = np.asarray(bins == bb)
                    if m.sum():
                        rows.append({'model': name, 'transition': f'{a}->{b}', 'protocol': proto, 'size_bin': bb,
                                     'n': int(m.sum()), 'acc_A': acc_a[m].mean(), 'acc_B': acc_b[m].mean(),
                                     'delta_acc': acc_b[m].mean() - acc_a[m].mean(), 'mean_dlogodds_true': dlog[m].mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Stage: lens
# ----------------------------------------------------------------------------------------------------------------
def run_logit_lens(cfg, data, names):
    """Aggregate the saved lens ranks: median rank, top-1 and top-10 hit rate per word type and depth.
    Depth 0 is the projector output (= LLM input); word types are object name, attribute and a wrong-name control."""
    rows = []
    for name in names:
        D = load_features(cfg, data, name)
        L = D['meta']['n_layers']
        depth = [0.0] + [(i + 1) / L for i in D['meta']['lens_idx']]
        R = pd.DataFrame(D['lens_rank'], columns=['row', 'k', 'kind', 'word', 'rank'])
        R['depth'] = np.array(depth)[R.k.values]
        R['word_type'] = R.kind.map({0: 'object name', 1: 'attribute', 2: 'control (wrong name)'})
        agg = R.groupby(['word_type', 'k', 'depth'])['rank'].agg(
            median_rank='median', hit1=lambda r: (r == 0).mean(), hit10=lambda r: (r < 10).mean(), n='size').reset_index()
        rows.append(agg.assign(model=name))
    LENS = pd.concat(rows, ignore_index=True)
    LENS.to_csv(cfg.dirs.tables / 'logit_lens.csv', index=False)
    return LENS


# ----------------------------------------------------------------------------------------------------------------
# Stage: explain (qualitative)
# ----------------------------------------------------------------------------------------------------------------
def explain(cfg, data, name, n_images=4, thr=0.5, min_change=1.0):
    """For a few test images: concepts the probe finds before / after the projector, those that became less / more
    accessible (|delta log-odds| > min_change), and the logit-lens top-5 tokens per object region. Saves the image
    with boxes as fig8_explain_<model>_<image>.png and returns the text."""
    import math
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    from plots import savefig
    meta, preds = load_meta(cfg, name), load_preds(cfg, name)
    st0, main = meta['stages'][0], cfg.probe.main_protocol
    tok = AutoTokenizer.from_pretrained(cfg.spec[name]['model_id'], cache_dir=str(cfg.paths.hf_cache / 'hub'),
                                        trust_remote_code=True)
    D = load_features(cfg, data, name)
    lrow = {int(r): i for i, r in enumerate(D['lens_rows'])}
    mid_k = 1 + len(meta['lens_idx']) // 2
    probs = {}
    for task in ['object'] + (['color'] if 'color' in data.attr_vocab else []):
        for s in (st0, 'proj'):
            P, y, te = preds[(task, s, main)]
            for k, r in enumerate(te):
                probs[(task, s, int(r))] = (P[k], int(y[k]))
    lo = lambda p: math.log(max(p, 1e-6) / max(1 - p, 1e-6))
    test_imgs = [ii for ii in range(len(data.sel)) if data.split[data.sel[ii]] == 'test']
    cands = sorted(test_imgs, key=lambda ii: -sum(('object', 'proj', int(r)) in probs
                                                  for r in data.img_rows.get(ii, [])))[:n_images]
    out = []
    for ii in cands:
        before, after, less, more, lens_txt = set(), set(), set(), set(), []
        for r in data.img_rows[ii]:
            for task, classes in (('object', data.obj_vocab), ('color', data.attr_vocab.get('color', []))):
                if (task, 'proj', int(r)) not in probs:
                    continue
                (pa, y), (pb, _) = probs[(task, st0, int(r))], probs[(task, 'proj', int(r))]
                lbl = classes[y] + ('' if task == 'object' else f' ({data.objdf.name.values[r]})')
                if pa[y] > thr:
                    before.add(lbl)
                if pb[y] > thr:
                    after.add(lbl)
                ch = lo(float(pb[y])) - lo(float(pa[y]))
                if ch < -min_change:
                    less.add(lbl)
                if ch > min_change:
                    more.add(lbl)
            if int(r) in lrow and data.objdf.name.values[r] in data.obj_vocab:
                top = D['lens_top'][lrow[int(r)]]
                dec = lambda k: [tok.decode([int(t)]).strip() for t in top[k]]
                lens_txt.append(f'  {data.objdf.name.values[r]:>12s} | LLM input: {dec(0)} | mid-LLM: {dec(mid_k)}')
        S = cfg.image.side
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(data.val_image(data.sel[ii], S))
        for r in data.img_rows[ii]:
            if data.objdf.name.values[r] in data.obj_vocab:
                x, y_, w, h = data.box[r] * S
                ax.add_patch(plt.Rectangle((x, y_), w, h, fill=False, lw=1, color='yellow'))
                ax.text(x, y_, data.objdf.name.values[r], color='yellow', fontsize=6)
        ax.axis('off')
        savefig(fig, cfg.dirs.figures / f'fig8_explain_{name}_{data.sel[ii]}')
        plt.close(fig)
        out.append('\n'.join([f'{name} | image {data.sel[ii]}  (stage {st0} -> proj, probe threshold {thr})',
                              '  Before projection : ' + (', '.join(sorted(before)) or '-'),
                              '  After projection  : ' + (', '.join(sorted(after)) or '-'),
                              '  Less accessible   : ' + (', '.join(sorted(less)) or '-'),
                              '  More accessible   : ' + (', '.join(sorted(more)) or '-'),
                              '  Logit lens (top-5 tokens of each object region):'] + lens_txt[:8]))
    return '\n\n'.join(out)


# ----------------------------------------------------------------------------------------------------------------
# Stage: summary
# ----------------------------------------------------------------------------------------------------------------
def summary_table(tables_dir):
    """One row per model: balanced-accuracy deltas (PCA probe) first stage -> proj and proj -> llm50 for object,
    colour, hrel, srel and hpos (plus Gemma vision -> pool), marked '(n.s.)' when within the null-check noise floor,
    and clean / no-vision first-token accuracy per flow question type."""
    from pathlib import Path
    T = Path(tables_dir)
    RES = pd.read_csv(T / 'probe_all.csv')
    fam = lambda n: 'Qwen' if n.startswith('Qwen') else 'InternVL' if n.startswith('InternVL') else 'Gemma'
    NULL = null_check(RES, {n: {'family': fam(n)} for n in RES.model.unique()})
    floor = NULL.max_abs_delta_bal_acc.max() if len(NULL) else 0.02
    order = ['vision', 'pool', 'norm', 'lin1', 'act', 'proj', 'llm25', 'llm50']
    CUT = pd.read_csv(T / 'vision_cutoff.csv') if (T / 'vision_cutoff.csv').exists() else None
    tag = lambda dv: f'{dv:+.3f}' + ('' if abs(dv) > floor else ' (n.s.)')
    rows = []
    for name, r in RES[RES.probe == 'linear-pcaw'].groupby('model', sort=False):
        t1 = r.pivot_table(index='task', columns='stage', values='bal_acc').round(3)
        st = [s for s in order if s in t1.columns]
        row = {'model': name}
        for tn in ['object', 'color', 'hrel', 'srel', 'hpos']:
            if tn not in t1.index:
                continue
            first = next(s for s in st if not np.isnan(t1.loc[tn, s]))
            row[f'{tn} {first}->proj'] = tag(t1.loc[tn, 'proj'] - t1.loc[tn, first])
            row[f'{tn} proj->llm50'] = tag(t1.loc[tn, 'llm50'] - t1.loc[tn, 'proj'])
            if 'pool' in st:
                v = t1.loc[tn, 'pool'] - t1.loc[tn, 'vision']
                row[f'{tn} vision->pool'] = '' if np.isnan(v) else tag(v)
        if CUT is not None:
            for qt, g in CUT[CUT.model == name].groupby('qtype'):
                row[f'{qt}: acc clean / no-vision'] = f'{g.acc_clean.iloc[0]:.2f} / {g.acc_novision.iloc[0]:.2f}'
        rows.append(row)
    return pd.DataFrame(rows).set_index('model'), floor
