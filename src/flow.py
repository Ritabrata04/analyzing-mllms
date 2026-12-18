"""Following one question from pixels to answer (information flow inside the LLM).

``run_flow`` gives every flow question (colour / name / position, on probe-test images) 14 prefill passes with the
Experiment-0 DIRECT prompt and no generation, scoring the gold answer's first token:

    clean (records the answer-position state at every layer and image / text states for the modality gap)
    no vision                       all image tokens mean-filled at the LLM input
    vision cut-off x 10             all image positions mean-filled after layer round(f * (L - 1)), f in cut_fracs
    target-region ablation          the queried object's token cells mean-filled at the LLM input
    random-region ablation          an equal-size random set of cells (control)

``analyze_flow`` turns the saved runs into tables: answer emergence (logit lens at the answer position), layer-by-
layer examples, vision cut-off and transfer depth, region ablation, the failure funnel, linear vs logit-lens readout
of the answer, the modality gap, and alignment of concept directions with the LLM's word vectors.
Scoring is first-token only: multi-token answers count as correct when their first token is the top-1 prediction.
"""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import ATTR_SYN, DIRECT, flow_question_set
from extract import load_features
from probes import bal_acc, cv_probe_by_layer, linear_probe, pca_whitener

QTYPES = ['color', 'name', 'position']
STAGE_ORDER = ['vision probe', 'projector probe', 'LLM image-token probe', 'answer in top-10 (any layer)', 'final answer']


class NonFiniteFlowState(ValueError):
    pass


def _check_finite(name, field, x, qids, layer=None):
    for start in range(0, len(x), 16):            # bounded scratch memory for large caches
        finite = torch.isfinite(x[start:start + 16]).all(dim=-1)
        if not finite.all():
            row, col = (~finite).nonzero()[0].tolist()
            raise NonFiniteFlowState(f'{name}: non-finite {field}, question_id={qids[start + row]}, '
                                     f'layer={col if layer is None else layer}, dtype={x.dtype}')


def read_traj(name, path):
    """Load a saved trajectory file and verify that every stored state is finite."""
    T = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    _check_finite(name, 'states', T['states'], T['qids'])
    for field in ('gap_img', 'gap_txt'):
        for i, x in T[field].items():
            _check_finite(name, field, x, T['gap_qids'], i)
    return T


# ----------------------------------------------------------------------------------------------------------------
# GPU run
# ----------------------------------------------------------------------------------------------------------------
def _flow_chunk(cfg, data, w, rows):
    from models import attach_tracer, gold_ids
    T, dev, S = attach_tracer(w), w.device, cfg.image.side
    imgs = [data.val_image(r.image_id, S) for r in rows]
    prompts = [DIRECT.format(question=r.question) for r in rows]
    gids = [gold_ids(w.tok, r.gold) for r in rows]
    L = w.n_layers
    cuts = sorted(set(int(round(f * (L - 1))) for f in cfg.flow.cut_fracs))
    conds = ([('clean', dict(capture=True)), ('novision', dict(cells='all'))] + [(f'cut{c}', dict(cut=c)) for c in cuts]
             + [('region_target', dict(cells=[r.target_cells for r in rows])),
                ('region_random', dict(cells=[r.random_cells for r in rows]))])
    out, qids = {}, [r.question_id for r in rows]
    T.active = True
    try:
        for cname, kw in conds:
            T.reset(**kw)
            w.run_prompts(imgs, prompts)
            if T.logits is None:
                raise RuntimeError(f'{w.name}: no logits captured for {cname}')
            out[cname] = T.logits.clone()
            if cname == 'clean':
                if len(T.last) != L:
                    raise RuntimeError(f'{w.name}: captured {len(T.last)}/{L} layers')
                last = torch.stack([T.last[i] for i in range(L)], 1)                  # (B, L, d)
                _check_finite(w.name, 'states', last, qids)
                keep = [b for b, r in enumerate(rows) if r.qtype == cfg.flow.gap_qtype]
                gap_qids = [qids[b] for b in keep]
                gap = {i: (img[keep], txt[keep]) for i, (img, txt) in T.gap.items()}
                for i, (img, txt) in gap.items():
                    _check_finite(w.name, 'gap_img', img, gap_qids, i)
                    _check_finite(w.name, 'gap_txt', txt, gap_qids, i)
    finally:
        T.active = False
        T.reset()
    recs, traj, dt = [], [], w.lm_head.weight.dtype
    for b, r in enumerate(rows):
        g = torch.tensor(gids[b], device=dev)
        rec = dict(question_id=r.question_id, qtype=r.qtype, n_cells=r.n_cells, n_gold_ids=len(gids[b]))
        for cname, lg in out.items():
            l = lg[b].to(dev)
            rec[f'p_{cname}'] = torch.softmax(l, -1)[g].sum().item()
            rec[f'top1_{cname}'] = int(int(l.argmax()) in gids[b])
            rec[f'rank_{cname}'] = int((l > l[g].max()).sum())
        rec['pred_token'] = w.tok.decode([int(out['clean'][b].argmax())])
        Lb = w.lm_head(w.final_norm(last[b].to(dev, dt))).float()                    # logit lens, all layers
        traj.append(dict(p=torch.softmax(Lb, -1)[:, g].sum(1).cpu(), rank=(Lb > Lb[:, g].max(1, keepdim=True).values).sum(1).cpu(),
                         top3=Lb.topk(3, -1).indices.int().cpu()))
        recs.append(rec)
    return recs, traj, last.cpu(), gap, gap_qids, cuts


def run_flow(cfg, data, names):
    """Resumable per model: writes flow/<model>_records.csv and flow/<model>_traj.pt (validated on reuse)."""
    from models import attach_tracer, gpu_batches, in_out_embeddings, lens_vocab, model_replicas
    FQ = flow_question_set(cfg, data)
    data.val_image.ids()                      # load the image index once, before the GPU worker threads
    print(FQ.qtype.value_counts().to_dict(), '| median target size (tokens):', FQ.groupby('qtype').n_cells.median().to_dict())
    for name in names:
        if not (cfg.dirs.features / name / 'meta.json').exists():
            continue
        f_rec, f_tr = cfg.dirs.flow / f'{name}_records.csv', cfg.dirs.flow / f'{name}_traj.pt'
        if f_rec.exists() and f_tr.exists():
            try:
                read_traj(name, f_tr)
                print(name, 'flow done (validated)')
                continue
            except NonFiniteFlowState as exc:
                print(f'{exc}; regenerating')
        with model_replicas(cfg.spec[name], cfg) as replicas:
            for w in replicas:
                attach_tracer(w)
            w0 = replicas[0]
            E, U = in_out_embeddings(w0)
            ids = lens_vocab(w0.tok, data.lens_words)
            emb = {'words': list(ids), 'E': E[list(ids.values())].float().cpu(), 'U': U[list(ids.values())].float().cpu()}
            R, P, RK, TOP, S, GQ, GI, GT, cuts = [], [], [], [], [], [], defaultdict(list), defaultdict(list), None
            work = lambda w, rows: _flow_chunk(cfg, data, w, rows)
            for _, _, _, res in gpu_batches(replicas, list(FQ.itertuples()), cfg.flow.batch_size, work, f'{name} flow'):
                recs, traj, last, gap, gq, cuts = res
                R += recs
                P += [t['p'] for t in traj]
                RK += [t['rank'] for t in traj]
                TOP += [t['top3'] for t in traj]
                S.append(last)
                GQ += gq
                for i, (a, b) in gap.items():
                    GI[i].append(a)
                    GT[i].append(b)
            torch.save({'p': torch.stack(P), 'rank': torch.stack(RK), 'top3': torch.stack(TOP), 'states': torch.cat(S),
                        'gap_img': {i: torch.cat(v) for i, v in GI.items()}, 'gap_txt': {i: torch.cat(v) for i, v in GT.items()},
                        'gap_qids': GQ, 'emb': emb, 'n_layers': w0.n_layers, 'cuts': cuts,
                        'qids': [r['question_id'] for r in R]}, f_tr.with_suffix('.pt.tmp'))
            pd.DataFrame(R).to_csv(f_rec.with_suffix('.csv.tmp'), index=False)
            f_rec.with_suffix('.csv.tmp').replace(f_rec)
            f_tr.with_suffix('.pt.tmp').replace(f_tr)
        print(name, 'flow saved', flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------------------------------------------
def load_flow(cfg, names):
    FQ = pd.read_pickle(cfg.dirs.flow / 'flow_questions.pkl')
    FLOW = {}
    for name in names:
        f_rec, f_tr = cfg.dirs.flow / f'{name}_records.csv', cfg.dirs.flow / f'{name}_traj.pt'
        if f_rec.exists() and f_tr.exists():
            R = pd.read_csv(f_rec, dtype={'question_id': str})
            T = read_traj(name, f_tr)
            assert list(R.question_id) == list(T['qids'])
            FLOW[name] = (R.merge(FQ[['question_id', 'target_rows', 'gold', 'question', 'image_id']], on='question_id',
                                  how='left'), T)
    return FLOW


def answer_emergence(FLOW):
    """Per question: depth at which the gold answer first enters the lens top-10, and whether it stays
    ('emerged and kept'), leaves again ('emerged then lost') or never appears. Also mean curves for plotting."""
    rows, curves = [], []
    for name, (R, T) in FLOW.items():
        x = (np.arange(T['n_layers']) + 1) / T['n_layers']
        for qt in QTYPES:
            m = (R.qtype == qt).to_numpy(dtype=bool, copy=True)
            if not m.any():
                continue
            corr = R.top1_clean.values[m] == 1
            P, RK = T['p'][torch.as_tensor(m)].numpy(), T['rank'][torch.as_tensor(m)].numpy()
            for ok in (True, False):
                if (corr == ok).any():
                    curves.append(pd.DataFrame({'model': name, 'qtype': qt, 'correct': ok, 'depth': x,
                                                'p_gold': P[corr == ok].mean(0), 'top10': (RK[corr == ok] < 10).mean(0)}))
            first = np.where((RK < 10).any(1), (RK < 10).argmax(1), -1)
            for k, ok in enumerate(corr):
                seen = first[k] >= 0
                rows.append({'model': name, 'qtype': qt, 'correct': ok,
                             'emerge_depth': (first[k] + 1) / T['n_layers'] if seen else np.nan,
                             'pattern': 'never in top-10' if not seen else
                             ('emerged then lost' if RK[k, -1] >= 10 else 'emerged and kept')})
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def trajectories(cfg, FLOW, n=2, qtype='color', n_layers_shown=10):
    """Top-3 lens tokens and p(gold) at evenly spaced layers for a few correct and wrong example questions."""
    from transformers import AutoTokenizer
    out = []
    for name, (R, T) in FLOW.items():
        tok = AutoTokenizer.from_pretrained(cfg.spec[name]['model_id'], cache_dir=str(cfg.paths.hf_cache / 'hub'),
                                            trust_remote_code=True)
        Ls = sorted(set(np.linspace(0, T['n_layers'] - 1, n_layers_shown).round().astype(int)))
        for corr in (1, 0):
            for i in np.flatnonzero((R.qtype == qtype).values & (R.top1_clean.values == corr))[:n]:
                row = {'model': name, 'question': R.question.iloc[i], 'gold': R.gold.iloc[i],
                       'final': R.pred_token.iloc[i].strip(), 'correct': bool(corr)}
                for l in Ls:
                    row[f'L{l}'] = (' | '.join(tok.decode([int(t)]).strip() for t in T['top3'][i, l])
                                    + f"  (p_gold={T['p'][i, l]:.2f})")
                out.append(row)
    return pd.DataFrame(out)


def vision_cutoff(FLOW):
    """First-token accuracy with image positions mean-filled after each cut layer; 'recovered' = share of the
    visual benefit (clean - no vision) still obtained. Transfer depth = first cut depth with >= 90% recovered."""
    rows = []
    for name, (R, T) in FLOW.items():
        L = T['n_layers']
        for qt in QTYPES:
            g = R[R.qtype == qt]
            if len(g):
                for c in T['cuts']:
                    rows.append({'model': name, 'qtype': qt, 'cut_depth': (c + 1) / L, 'acc': g[f'top1_cut{c}'].mean(),
                                 'p_gold': g[f'p_cut{c}'].mean(), 'acc_novision': g.top1_novision.mean(),
                                 'acc_clean': g.top1_clean.mean()})
    CUT = pd.DataFrame(rows)
    CUT['recovered'] = (CUT.acc - CUT.acc_novision) / (CUT.acc_clean - CUT.acc_novision).replace(0, np.nan)
    td = lambda g: g[g.recovered >= 0.9].cut_depth.min() if (g.recovered >= 0.9).any() else np.nan
    TD = pd.Series({k: td(g) for k, g in CUT.groupby(['model', 'qtype'])}).unstack()
    return CUT, TD


def region_ablation(FLOW):
    """Change in p(gold) and first-token accuracy when the target object vs an equal-size random region is ablated."""
    rows = []
    for name, (R, T) in FLOW.items():
        for qt in QTYPES:
            for corr in (1, 0):
                g = R[(R.qtype == qt) & (R.top1_clean == corr)]
                if len(g) >= 5:
                    rows.append({'model': name, 'qtype': qt, 'clean_correct': bool(corr), 'n': len(g),
                                 'dp_target': (g.p_region_target - g.p_clean).mean(),
                                 'dp_random': (g.p_region_random - g.p_clean).mean(),
                                 'dacc_target': (g.top1_region_target - g.top1_clean).mean(),
                                 'dacc_random': (g.top1_region_random - g.top1_clean).mean()})
    return pd.DataFrame(rows)


def failure_funnel(cfg, data, FLOW):
    """Five-link chain per colour / name question: encoder probe -> projector probe -> LLM image-token probe (llm50)
    -> gold in the lens top-10 at some layer -> final answer correct. Probes use the main protocol's test predictions
    for the queried object, so 'breaks at the encoder' partly means the probe missed it."""
    from analysis import load_meta, load_preds
    rows = []
    for name, (R, T) in FLOW.items():
        meta, preds = load_meta(cfg, name), load_preds(cfg, name)
        st0 = meta['stages'][0]
        for qt, task in (('color', 'color'), ('name', 'object')):
            if task not in data.tasks:
                continue
            ok = {}
            for s in (st0, 'proj', 'llm50'):
                P, y, te = preds[(task, s, cfg.probe.main_protocol)]
                ok[s] = dict(zip(te.tolist(), (P.argmax(1) == y).numpy().tolist()))
            for i in np.flatnonzero((R.qtype == qt).values):
                r0 = R.target_rows.iloc[i][0]
                if r0 not in ok[st0]:
                    continue
                chain = [ok[st0][r0], ok['proj'][r0], ok['llm50'][r0], bool((T['rank'][i] < 10).any()),
                         bool(R.top1_clean.iloc[i])]
                brk = next((STAGE_ORDER[k] for k, v in enumerate(chain) if not v), 'intact')
                rows.append({'model': name, 'qtype': qt, **dict(zip(STAGE_ORDER, chain)), 'first_break': brk})
    return pd.DataFrame(rows)


def funnel_survival(FUN):
    """Share of questions whose chain is intact up to and including each link, per (model, qtype)."""
    surv = {k: g[STAGE_ORDER].astype(bool).astype(int).cumprod(axis=1).mean() for k, g in FUN.groupby(['model', 'qtype'])}
    surv = pd.DataFrame(surv).T
    surv.index.names = ['model', 'qtype']
    return surv


def answer_position_probe(FLOW):
    """5-fold PCA-64 linear probe for the answer on the answer-position state at every layer, next to the lens
    top-10 hit rate (colour: classes with >= 10 questions; position: left / right)."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    for name, (R, T) in FLOW.items():
        for qt in ('color', 'position'):
            m = (R.qtype == qt).values
            labs = R.gold[m].map(lambda g: ATTR_SYN.get(g, g)).values
            cnt = Counter(labs)
            keepc = [c for c in sorted(set(labs)) if cnt[c] >= 10]
            mm = np.isin(labs, keepc)
            if len(keepc) < 2 or mm.sum() < 40:
                continue
            idx = torch.as_tensor(np.flatnonzero(m)[mm])
            y = torch.as_tensor([keepc.index(v) for v in labs[mm]], device=dev)
            acc = cv_probe_by_layer(T['states'][idx], y, len(keepc))
            hit = (T['rank'][idx] < 10).float().mean(0).numpy()
            rows += [{'model': name, 'qtype': qt, 'depth': (l + 1) / T['n_layers'], 'probe_bal_acc': acc[l],
                      'lens_hit10': hit[l], 'chance': 1 / len(keepc)} for l in range(len(acc))]
    return pd.DataFrame(rows, columns=['model', 'qtype', 'depth', 'probe_bal_acc', 'lens_hit10', 'chance'])


def modality_gap(FLOW):
    """Image vs prompt tokens at nine depths: linear separability (PCA-32 probe, split by question), cosine between
    the two centroids, and image / text norm ratio. Layer -1 is the LLM input."""
    dev, rows = ('cuda' if torch.cuda.is_available() else 'cpu'), []
    for name, (R, T) in FLOW.items():
        L = T['n_layers']
        for i in sorted(T['gap_img']):
            I, X = T['gap_img'][i].float().flatten(0, 1), T['gap_txt'][i].float().flatten(0, 1)
            nq = T['gap_img'][i].shape[0]
            if nq < 20:
                continue
            lab = torch.cat([torch.ones(len(I)), torch.zeros(len(X))]).long().to(dev)
            qid = torch.cat([torch.arange(nq).repeat_interleave(T['gap_img'][i].shape[1]),
                             torch.arange(nq).repeat_interleave(T['gap_txt'][i].shape[1])])
            Z = torch.cat([I, X]).to(dev)
            tr = (qid % 2 == 0).to(dev)
            mu, P = pca_whitener(Z[tr], k=32)
            Zw = (Z - mu) @ P
            Pr, _ = linear_probe(Zw[tr], lab[tr], Zw[tr], lab[tr], Zw[~tr], 2, lams=[1e-2])
            rows.append({'model': name, 'layer': i, 'depth': (i + 1) / L, 'modality_probe_acc': bal_acc(Pr.log(), lab[~tr], 2),
                         'cos_centroids': F.cosine_similarity(I.mean(0), X.mean(0), dim=0).item(),
                         'norm_ratio_img_txt': (I.norm(dim=1).mean() / X.norm(dim=1).mean()).item()})
    return pd.DataFrame(rows, columns=['model', 'layer', 'depth', 'modality_probe_acc', 'cos_centroids', 'norm_ratio_img_txt'])


def vocab_alignment(cfg, data, FLOW):
    """Class-mean directions of object / colour regions (proj, llm25, llm50) vs the input embedding E and the
    unembedding U of the matching words. match_acc = how often a concept's own word is its best match."""
    rows = []
    for name, (R, T) in FLOW.items():
        D = load_features(cfg, data, name)
        emb = T['emb']
        widx = {w: i for i, w in enumerate(emb['words'])}
        for task, classes in (('object', data.obj_vocab), ('color', data.attr_vocab.get('color', []))):
            t = data.tasks.get(task)
            words = [w for w in classes if w in widx]
            if t is None or len(words) < 3:
                continue
            li = D['loc'][t['rows']]
            ok = li >= 0
            for s in ('proj', 'llm25', 'llm50'):
                X, yy = D['obj'][s][torch.as_tensor(li[ok])].float(), t['y'][ok]
                dirs = torch.stack([X[torch.as_tensor(yy == classes.index(w))].mean(0) - X.mean(0) for w in words])
                for space in ('E', 'U'):
                    M = emb[space][[widx[w] for w in words]]
                    sim = F.normalize(dirs, dim=-1) @ F.normalize(M - M.mean(0), dim=-1).T
                    nw = len(words)
                    rows.append({'model': name, 'task': task, 'stage': s, 'space': space, 'n_words': nw,
                                 'match_acc': (sim.argmax(1) == torch.arange(nw)).float().mean().item(),
                                 'cos_matched': sim.diag().mean().item(),
                                 'cos_other': (sim.sum() - sim.diag().sum()).item() / (nw * (nw - 1))})
        del D
    return pd.DataFrame(rows)


def analyze_flow(cfg, data, names):
    """Write every flow table (and the two figures that need raw tensors: emergence curves come as a CSV,
    the modality PCA scatter is drawn here)."""
    from plots import fig16_modality_pca
    TAB = cfg.dirs.tables
    FLOW = load_flow(cfg, names)
    print('flow results for:', list(FLOW))
    EMER, curves = answer_emergence(FLOW)
    EMER.to_csv(TAB / 'answer_emergence.csv', index=False)
    curves.to_csv(TAB / 'answer_emergence_curves.csv', index=False)
    trajectories(cfg, FLOW).to_csv(TAB / 'gradual_output_examples.csv', index=False)
    CUT, TD = vision_cutoff(FLOW)
    CUT.to_csv(TAB / 'vision_cutoff.csv', index=False)
    TD.to_csv(TAB / 'transfer_depth.csv')
    region_ablation(FLOW).to_csv(TAB / 'region_ablation.csv', index=False)
    failure_funnel(cfg, data, FLOW).to_csv(TAB / 'failure_funnel.csv', index=False)
    answer_position_probe(FLOW).to_csv(TAB / 'answer_position_probe.csv', index=False)
    modality_gap(FLOW).to_csv(TAB / 'modality_gap.csv', index=False)
    vocab_alignment(cfg, data, FLOW).to_csv(TAB / 'vocab_alignment.csv', index=False)
    fig16_modality_pca(FLOW, cfg.dirs.figures)
