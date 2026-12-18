"""Question answering: Experiment-0 audit, causal erasure at the projector, and links between projector change and
answer correctness.

* ``audit_exp0``    rescoring of the Experiment-0 CSVs (direct / two-shot / CoT): FINAL-line parse audit, GQA semantic
                    types, containment scoring
* ``run_causal``    LEACE erasers for colour and horizontal position (hpos) at the projector norm and output, random
                    erasers of equal rank, a no-vision condition, greedy answers on test-dev question sets, and answers
                    on held-out val questions (valqa) for the instance-level analysis
* ``causal_table``  accuracy change per condition and question set, McNemar-style exact p, share of the visual
                    contribution
* ``run_link``      concept-level (test-dev, Experiment 0) and instance-level (val, valqa) regressions of correctness
                    on how much the projector changed the required concepts
"""
import numpy as np
import pandas as pd
import torch

from data import (causal_question_sets, contains, first_line, first_present, normalize_answer, required_concepts,
                  val_question_set)
from extract import load_features
from probes import bal_acc, leace_fit, linear_probe, mlp_probe, random_eraser, zscore_fit_apply


def _dev():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


# ----------------------------------------------------------------------------------------------------------------
# Experiment 0 audit
# ----------------------------------------------------------------------------------------------------------------
def load_exp0(cfg, data=None):
    """Experiment-0 predictions: every '*__*.csv' under paths.exp0_dir, optionally joined with GQA semantic types."""
    files = sorted(cfg.paths.exp0_dir.rglob('*__*.csv'))
    if not files:
        raise FileNotFoundError(f'no Experiment-0 CSVs (*__*.csv) under {cfg.paths.exp0_dir}')
    exp0 = pd.concat([pd.read_csv(f, dtype={'question_id': str, 'image_id': str}) for f in files], ignore_index=True)
    if data is not None:
        ti = data.instructions('testdev')
        types = pd.DataFrame({'question_id': [str(x) for x in ti['id']],
                              'sem_type': [t['semantic'] for t in ti['types']],
                              'struct_type': [t['structural'] for t in ti['types']]})
        exp0 = exp0.merge(types, on='question_id', how='left')
    return exp0


def audit_exp0(cfg, data):
    """(a) does every CoT output contain a FINAL line, (b) direct accuracy by GQA semantic type, (c) exact match vs
    containment (gold phrase inside the parsed prediction) and answer length per prompt mode."""
    TAB = cfg.dirs.tables
    exp0 = load_exp0(cfg, data)
    cot = exp0[exp0.prompt_mode == 'cot'].copy()
    cot['has_final'] = cot.prediction_raw.fillna('').str.contains(r'FINAL\s*:', case=False, regex=True)
    cot['parsed_as_evidence'] = cot.prediction_parsed.fillna('').str.match(r'(?i)\s*EVIDENCE')
    cot['hit_token_cap'] = cot.response_words >= 0.9 * cot.response_words.max()
    direct = exp0[exp0.prompt_mode == 'direct'][['model', 'question_id', 'correct']].rename(columns={'correct': 'direct_correct'})
    cot = cot.merge(direct, on=['model', 'question_id'], how='left')
    audit = cot.groupby('model').agg(n=('correct', 'size'), cot_acc=('correct', 'mean'), has_FINAL=('has_final', 'mean'),
                                     parsed_EVIDENCE_line=('parsed_as_evidence', 'mean'),
                                     near_token_cap=('hit_token_cap', 'mean'))
    audit['cot_acc_when_FINAL'] = cot[cot.has_final].groupby('model').correct.mean()
    audit['direct_acc_same_items'] = cot[cot.has_final].groupby('model').direct_correct.mean()
    audit.to_csv(TAB / 'exp0_cot_parse_audit.csv')
    sem = (exp0[exp0.prompt_mode == 'direct'].groupby(['model', 'sem_type']).correct.mean().unstack() * 100).round(1)
    sem.to_csv(TAB / 'exp0_direct_by_gqa_semantic_type.csv')
    gold = first_present(exp0.columns, ['gold', 'answer', 'gold_answer', 'label', 'target'])
    pred = first_present(exp0.columns, ['prediction_parsed', 'prediction', 'pred'])
    exp0['contains'] = [contains(p, g) for p, g in zip(exp0[pred].fillna(''), exp0[gold].fillna(''))]
    exp0['pred_words'] = exp0[pred].fillna('').str.split().str.len()
    cont = exp0.groupby(['model', 'prompt_mode']).agg(exact=('correct', 'mean'), contains=('contains', 'mean'),
                                                     pred_words=('pred_words', 'mean')).unstack('prompt_mode')
    cont.to_csv(TAB / 'exp0_containment_scoring.csv')
    return audit, sem, cont


# ----------------------------------------------------------------------------------------------------------------
# Causal erasure
# ----------------------------------------------------------------------------------------------------------------
def fit_erasers(cfg, data, name):
    """LEACE + random erasers for colour (token bank inside coloured objects) and hpos (random grid cells) at the
    projector 'norm' and 'proj' sites, fit on train images. Also checks that a probe on erased features falls to
    chance (linear) and how much an MLP still recovers (LEACE only removes LINEAR information)."""
    dev, G = _dev(), cfg.image.grid
    D = load_features(cfg, data, name)
    E, checks = {}, []
    tbm = D['tb_meta']
    tsp = data.objdf.split.values[tbm[:, 0]]
    col = data.tasks['color']
    row2c, Kc = dict(zip(col['rows'], col['y'])), len(col['classes'])
    yc = np.array([row2c.get(r, -1) for r in tbm[:, 0]])
    gm = D['geom_meta']
    gsp = np.array([data.split[data.sel[i]] for i in gm[:, 0]])
    yh = gm[:, 2] * 4 // G
    for site in ('norm', 'proj'):
        for concept, X, y, sp, K in (('color', D['tb'][site], yc, tsp, Kc), ('hpos', D['geom'][site], yh, gsp, 4)):
            m = (y >= 0) & (sp == 'train')
            Xt, yt = X[torch.as_tensor(m)].to(dev).float(), torch.as_tensor(y[m], device=dev)
            er, Wh, Wi = leace_fit(Xt, yt, K)
            E[(concept, site)] = er
            E[(f'rand_{concept}', site)] = random_eraser(er.mu, Wh, Wi, er.rank)
            mt = (y >= 0) & (sp == 'test')
            Xte, yte = X[torch.as_tensor(mt)].to(dev).float(), torch.as_tensor(y[mt], device=dev)
            for tag, e in (('none', None), ('leace', E[(concept, site)]), ('random', E[(f'rand_{concept}', site)])):
                f = (lambda Z: Z) if e is None else e
                tr_, te_ = zscore_fit_apply(f(Xt), f(Xte))
                n_va = len(tr_) // 6
                P, _ = linear_probe(tr_[n_va:], yt[n_va:], tr_[:n_va], yt[:n_va], te_, K, lams=[1e-3, 1e-2])
                base = {'model': name, 'concept': concept, 'site': site, 'rank': er.rank, 'chance': 1 / K}
                checks.append({**base, 'eraser': tag, 'probe_bal_acc': bal_acc(P.log(), yte, K)})
                if tag == 'leace':
                    Pm = mlp_probe(tr_[n_va:], yt[n_va:], tr_[:n_va], yt[:n_va], te_, K)
                    checks.append({**base, 'eraser': 'leace_mlp', 'probe_bal_acc': bal_acc(Pm.log(), yte, K)})
    return E, pd.DataFrame(checks)


CONDS = [None, 'novision', ('color', 'norm'), ('color', 'proj'), ('rand_color', 'proj'),
         ('hpos', 'norm'), ('hpos', 'proj'), ('rand_hpos', 'proj')]


def cond_name(c):
    return 'none' if c is None else c if isinstance(c, str) else f'{c[0]}@{c[1]}'


def batched_qa(cfg, replicas, frame, image_fn, desc, condition=None):
    """Greedy answers for every row of frame on all GPUs; scored by exact match after normalisation."""
    from models import gpu_batches
    work = lambda w, rows: w.answer_batch([image_fn(r.image_id) for r in rows], [r.question for r in rows])
    recs = []
    for _, _, rows, answers in gpu_batches(replicas, list(frame.itertuples()), cfg.qa.batch_size, work, desc):
        for r, a in zip(rows, answers):
            pred = first_line(a)
            rec = {'question_id': r.question_id, 'pred': pred, 'correct': int(normalize_answer(pred) == normalize_answer(r.gold))}
            if condition is not None:
                rec.update(cond=condition, qset=r.qset)
            recs.append(rec)
    return recs


def run_causal(cfg, data, names):
    """For each model: fit erasers, answer val questions (valqa_<model>.csv) and the causal sets under every
    condition (causal_v2_<model>.csv). Resumable: finished files are skipped."""
    from models import attach_tracer, gpu_ids, model_replicas
    S = cfg.image.side
    CQ, VQ = causal_question_sets(cfg, data), val_question_set(cfg, data)
    data.val_image.ids(), data.testdev_image.ids()      # load image indices before the GPU worker threads
    VQ.to_pickle(cfg.dirs.qa / 'val_questions.pkl')
    print('causal sets:', CQ.qset.value_counts().to_dict(), '| held-out val questions:', len(VQ))
    checks = []
    for name in names:
        if not (cfg.dirs.features / name / 'meta.json').exists():
            continue
        out_c, out_v = cfg.dirs.qa / f'causal_v2_{name}.csv', cfg.dirs.qa / f'valqa_{name}.csv'
        E, chk = fit_erasers(cfg, data, name)
        checks.append(chk)
        if out_c.exists() and out_v.exists():
            continue
        with model_replicas(cfg.spec[name], cfg) as replicas:
            if not out_v.exists():
                pd.DataFrame(batched_qa(cfg, replicas, VQ, lambda i: data.val_image(i, S), f'{name} val QA')).to_csv(out_v, index=False)
            if not out_c.exists():
                recs = []
                for c in CONDS:
                    for gpu, w in zip(gpu_ids(), replicas):
                        w.clear_edit()
                        T = attach_tracer(w)
                        T.active = False
                        T.reset()
                        if c == 'novision':            # every image token replaced by the image-token mean at LLM input
                            T.reset(cells='all')
                            T.active = True
                        elif c is not None:
                            w.set_edit(c[1], E[c].to(torch.device('cuda', gpu)))
                    recs += batched_qa(cfg, replicas, CQ, lambda i: data.testdev_image(i, S), f'{name} {cond_name(c)}',
                                       condition=cond_name(c))
                    for w in replicas:
                        w.clear_edit()
                        w.tracer.active = False
                        w.tracer.reset()
                pd.DataFrame(recs).to_csv(out_c, index=False)
    if checks:
        pd.concat(checks, ignore_index=True).to_csv(cfg.dirs.tables / 'erasure_checks.csv', index=False)
    return causal_table(cfg, names)


def causal_table(cfg, names):
    """Accuracy change vs. no edit per (model, condition, question set), exact binomial test on discordant pairs,
    and each edit's effect as a share of the visual contribution acc(none) - acc(novision)."""
    from scipy.stats import binomtest
    rows = []
    for name in names:
        f = cfg.dirs.qa / f'causal_v2_{name}.csv'
        if not f.exists():
            continue
        c = pd.read_csv(f, dtype={'question_id': str})
        base = c[c.cond == 'none'].set_index(['qset', 'question_id']).correct
        for (cond, qs), g in c[c.cond != 'none'].groupby(['cond', 'qset']):
            b, e = base.loc[qs].reindex(g.question_id).values, g.correct.values
            lost, gained = int(((b == 1) & (e == 0)).sum()), int(((b == 0) & (e == 1)).sum())
            p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
            rows.append({'model': name, 'cond': cond, 'qset': qs, 'acc_none': b.mean(), 'acc_edit': e.mean(),
                         'delta_pp': 100 * (e.mean() - b.mean()), 'mcnemar_p': p})
    CAUS = pd.DataFrame(rows)
    if len(CAUS) and (CAUS.cond == 'novision').any():
        nv = CAUS[CAUS.cond == 'novision']
        vis = (nv.acc_none - nv.acc_edit).rename('visual_contribution')
        CAUS = CAUS.merge(pd.concat([nv[['model', 'qset']], vis], axis=1), on=['model', 'qset'], how='left')
        CAUS['share_of_visual_contribution'] = -CAUS.delta_pp / 100 / CAUS.visual_contribution.replace(0, np.nan)
    CAUS.to_csv(cfg.dirs.tables / 'causal_erasure.csv', index=False)
    return CAUS


# ----------------------------------------------------------------------------------------------------------------
# Projector change vs correctness
# ----------------------------------------------------------------------------------------------------------------
def concept_level_link(cfg, data, names):
    """Experiment-0 direct answers vs the weakest required concept's AUROC delta (first stage -> proj), controlling
    concept frequency and GQA question types. Compares CONCEPTS, so it is confounded; see instance_level_link."""
    import statsmodels.formula.api as smf
    TAB = cfg.dirs.tables
    DELTA = pd.read_csv(TAB / 'concept_deltas.csv')
    exp0 = load_exp0(cfg, data)
    ti = data.instructions('testdev')
    req = {str(q): required_concepts(data, s, a) for q, s, a in zip(ti['id'], ti['semantic'], ti['answer'])}
    tr = data.objdf[data.objdf.split == 'train']
    freq = {('object', n): c for n, c in tr.name.value_counts().items()}
    for fam, voc in data.attr_vocab.items():
        for a in voc:
            freq[(fam, a)] = sum(a in t for t in tr.attr_set)
    exp0d = exp0[exp0.prompt_mode == 'direct']
    rows = []
    for name in names:
        d = DELTA[(DELTA.model == name) & (DELTA.protocol == cfg.probe.main_protocol)
                  & DELTA.transition.str.endswith('->proj') & ~DELTA.transition.str.startswith('pool')]
        look = {(('task', r.task) if r.task in ('hrel', 'vrel', 'hpos', 'vpos') else (r.task, r.concept)): (r.delta, r.verdict)
                for r in d.itertuples()}
        for r in exp0d[exp0d.model == name].itertuples():
            hits = [(k, look[k]) for k in req.get(r.question_id, []) if k in look]
            if not hits:
                continue
            verd = [h[1][1] for h in hits]
            rows.append({'model': name, 'question_id': r.question_id, 'correct': r.correct, 'sem_type': r.sem_type,
                         'struct_type': r.struct_type, 'n_concepts': len(hits), 'delta_min': min(h[1][0] for h in hits),
                         'logfreq_min': np.log1p(min(freq.get(k, 0) for k, _ in hits)),
                         'bin': 'weakened' if 'weakened' in verd else 'strengthened' if 'strengthened' in verd else 'preserved'})
    QAC = pd.DataFrame(rows)
    QAC.groupby(['model', 'bin']).correct.agg(['size', 'mean']).unstack().round(3).to_csv(TAB / 'table4_concept_level_qa.csv')
    out = []
    for name, g in QAC.groupby('model'):
        m = smf.logit('correct ~ delta_min + logfreq_min + C(sem_type) + C(struct_type)', data=g).fit(disp=0)
        out.append({'model': name, 'coef_delta_min': m.params['delta_min'], 'p': m.pvalues['delta_min'], 'n': len(g)})
    pd.DataFrame(out).to_csv(TAB / 'qa_concept_logit.csv', index=False)
    return QAC


def instance_level_link(cfg, data, names):
    """For each held-out val question: the smallest change (across the projector) in the probe's log-odds for the
    true class of any object (and, for colour questions, its colour) the question refers to. Accuracy by tercile
    (weakened / preserved / strengthened) and a logistic regression controlling the encoder-stage log-odds."""
    import statsmodels.formula.api as smf
    from analysis import load_meta, load_preds
    main, TAB = cfg.probe.main_protocol, cfg.dirs.tables
    VQ = pd.read_pickle(cfg.dirs.qa / 'val_questions.pkl')
    lg = lambda p: torch.log(p.clamp(1e-6, 1 - 1e-6) / (1 - p.clamp(1e-6, 1 - 1e-6)))

    def inst(preds, task, a, b):
        PA, y, te = preds[(task, a, main)]
        PB = preds[(task, b, main)][0]
        i = torch.arange(len(y))
        pa, pb = PA[i, y], PB[i, y]
        return {int(r): (float(lg(pb[k]) - lg(pa[k])), float(lg(pa[k]))) for k, r in enumerate(te)}
    rows = []
    for name in names:
        f = cfg.dirs.qa / f'valqa_{name}.csv'
        if not f.exists():
            continue
        meta, preds = load_meta(cfg, name), load_preds(cfg, name)
        trans = [(meta['stages'][0], 'proj')] + ([('vision', 'pool')] if meta['family'] == 'Gemma' else [])
        v = VQ.merge(pd.read_csv(f, dtype={'question_id': str}), on='question_id')
        for a, b in trans:
            if ('object', a, main) not in preds or ('object', b, main) not in preds:
                continue
            so = inst(preds, 'object', a, b)
            sc = inst(preds, 'color', a, b) if 'color' in data.attr_vocab else {}
            for r in v.itertuples():
                s = [so[x] for x in r.obj_rows if x in so] + ([sc[x] for x in r.obj_rows if x in sc] if r.needs_color else [])
                if s:
                    d = min(s)
                    rows.append({'model': name, 'transition': f'{a}->{b}', 'correct': r.correct, 'sem_type': r.sem_type,
                                 'struct_type': r.struct_type, 'dlogodds_min': d[0], 'logodds_vision': d[1]})
    VQA = pd.DataFrame(rows)
    VQA['bin'] = VQA.groupby(['model', 'transition']).dlogodds_min.transform(
        lambda x: pd.qcut(x, 3, labels=['weakened', 'preserved', 'strengthened']))
    VQA.groupby(['model', 'transition', 'bin'], observed=True).correct.agg(['size', 'mean']).unstack().round(3) \
        .to_csv(TAB / 'table4_instance_level_qa.csv')
    out = []
    for (name, tr), g in VQA.groupby(['model', 'transition']):
        m = smf.logit('correct ~ dlogodds_min + logodds_vision + C(sem_type) + C(struct_type)', data=g).fit(disp=0)
        out.append({'model': name, 'transition': tr, 'coef_dlogodds': m.params['dlogodds_min'], 'p': m.pvalues['dlogodds_min'],
                    'coef_vision_strength': m.params['logodds_vision'], 'n': len(g)})
    pd.DataFrame(out).to_csv(TAB / 'qa_instance_logit.csv', index=False)
    return VQA


def run_link(cfg, data, names):
    """Both links; the concept-level one is skipped when the Experiment-0 CSVs are not available."""
    try:
        concept_level_link(cfg, data, names)
    except FileNotFoundError as e:
        print('concept-level link skipped:', e)
    instance_level_link(cfg, data, names)
