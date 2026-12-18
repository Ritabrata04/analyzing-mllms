"""Build CVPR-style LaTeX tables from the notebook CSVs. Prints numbers for checking."""
import sys, pandas as pd, numpy as np

T = sys.argv[1]          # tables dir
QA = sys.argv[2]         # qa dir
OUT = sys.argv[3]        # output dir for .tex snippets

M = ['Qwen2.5-VL-3B', 'Qwen2.5-VL-7B', 'InternVL3-2B', 'InternVL3-8B', 'Gemma-3-4B', 'Gemma-3-12B']
AB = {'Qwen2.5-VL-3B': 'QVL-2.5-3B', 'Qwen2.5-VL-7B': 'QVL-2.5-7B', 'InternVL3-2B': 'IVL3-2B',
      'InternVL3-8B': 'IVL3-8B', 'Gemma-3-4B': 'GEM3-4B', 'Gemma-3-12B': 'GEM3-12B'}


def rank_fmt(vals, fmt, higher=True):
    """bold best, underline second best"""
    v = np.array(vals, dtype=float)
    order = np.argsort(-v if higher else v)
    out = []
    for i, x in enumerate(v):
        s = fmt.format(x)
        if i == order[0]:
            s = r'\textbf{' + s + '}'
        elif i == order[1]:
            s = r'\underline{' + s + '}'
        out.append(s)
    return out


def write(name, body):
    import re
    body = body.replace('+0.0 ', '0.0 ').replace('-0.0 ', '0.0 ')
    body = re.sub(r'(?<![A-Za-z0-9\-.])-(\d)', r'$-$\1', body)
    open(f'{OUT}/{name}.tex', 'w').write(body)
    print(f'--- {name}\n{body}')


def mrow(rows):
    # add a midrule between families (after each pair)
    lines = []
    for i, r in enumerate(rows):
        lines.append(r + r' \\')
        if i in (1, 3):
            lines.append(r'\midrule')
    return '\n'.join(lines) + '\n'


# ---------------- T2 behaviour ----------------
c = pd.read_csv(f'{T}/exp0_containment_scoring.csv', header=[0, 1], index_col=0)
c.index = c.index.astype(str)
c = c.loc[[m for m in M]]
cols = [('exact', 'direct'), ('exact', 'fewshot'), ('exact', 'cot'),
        ('contains', 'direct'), ('contains', 'fewshot'), ('contains', 'cot')]
mat = {k: (c[k].astype(float) * 100).tolist() for k in cols}
words = c[('pred_words', 'cot')].astype(float).tolist()
fm = {k: rank_fmt(mat[k], '{:.1f}') for k in cols}
rows = []
for i, m in enumerate(M):
    cells = [fm[k][i] for k in cols]
    rows.append(AB[m] + ' & ' + ' & '.join(cells) + f' & {words[i]:.1f}')
write('t_behaviour', mrow(rows))

# ---------------- T3 baselines ----------------
b = pd.read_csv(f'{T}/probe_baselines.csv')
p = pd.read_csv(f'{T}/probe_all.csv')
std = p[(p.probe == 'linear-std') & (p.stage == 'proj')]
ncls = {'object': 80, 'color': 14, 'material': 7, 'size': 5, 'state': 8, 'hrel': 2, 'vrel': 2, 'srel': 16}
rows = []
for task in ['object', 'color', 'material', 'size', 'state', 'hrel', 'vrel', 'srel']:
    box = b[(b.stage == 'box') & (b.task == task)].bal_acc
    nam = b[(b.stage == 'names') & (b.task == task)].bal_acc
    box = float(box.iloc[0]) if len(box) else np.nan
    nam = float(nam.iloc[0]) if len(nam) else np.nan
    best = np.nanmax([box, nam])
    pr = std[std.task == task].set_index('model').bal_acc.reindex(M)
    marg = (pr - best) * 100
    fmtb = lambda x: '--' if np.isnan(x) else f'{x*100:.1f}'
    rows.append(f'{task} & {ncls[task]} & {100/ncls[task]:.1f} & {fmtb(box)} & {fmtb(nam)} & '
                f'{marg.min():+.1f} & {marg.mean():+.1f} & {marg.max():+.1f}')
    print(task, pr.round(3).tolist())
write('t_baselines', '\n'.join(r + r' \\' for r in rows[:5]) + '\n\\midrule\n' +
      '\n'.join(r + r' \\' for r in rows[5:]) + '\n')

# ---------------- T4 probe robustness ----------------
v = pd.read_csv(f'{T}/v1_dimension_artifact_check.csv')
rows = []
for m in M:
    d = v[v.model == m].set_index('task')
    tr = d.transition.iloc[0].replace('->', r'$\to$')
    v1 = [d.loc[t, 'v1_whitened'] * 100 for t in ['object', 'color', 'hrel']]
    cap = d[['v2_pcaw', 'std', 'mlp']].abs().values.max() * 100
    rows.append(f'{AB[m]} & {tr} & ' + ' & '.join(f'{x:+.1f}' for x in v1) + f' & {cap:.1f}')
write('t_robust', mrow(rows))

# ---------------- T5 geometry ----------------
g = pd.read_csv(f'{T}/geometry_all.csv')
l = pd.read_csv(f'{T}/concept_space_lda6.csv')
rows = []
for m in M:
    d = g[g.model == m].set_index('stage')
    first = d.index[0]
    er = f"{d.loc[first,'eff_rank']:.0f} $\\to$ {d.loc['proj','eff_rank']:.0f}"
    tn = f"{d.loc[first,'token_norm']:.0f} $\\to$ {d.loc['proj','token_norm']:.0f}"
    cka = d.loc['proj', 'cka_vs_first']
    knn = d.loc['proj', 'knn_overlap_vs_first']
    dl = l[l.model == m].set_index('stage').lda6_acc
    lda = f"{dl.loc['vision']*100:.0f} $\\to$ {dl.loc['proj']*100:.0f}"
    star = '$^{*}$' if first == 'pool' else ''
    rows.append(f'{AB[m]}{star} & {er} & {tn} & {cka:.2f} & {knn:.2f} & {lda}')
write('t_geometry', mrow(rows))

# ---------------- T6 word alignment ----------------
va = pd.read_csv(f'{T}/vocab_alignment.csv')
va = va[(va.space == 'E')]
rows = []
for task, n in [('color', 14), ('object', 79)]:
    vals = [va[(va.model == m) & (va.task == task) & (va.stage == 'proj')].match_acc.iloc[0] * 100 for m in M]
    vals50 = [va[(va.model == m) & (va.task == task) & (va.stage == 'llm50')].match_acc.iloc[0] * 100 for m in M]
    f = rank_fmt(vals, '{:.0f}')
    rows.append(f'{task.capitalize()} ({n}), proj. & ' + ' & '.join(f) + f' & {100/n:.0f}')
    f2 = rank_fmt(vals50, '{:.0f}')
    rows.append(f'{task.capitalize()} ({n}), LLM 50\\% & ' + ' & '.join(f2) + f' & {100/n:.0f}')
write('t_align', '\n'.join(r + r' \\' for r in rows) + '\n')

# ---------------- T7 emergence ----------------
a = pd.read_csv(f'{T}/answer_emergence.csv')
rows = []
for m in M:
    d = a[a.model == m]
    kept_c = d[(d.correct) & (d.pattern != 'never in top-10')].emerge_depth.median()
    kept_w = d[(~d.correct) & (d.pattern != 'never in top-10')].emerge_depth.median()
    w = d[~d.correct]
    lost = (w.pattern == 'emerged then lost').mean() * 100
    never = (w.pattern == 'never in top-10').mean() * 100
    rows.append(f'{AB[m]} & {kept_c:.2f} & {kept_w:.2f} & {lost:.1f} & {never:.1f} & {len(d)}')
write('t_emergence', mrow(rows))

# ---------------- T8 region masking ----------------
r = pd.read_csv(f'{T}/region_ablation.csv')
r = r[r.clean_correct == True]
rows = []
for m in M:
    cells = []
    for q in ['color', 'name', 'position']:
        x = r[(r.model == m) & (r.qtype == q)].iloc[0]
        cells.append(f'{x.dacc_target*100:.1f} & {x.dacc_random*100:.1f}')
    rows.append(AB[m] + ' & ' + ' & '.join(cells))
write('t_region', mrow(rows))

# ---------------- T9 erasure ----------------
e = pd.read_csv(f'{T}/causal_erasure.csv')
ec = pd.read_csv(f'{T}/erasure_checks.csv')
rows = []
for m in M:
    d = e[e.model == m]
    g_ = lambda cond, q: d[(d.cond == cond) & (d.qset == q)].iloc[0]
    gc, gp = -g_('novision', 'color').delta_pp, -g_('novision', 'position').delta_pp

    def cell(cond, q):
        x = g_(cond, q)
        s = f'{x.delta_pp:+.1f}'
        return s + ('$^{\\dagger}$' if x.mcnemar_p < 0.05 else '')
    ce = cell('color@proj', 'color')
    pe = cell('hpos@proj', 'position')
    ctrl = d[d.cond.str.startswith('rand')].delta_pp.abs().max()
    off = pd.concat([d[(d.cond == 'color@proj') & (d.qset != 'color')],
                     d[(d.cond == 'hpos@proj') & (d.qset != 'position')]]).delta_pp.abs().max()
    mlp = ec[(ec.model == m) & (ec.concept == 'hpos') & (ec.site == 'proj') & (ec.eraser == 'leace_mlp')].probe_bal_acc.iloc[0]
    rows.append(f'{AB[m]} & {gc:.1f} & {ce} & {gp:.1f} & {pe} & {ctrl:.1f} & {off:.1f} & {mlp*100:.0f}')
write('t_erasure', mrow(rows))

# ---------------- T10 change vs error ----------------
qc = pd.read_csv(f'{T}/qa_concept_logit.csv').set_index('model')
qi = pd.read_csv(f'{T}/qa_instance_logit.csv')
qi = qi[qi.transition == 'vision->proj'].set_index('model')
t4 = pd.read_csv(f'{T}/table4_instance_level_qa.csv', header=[0, 1], index_col=[0, 1])
rows = []


def sig(pv):
    return '$^{\\dagger}$' if pv < 0.05 else ''


for m in M:
    x = t4.loc[(m, 'vision->proj')]
    accw = float(x[('mean', 'weakened')]) * 100
    accs = float(x[('mean', 'strengthened')]) * 100
    rows.append(f"{AB[m]} & {qc.loc[m,'coef_delta_min']:+.2f}{sig(qc.loc[m,'p'])} & "
                f"{qi.loc[m,'coef_dlogodds']:+.2f}{sig(qi.loc[m,'p'])} & {accw:.1f} & {accs:.1f} & {accs-accw:+.1f}")
write('t_change_err', mrow(rows))
