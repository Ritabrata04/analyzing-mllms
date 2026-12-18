"""Figures, drawn from the CSV tables so they can be regenerated without any model or GPU.

``make_all(tables_dir, figures_dir)`` draws every figure whose input table exists. Colour = model family
(blue Qwen2.5-VL, orange InternVL3, pink Gemma 3); solid lines = larger model, dashed = smaller model, unless a
figure says otherwise. Figure numbers follow the report.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAM_COLOR = {'Qwen': '#0072B2', 'InternVL': '#E69F00', 'Gemma': '#CC79A7'}
BIG = ('7B', '8B', '12B')
STAGE_ORDER = ['vision', 'pool', 'norm', 'lin1', 'act', 'proj', 'llm25', 'llm50']
LLM_STAGES = ('llm25', 'llm50')
MODEL_ORDER = ['Qwen2.5-VL-3B', 'Qwen2.5-VL-7B', 'InternVL3-2B', 'InternVL3-8B', 'Gemma-3-4B', 'Gemma-3-12B']
TASK_STYLE = {'object': ('#000000', '-'), 'color': ('#D55E00', '-'), 'material': ('#8C564B', '--'), 'size': ('#7F7F7F', ':'),
              'state': ('#BCBD22', ':'), 'hrel': ('#009E73', '-'), 'vrel': ('#56B4E9', '--'), 'srel': ('#CC79A7', '-'),
              'hpos': ('#009E73', ':'), 'vpos': ('#56B4E9', ':')}
CT_COL = {'object': '#000000', 'attribute': '#D55E00', 'relation': '#009E73', 'position': '#56B4E9'}
FUNNEL = ['vision probe', 'projector probe', 'LLM image-token probe', 'answer in top-10 (any layer)', 'final answer']


def family(name):
    return 'Qwen' if name.startswith('Qwen') else 'InternVL' if name.startswith('InternVL') else 'Gemma'


def big(name):
    return name.rsplit('-', 1)[-1] in BIG


def color(name):
    return FAM_COLOR[family(name)]


def ls(name):
    return '-' if big(name) else '--'


def models_in(df):
    return [m for m in MODEL_ORDER if m in set(df.model)] + sorted(set(df.model) - set(MODEL_ORDER))


def stages_of(df, name):
    have = set(df[df.model == name].stage)
    return [s for s in STAGE_ORDER if s in have]


def savefig(fig, path):
    """Save as PNG (200 dpi) and PDF next to each other."""
    path = Path(path)
    fig.savefig(path.with_suffix('.png'), dpi=200, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')


def _read(T, name, **kw):
    f = Path(T) / f'{name}.csv'
    return pd.read_csv(f, **kw) if f.exists() else None


# ----------------------------------------------------------------------------------------------------------------
# Representation figures
# ----------------------------------------------------------------------------------------------------------------
def fig2_decodability(RES, probe='linear-pcaw'):
    """Balanced accuracy of every concept at every stage, one panel per model; grey band = inside the LLM."""
    names = models_in(RES)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, name in zip(axes.T.flat, names):        # columns = families, rows = small / large
        r = RES[(RES.model == name) & (RES.probe == probe)]
        st = stages_of(r, name)
        t1 = r.pivot_table(index='task', columns='stage', values='bal_acc')[st]
        for tn in t1.index:
            c, l = TASK_STYLE.get(tn, ('gray', '-'))
            ax.plot(range(len(st)), t1.loc[tn].values, marker='o', color=c, ls=l, label=tn)
        n_proj = len([s for s in st if s not in LLM_STAGES])
        ax.axvspan(n_proj - 0.5, len(st) - 0.5, color='0.92', zorder=0)
        ax.set_xticks(range(len(st)))
        ax.set_xticklabels(st, rotation=30)
        ax.set_title(name, color=color(name))
        ax.grid(alpha=.3)
    for a in axes[:, 0]:
        a.set_ylabel('balanced accuracy (PCA-512 linear probe)')
    axes.flat[0].legend(fontsize=8, ncol=2, loc='lower left')
    fig.suptitle('Decodability by stage (grey = inside the LLM)')
    fig.tight_layout()
    return fig


def fig2b_probe_agreement(RES, tasks=('object', 'color', 'hrel', 'srel')):
    """Same tasks under the PCA-linear (solid), MLP (dashed) and standardised (dotted) probes."""
    tasks = [t for t in tasks if t in set(RES.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.6))
    for ax, tn in zip(np.atleast_1d(axes), tasks):
        for name in models_in(RES):
            st = stages_of(RES, name)
            for pr, l in (('linear-pcaw', '-'), ('mlp-pcaw', '--'), ('linear-std', ':')):
                r = RES[(RES.model == name) & (RES.task == tn) & (RES.probe == pr)].set_index('stage').reindex(st)
                ax.plot(np.linspace(0, 1, len(st)), r.bal_acc.values, ls=l, color=color(name), alpha=1 if big(name) else .5)
        ax.set_title(tn)
        ax.set_xlabel('relative stage (vision -> llm50)')
        ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].set_ylabel('bal. acc (solid PCA-linear, dashed MLP, dotted std)')
    fig.tight_layout()
    return fig


def fig3_geometry(GEO):
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for name in models_in(GEO):
        g = GEO[GEO.model == name]
        x = np.linspace(0, 1, len(g))
        for ax, col in zip(axes, ['eff_rank', 'top1_var_share', 'cka_vs_prev', 'knn_overlap_vs_prev']):
            ax.plot(x, g[col].values, marker='o', color=color(name), ls=ls(name), label=name)
            ax.set_title(col)
            ax.grid(alpha=.3)
    axes[0].set_yscale('log')
    axes[0].legend(fontsize=7)
    for a in axes:
        a.set_xlabel('relative stage')
    fig.tight_layout()
    return fig


def fig4_concept_deltas(DELTA, protocol='pcaw'):
    """Ten largest AUROC gains and losses per model, first stage -> projector output, with bootstrap 95% CIs."""
    d = DELTA[(DELTA.protocol == protocol) & DELTA.transition.str.endswith('->proj') & ~DELTA.transition.str.startswith('pool')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, name in zip(axes.T.flat, models_in(d)):
        g = d[d.model == name].sort_values('delta')
        g = pd.concat([g.head(10), g.tail(10)]).drop_duplicates()
        ax.barh(range(len(g)), g.delta, xerr=[(g.delta - g.lo).clip(lower=0), (g.hi - g.delta).clip(lower=0)], color=[CT_COL[c] for c in g.ctype], alpha=.8)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g.concept, fontsize=7)
        ax.axvline(0, color='k', lw=.8)
        ax.set_title(f'{name}: Δ AUROC {g.transition.iloc[0] if len(g) else ""}', fontsize=9)
    fig.tight_layout()
    return fig


def fig4b_size(SIZE, protocol='pcaw'):
    """Object accuracy change by object area. Solid = Gemma vision->pool; dashed / dash-dot = smaller / larger model."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = ['<1 token', '1-4 tokens', '4 tok-5%', '>5%']
    for (name, tr), g in SIZE[SIZE.protocol == protocol].groupby(['model', 'transition']):
        g = g.set_index('size_bin').reindex(bins)
        ax.plot(range(len(g)), g.delta_acc.values, marker='o', color=color(name),
                ls='-' if tr == 'vision->pool' else ('-.' if big(name) else '--'), label=f'{name} {tr}')
    ax.set_xticks(range(4))
    ax.set_xticklabels(bins)
    ax.axhline(0, color='k', lw=.8)
    ax.set_ylabel('Δ object accuracy across the transition')
    ax.legend(fontsize=6)
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def fig5_logit_lens(LENS):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, wt in zip(axes, ['object name', 'attribute', 'control (wrong name)']):
        for name in models_in(LENS):
            g = LENS[(LENS.model == name) & (LENS.word_type == wt)]
            ax.plot(g.depth, g.hit10, marker='o', color=color(name), ls=ls(name), label=name)
        ax.set_title(f'logit lens: {wt}')
        ax.set_xlabel('relative LLM depth (0 = projector output)')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('top-10 hit rate')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig9_lda(features_dir, vocab):
    """2-D LDA of the six most frequent objects at encoder, mid-projector, projector output and LLM 50% (needs the
    lda2d.npz files written by the probe stage)."""
    files = {n: Path(features_dir) / n / 'lda2d.npz' for n in MODEL_ORDER}
    files = {n: f for n, f in files.items() if f.exists()}
    if not files:
        return None
    fig, axes = plt.subplots(len(files), 4, figsize=(14, 3.2 * len(files)), squeeze=False)
    for r, (name, f) in enumerate(files.items()):
        z = np.load(f)
        st = [s for s in STAGE_ORDER if f'{s}_Z' in z and s not in LLM_STAGES]
        for c, s in enumerate([st[0], st[len(st) // 2], 'proj', 'llm50']):
            ax = axes[r, c]
            if f'{s}_Z' not in z:
                ax.axis('off')
                continue
            Z, y, acc = z[f'{s}_Z'], z[f'{s}_y'], float(z[f'{s}_acc'])
            for k in np.unique(y):
                ax.scatter(Z[y == k, 0], Z[y == k, 1], s=3, alpha=.5, label=vocab[k])
            ax.set_title(f'{name} | {s} | 6-way acc {acc:.2f}', fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, -1].legend(fontsize=7, markerscale=3, loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------------------------
# QA and flow figures
# ----------------------------------------------------------------------------------------------------------------
def fig6_change_vs_accuracy(T4):
    """VQA accuracy by tercile of the projector's change to the queried instance (first stage -> proj)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    m = T4['mean'] if 'mean' in T4.columns.get_level_values(0) else T4
    for (name, tr), row in m.iterrows():
        if tr.startswith('vision->pool'):
            continue
        ax.plot(range(3), row[['weakened', 'preserved', 'strengthened']].values, marker='o', color=color(name), ls=ls(name),
                label=name)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['weakened', 'preserved', 'strengthened'])
    ax.set_ylabel('VQA accuracy')
    ax.set_title('Projector change of the required instance vs answer accuracy')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def fig7_causal(CAUS):
    order = ['novision', 'color@norm', 'color@proj', 'rand_color@proj', 'hpos@norm', 'hpos@proj', 'rand_hpos@proj']
    names = models_in(CAUS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4), sharey=True)
    for ax, qs in zip(axes, ['color', 'position', 'control']):
        g, w = CAUS[CAUS.qset == qs], 0.8 / max(1, len(names))
        for j, name in enumerate(names):
            v = g[g.model == name].set_index('cond').reindex(order).delta_pp.values
            ax.bar(np.arange(len(order)) + j * w, v, w, color=color(name), alpha=1 if big(name) else .5, label=name)
        ax.set_xticks(np.arange(len(order)) + 0.4)
        ax.set_xticklabels(order, rotation=30, fontsize=8)
        ax.axhline(0, color='k', lw=.8)
        ax.set_title(f'{qs} questions')
        ax.grid(alpha=.3, axis='y')
    axes[0].set_ylabel('Δ accuracy vs no edit (pp)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig10_emergence(CUR):
    """Mean p(gold) and share of questions with gold in the lens top-10, per layer (faded = answered wrongly)."""
    qts = [q for q in ('color', 'name', 'position') if q in set(CUR.qtype)]
    fig, axes = plt.subplots(2, len(qts), figsize=(16, 7), sharex=True, squeeze=False)
    for c, qt in enumerate(qts):
        for (name, ok), g in CUR[CUR.qtype == qt].groupby(['model', 'correct']):
            kw = dict(color=color(name), ls=ls(name), alpha=1 if ok else .35)
            axes[0, c].plot(g.depth, g.p_gold, label=f'{name} correct' if ok else None, **kw)
            axes[1, c].plot(g.depth, g.top10, **kw)
        axes[0, c].set_title(f'{qt}: p(gold) at the answer position')
        axes[1, c].set_title(f'{qt}: gold in top-10')
        axes[1, c].set_xlabel('relative LLM depth')
    for a in axes.flat:
        a.grid(alpha=.3)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle('Answer emergence (solid: answered correctly, faded: answered wrongly)')
    fig.tight_layout()
    return fig


def fig11_cutoff(CUT):
    qts = [q for q in ('color', 'name', 'position') if q in set(CUT.qtype)]
    fig, axes = plt.subplots(1, len(qts), figsize=(16, 4), sharey=True, squeeze=False)
    for ax, qt in zip(axes[0], qts):
        for name in models_in(CUT[CUT.qtype == qt]):
            g = CUT[(CUT.qtype == qt) & (CUT.model == name)]
            ax.plot(np.r_[0, g.cut_depth.values], np.r_[g.acc_novision.iloc[0], g.acc.values], marker='o', ms=3,
                    color=color(name), ls=ls(name), label=name)
            ax.axhline(g.acc_clean.iloc[0], color=color(name), lw=.5, alpha=.5)
        ax.set_title(f'{qt}: accuracy when image tokens are blanked after layer x')
        ax.set_xlabel('relative depth of the cut (0 = no vision)')
        ax.grid(alpha=.3)
    axes[0, 0].set_ylabel('first-token accuracy')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig12_region(REG):
    qts = [q for q in ('color', 'name', 'position') if q in set(REG.qtype)]
    fig, axes = plt.subplots(1, len(qts), figsize=(16, 4), sharey=True, squeeze=False)
    for ax, qt in zip(axes[0], qts):
        g = REG[(REG.qtype == qt) & REG.clean_correct]
        x = np.arange(len(g))
        ax.bar(x - .2, g.dp_target, .4, label='target object ablated', color='#D55E00')
        ax.bar(x + .2, g.dp_random, .4, label='random region, same size', color='0.6')
        ax.set_xticks(x)
        ax.set_xticklabels(g.model, rotation=30, fontsize=7)
        ax.axhline(0, color='k', lw=.8)
        ax.set_title(f'{qt} (questions answered correctly)')
    axes[0, 0].set_ylabel('Δ p(gold answer)')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def funnel_survival(FUN):
    surv = {k: g[FUNNEL].astype(bool).astype(int).cumprod(axis=1).mean() for k, g in FUN.groupby(['model', 'qtype'])}
    return pd.DataFrame(surv).T


def fig13_funnel(FUN):
    surv = funnel_survival(FUN)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
    for ax, qt in zip(axes, ['color', 'name']):
        for name in models_in(FUN):
            if (name, qt) in surv.index:
                ax.plot(range(len(FUNNEL)), surv.loc[(name, qt)].values * 100, marker='o', color=color(name), ls=ls(name),
                        label=name)
        ax.set_xticks(range(len(FUNNEL)))
        ax.set_xticklabels(FUNNEL, rotation=20, fontsize=8)
        ax.set_title(f'{qt} questions: % with the chain intact up to each stage')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('%')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig14_answer_probe(LIN):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, qt in zip(axes, ('color', 'position')):
        sub = LIN[LIN.qtype == qt]
        for name in models_in(sub):
            g = sub[sub.model == name]
            ax.plot(g.depth, g.probe_bal_acc, color=color(name), ls=ls(name), label=f'{name} probe')
            ax.plot(g.depth, g.lens_hit10, color=color(name), ls=':', alpha=.7)
        if len(sub):
            ax.axhline(sub.chance.iloc[0], color='k', lw=.6)
        ax.set_title(f'{qt}: answer decodable at the answer position (solid probe, dotted logit lens)')
        ax.set_xlabel('relative depth')
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig15_modality_gap(GAP):
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    for name in models_in(GAP):
        g = GAP[GAP.model == name]
        for ax, col in zip(axes, ['modality_probe_acc', 'cos_centroids', 'norm_ratio_img_txt']):
            ax.plot(g.depth, g[col], marker='o', ms=3, color=color(name), ls=ls(name), label=name)
            ax.set_title(col)
            ax.grid(alpha=.3)
    axes[2].set_yscale('log')
    axes[0].legend(fontsize=7)
    for a in axes:
        a.set_xlabel('relative depth (0 = LLM input)')
    fig.tight_layout()
    return fig


def fig16_modality_pca(FLOW, figdir):
    """Joint 2-D PCA of image and prompt tokens at four depths, one model per family (needs raw flow tensors)."""
    import torch
    pick = [n for n in ['Qwen2.5-VL-7B', 'InternVL3-8B', 'Gemma-3-12B'] if n in FLOW] or list(FLOW)[:3]
    if not pick:
        return
    fig, axes = plt.subplots(len(pick), 4, figsize=(14, 3.3 * len(pick)), squeeze=False)
    for r, name in enumerate(pick):
        T = FLOW[name][1]
        layers = sorted(T['gap_img'])
        for c, i in enumerate([layers[0], layers[len(layers) // 3], layers[2 * len(layers) // 3], layers[-1]]):
            I, X = T['gap_img'][i].float().flatten(0, 1), T['gap_txt'][i].float().flatten(0, 1)
            Z = torch.cat([I, X])
            Z = Z - Z.mean(0)
            Y2 = Z @ torch.pca_lowrank(Z, q=2, center=False)[2]
            ax = axes[r, c]
            ax.scatter(*Y2[:len(I)].T, s=2, alpha=.4, label='image tokens')
            ax.scatter(*Y2[len(I):].T, s=2, alpha=.4, label='prompt tokens')
            ax.set_title(f"{name} | {'input' if i < 0 else f'layer {i}'}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    savefig(fig, Path(figdir) / 'fig16_modality_pca')
    plt.close(fig)


def fig17_synthesis(RES, CUT, FUN):
    """(a) object / colour decodability relative to the encoder, (b) share of the visual benefit transferred before
    the cut (colour), (c) failure-chain survival (solid colour, dashed name)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    for name in models_in(RES):
        st = stages_of(RES, name)
        for tn, l in (('object', '-'), ('color', '--')):
            r = RES[(RES.model == name) & (RES.task == tn) & (RES.probe == 'linear-pcaw')].set_index('stage').reindex(st).bal_acc
            axes[0].plot(np.linspace(0, 1, len(st)), r.values / r.values[0], ls=l, color=color(name), alpha=1 if big(name) else .5)
    axes[0].axhline(1, color='k', lw=.6)
    axes[0].set_title('(a) decodability relative to the vision encoder\n(solid object, dashed colour)')
    axes[0].set_xlabel('vision encoder  ->  projector  ->  LLM image tokens')
    if CUT is not None:
        for name in models_in(CUT):
            g = CUT[(CUT.qtype == 'color') & (CUT.model == name)]
            axes[1].plot(np.r_[0, g.cut_depth], np.r_[0, g.recovered.clip(-0.2, 1.2)], color=color(name), ls=ls(name), label=name)
        axes[1].legend(fontsize=7)
    axes[1].set_title('(b) share of the visual benefit transferred\nto text positions before the cut (colour questions)')
    axes[1].set_xlabel('relative LLM depth')
    if FUN is not None:
        surv = funnel_survival(FUN)
        for name in models_in(FUN):
            for qt, l in (('color', '-'), ('name', '--')):
                if (name, qt) in surv.index:
                    axes[2].plot(range(len(FUNNEL)), surv.loc[(name, qt)].values, ls=l, marker='o', ms=3, color=color(name),
                                 alpha=1 if big(name) else .5)
        axes[2].set_xticks(range(len(FUNNEL)))
        axes[2].set_xticklabels(['vision', 'projector', 'LLM img', 'answer\nemerges', 'output'], fontsize=8)
    axes[2].set_title('(c) questions with the chain intact up to each stage\n(solid colour, dashed name)')
    for a in axes:
        a.grid(alpha=.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------------------------
def make_all(tables_dir, figures_dir, features_dir=None, obj_vocab=None, show=False):
    """Draw every figure whose input tables exist; returns the list of figure names written."""
    T, out = Path(tables_dir), Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    RES, CUT, FUN = _read(T, 'probe_all'), _read(T, 'vision_cutoff'), _read(T, 'failure_funnel')
    T4 = _read(T, 'table4_instance_level_qa', header=[0, 1], index_col=[0, 1])
    jobs = [('fig2_decodability_by_stage', fig2_decodability, [RES]),
            ('fig2b_probe_agreement', fig2b_probe_agreement, [RES]),
            ('fig3_geometry', fig3_geometry, [_read(T, 'geometry_all')]),
            ('fig4_concept_deltas', fig4_concept_deltas, [_read(T, 'concept_deltas')]),
            ('fig4b_size_stratified', fig4b_size, [_read(T, 'object_size_stratified')]),
            ('fig5_logit_lens', fig5_logit_lens, [_read(T, 'logit_lens')]),
            ('fig6_change_vs_accuracy', fig6_change_vs_accuracy, [T4]),
            ('fig7_causal_erasure', fig7_causal, [_read(T, 'causal_erasure')]),
            ('fig10_answer_emergence', fig10_emergence, [_read(T, 'answer_emergence_curves')]),
            ('fig11_vision_cutoff', fig11_cutoff, [CUT]),
            ('fig12_region_ablation', fig12_region, [_read(T, 'region_ablation')]),
            ('fig13_failure_funnel', fig13_funnel, [FUN]),
            ('fig14_answer_linear_vs_lens', fig14_answer_probe, [_read(T, 'answer_position_probe')]),
            ('fig15_modality_gap', fig15_modality_gap, [_read(T, 'modality_gap')]),
            ('fig17_where_understanding_breaks', fig17_synthesis, [RES, CUT, FUN])]
    if features_dir is not None and obj_vocab is not None:
        jobs.append(('fig9_concept_space_lda', fig9_lda, [features_dir, obj_vocab]))
    done = []
    for fname, fn, args in jobs:
        if args[0] is None:
            continue
        fig = fn(*args)
        if fig is None:
            continue
        savefig(fig, out / fname)
        done.append(fname)
        if show:
            plt.show()
        plt.close(fig)
    return done
