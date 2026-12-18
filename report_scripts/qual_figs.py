"""Qualitative figures for the report, built only from saved run outputs.

usage: python qual_figs.py <projector_analysis dir> <dir with clean GQA images img_<id>-000.png> <out dir>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT, IMGDIR, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Noto Sans CJK JP'], 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42})

MODELS = ['Qwen2.5-VL-3B', 'Qwen2.5-VL-7B', 'InternVL3-2B', 'InternVL3-8B', 'Gemma-3-4B', 'Gemma-3-12B']
AB = {'Qwen2.5-VL-3B': 'QVL-2.5-3B', 'Qwen2.5-VL-7B': 'QVL-2.5-7B', 'InternVL3-2B': 'IVL3-2B', 'InternVL3-8B': 'IVL3-8B',
      'Gemma-3-4B': 'GEM3-4B', 'Gemma-3-12B': 'GEM3-12B'}
FAM = {'Q': '#0072B2', 'I': '#E69F00', 'G': '#CC79A7'}
OK_C, BAD_C = '#b8e186', '#f1b6da'          # PiYG pair, readable for common colour-vision deficiencies
CUT_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
G = 16

FQ = pd.read_pickle(ROOT / 'flow/flow_questions.pkl')
OBJ = pd.read_pickle(ROOT / 'objdf.pkl')
REC = {m: pd.read_csv(ROOT / f'flow/{m}_records.csv', dtype={'question_id': str}) for m in MODELS}


def fam_color(m):
    return FAM[AB[m][0]]


def show_image(ax, iid, q, label_boxes=True):
    im = Image.open(IMGDIR / f'img_{iid}-000.png').convert('RGB').resize((448, 448), Image.BICUBIC)
    ax.imshow(im, extent=(0, 1, 1, 0))
    for k in range(1, G):
        ax.axhline(k / G, color='white', lw=0.25, alpha=0.35)
        ax.axvline(k / G, color='white', lw=0.25, alpha=0.35)
    for c in q.random_cells:
        r_, c_ = divmod(c, G)
        ax.add_patch(patches.Rectangle((c_ / G, r_ / G), 1 / G, 1 / G, fill=False, ec='white', lw=0.9, ls=(0, (2, 1.5))))
    for c in q.target_cells:
        r_, c_ = divmod(c, G)
        ax.add_patch(patches.Rectangle((c_ / G, r_ / G), 1 / G, 1 / G, fc='#00e5ff', alpha=0.45, ec='#00e5ff', lw=0.8))
    if label_boxes:
        for t in q.target_rows:
            o = OBJ.iloc[t]
            ax.add_patch(patches.Rectangle((o.x, o.y), o.w, o.h, fill=False, ec='#ffe000', lw=1.2))
            ax.text(o.x, max(o.y - 0.012, 0.03), o['name'], color='#ffe000', fontsize=6.5, va='bottom', fontweight='bold',
                    bbox=dict(fc='black', ec='none', alpha=0.55, pad=0.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def cell(ax, x, y, w, h, text, ok, fs=7, bold=False):
    ax.add_patch(patches.Rectangle((x, y), w, h, fc=OK_C if ok else BAD_C, ec='white', lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')


def outcome_table(ax, qid):
    cols = [('Answer\n(1st token, p gold)', 'clean'), ('No\nvision', 'novision'), ('Mask\nobject', 'region_target'),
            ('Mask\nrandom', 'region_random')]
    W = [1.45, 1.0, 1.0, 1.0]
    x0 = 0.95
    ax.set_xlim(0, x0 + sum(W))
    ax.set_ylim(len(MODELS) + 2.3, 0)
    ax.axis('off')
    x = x0
    for (h, _), w in zip(cols, W):
        ax.text(x + w / 2, 0.42, h, ha='center', va='center', fontsize=6.4, fontweight='bold', linespacing=1.0)
        x += w
    for i, m in enumerate(MODELS):
        r = REC[m][REC[m].question_id == qid].iloc[0]
        y = 0.9 + i
        ax.text(x0 - 0.06, y + 0.5, AB[m], ha='right', va='center', fontsize=7, color=fam_color(m), fontweight='bold')
        x = x0
        for (h, c), w in zip(cols, W):
            ok = bool(r[f'top1_{c}'])
            if c == 'clean':
                tok = str(r.pred_token).strip() or '?'
                txt = f'"{tok[:9]}"  p={r.p_clean:.2f}'
            else:
                txt = ('✓' if ok else '✗') + f'  p={r[f"p_{c}"]:.2f}'
            cell(ax, x, y, w, 1, txt, ok, fs=6.6)
            x += w


def cut_strip(ax, qid):
    ax.set_xlim(0, len(CUT_FRACS))
    ax.set_ylim(len(MODELS) + 2.3, 0)
    ax.axis('off')
    ax.text(len(CUT_FRACS) / 2, 0.45, 'Vision cut-off at depth x', ha='center', va='center', fontsize=6.8,
            fontweight='bold')
    for i, m in enumerate(MODELS):
        R = REC[m]
        r = R[R.question_id == qid].iloc[0]
        cuts = sorted(int(c[8:]) for c in R.columns if c.startswith('top1_cut'))
        for j, c in enumerate(cuts):
            ok = bool(r[f'top1_cut{c}'])
            ax.add_patch(patches.Rectangle((j, 0.9 + i), 1, 1, fc=OK_C if ok else BAD_C, ec='white', lw=1.2))
    for j, f in enumerate(CUT_FRACS):
        ax.text(j + 0.5, len(MODELS) + 1.25, f'{f:g}', ha='center', va='top', fontsize=6.2)
    ax.text(len(CUT_FRACS) / 2, len(MODELS) + 1.95, 'x = share of layers that see the image\n(0 = first layer only, 1 = all layers)',
            ha='center', va='top', fontsize=6.4)


def case_figure(rows, fname):
    """rows: list of (question_id, panel letter, failure-type title)."""
    n = len(rows)
    fig = plt.figure(figsize=(7.0, 2.45 * n))
    gs = GridSpec(2 * n, 3, figure=fig, width_ratios=[1.0, 2.55, 1.75], height_ratios=[0.2, 1.0] * n, wspace=0.06,
                  hspace=0.05, left=0.005, right=0.995, top=0.995, bottom=0.05)
    for k, (qid, letter, title) in enumerate(rows):
        q = FQ[FQ.question_id == qid].iloc[0]
        h = fig.add_subplot(gs[2 * k, :])
        h.axis('off')
        h.text(0.0, 0.62, f'({letter}) {title}', fontsize=8.2, fontweight='bold', va='bottom', transform=h.transAxes)
        h.text(0.0, 0.05, f'“{q.question}”   gold answer: {q.gold}', fontsize=7.4, va='bottom', style='italic',
               transform=h.transAxes)
        a = fig.add_subplot(gs[2 * k + 1, 0])
        show_image(a, q.image_id, q)
        t = fig.add_subplot(gs[2 * k + 1, 1])
        outcome_table(t, qid)
        s_ = fig.add_subplot(gs[2 * k + 1, 2])
        cut_strip(s_, qid)
    fig.savefig(OUT / f'{fname}.pdf')
    fig.savefig(OUT / f'{fname}.png', dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------
# Figure: four GQA questions (two figures, two rows each)
# ------------------------------------------------------------------------------------------------------------
case_figure([('09580020', 'a', 'Reading the wrong object'),
             ('08581326', 'b', 'Position is read early, the answer can still flip')], 'qual_cases_1')
case_figure([('01904435', 'c', 'Right until the last layers, then the wrong word'),
             ('06906444', 'd', 'Correct without looking')], 'qual_cases_2')

# ------------------------------------------------------------------------------------------------------------
# Figure: layer-by-layer logit lens at the answer position (replaces the old qualitative table)
# ------------------------------------------------------------------------------------------------------------
GR = pd.read_csv(ROOT / 'tables/gradual_output_examples.csv')
QS = [('Which color are the scissors?', 'red'), ('Which color is the scarf?', 'white'),
      ('What color is the dress?', 'orange'), ('The beet that is not rotten has what color?', 'red')]
blocks = [(q, g, GR[GR.question == q]) for q, g in QS]
n_rows = sum(len(b[2]) for b in blocks)
fig, ax = plt.subplots(figsize=(7.0, 0.205 * (n_rows + 2.2 * len(blocks)) + 0.55))
NC = 10
x0, cw = 1.45, 0.56
ax.set_xlim(0, x0 + NC * cw + 0.75)
y = 0.0
norm = lambda s: re.sub(r'[^a-z]', '', str(s).lower())
cmap = matplotlib.colormaps['Greens']
RELATED = {'red', 'white', 'black', 'gray', 'grey', 'yellow', 'brown', 'purple', 'orange', 'blue', 'green', 'pink',
           'beige', 'silver', 'dark', 'color', '红色', '白色', '灰色', '红', '白', '绿色', '棕色', '蓝色'}
for q, gold, b in blocks:
    ax.text(0, y + 0.55, f'“{q}”   gold: {gold}', fontsize=7.4, fontweight='bold', va='center')
    y += 1.15
    b = b.set_index('model').reindex([m for m in MODELS if m in set(b.model)]).reset_index()
    for _, r in b.iterrows():
        layers = sorted([c for c in GR.columns if c.startswith('L') and isinstance(r[c], str)], key=lambda c: int(c[1:]))
        ax.text(x0 - 0.06, y + 0.5, AB[r.model], ha='right', va='center', fontsize=6.8, color=fam_color(r.model),
                fontweight='bold')
        for j, c in enumerate(layers):
            toks, p = r[c].rsplit('(p_gold=', 1)
            p = float(p.strip(') '))
            top1 = toks.split(' | ')[0].strip()
            show = top1 if norm(top1) in RELATED or top1 in RELATED else '·'
            ax.add_patch(patches.Rectangle((x0 + j * cw, y), cw, 1, fc=cmap(0.08 + 0.8 * p), ec='white', lw=0.8))
            if norm(top1) == norm(gold):
                ax.add_patch(patches.Rectangle((x0 + j * cw + 0.02, y + 0.06), cw - 0.04, 0.88, fill=False, ec='black', lw=1.0))
            ax.text(x0 + j * cw + cw / 2, y + 0.5, show or '∅', ha='center', va='center', fontsize=5.6,
                    color='white' if p > 0.6 else 'black')
        ok = bool(r.correct)
        ax.add_patch(patches.Rectangle((x0 + NC * cw + 0.08, y), 0.62, 1, fc=OK_C if ok else BAD_C, ec='white', lw=0.8))
        ax.text(x0 + NC * cw + 0.39, y + 0.5, str(r.final)[:7], ha='center', va='center', fontsize=6.2)
        y += 1
    y += 0.35
ax.text(x0 + NC * cw / 2, -0.55, 'top-1 logit-lens token at ten evenly spaced layers, first → last', ha='center', fontsize=6.6, fontweight='bold')
ax.text(x0 + NC * cw + 0.39, -0.55, 'output', ha='center', fontsize=6.6, fontweight='bold')
ax.set_ylim(y, -1.0)
ax.axis('off')
fig.savefig(OUT / 'qual_lens_strips.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT / 'qual_lens_strips.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
plt.close(fig)

# ------------------------------------------------------------------------------------------------------------
# Figure: sub-token objects and the 16x16 token grid (pooling)
# ------------------------------------------------------------------------------------------------------------
iid = '2412053'
o = OBJ[OBJ.image_id == iid].copy()
o['tok'] = o.area * 256
SUMMARY = {   # label-level probe summaries (encoder -> projector output, |delta log-odds| > 1), from the notebook's explain()
    'GEM3-4B': {'less': ['car', 'head', 'blue (hat)', 'blue (jeans)', 'green (grass)', 'green (tree)'],
                'more': ['dirt', 'hat', 'house', 'tree']},
    'IVL3-2B': {'less': ['dirt', 'hat', 'shirt'], 'more': ['jeans']},
    'QVL-2.5-3B': {'less': ['car', 'grass', 'hat', 'head', 'jeans', 'man', 'shirt', 'tree', 'woman'], 'more': ['blue (hat)']},
}


def size_range(label):
    name = re.sub(r'^\w+ \((\w+)\)$', r'\1', label)
    s = o[o.name == name].tok
    if not len(s):
        return ''
    return f'{s.min():.2f}' if len(s) == 1 else f'{s.min():.2f}–{s.max():.1f}'


fig = plt.figure(figsize=(7.0, 2.75))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.1, 1.35], wspace=0.08, left=0.005, right=0.995, top=0.86, bottom=0.02)
a = fig.add_subplot(gs[0])
im = Image.open(IMGDIR / f'img_{iid}-000.png').convert('RGB').resize((448, 448), Image.BICUBIC)
a.imshow(im, extent=(0, 1, 1, 0))
for k in range(1, G):
    a.axhline(k / G, color='white', lw=0.3, alpha=0.5)
    a.axvline(k / G, color='white', lw=0.3, alpha=0.5)
small = o[(o.tok < 1) & o.name.isin(['car', 'head', 'hat', 'frisbee'])]
for _, s in small.iterrows():
    a.add_patch(patches.Rectangle((s.x, s.y), s.w, s.h, fill=False, ec='#ffe000', lw=1.0))
zx, zy, zs = 0.19, 0.355, 0.33                 # zoom window on the cars / hat / head row
a.add_patch(patches.Rectangle((zx, zy), zs, zs * 0.5, fill=False, ec='#00e5ff', lw=1.2))
a.set_xticks([])
a.set_yticks([])
a.set_title('Objects under one token (yellow),\n16×16 LLM token grid', fontsize=6.8)
z = fig.add_subplot(gs[1])
z.imshow(im, extent=(0, 1, 1, 0))
for k in range(0, 4 * G + 1):          # 64x64 encoder patches (faint) and 16x16 pooled cells (white)
    z.axhline(k / (4 * G), color='white', lw=0.25 if k % 4 else 0.9, alpha=0.35 if k % 4 else 0.9)
    z.axvline(k / (4 * G), color='white', lw=0.25 if k % 4 else 0.9, alpha=0.35 if k % 4 else 0.9)
inzoom = small[(small.x >= zx) & (small.x <= zx + zs) & (small.y >= zy) & (small.y + small.h <= zy + zs * 0.5)].sort_values('x')
for _, s in small.iterrows():
    z.add_patch(patches.Rectangle((s.x, s.y), s.w, s.h, fill=False, ec='#ffe000', lw=1.2))
for k, (_, s) in enumerate(inzoom.iterrows()):       # alternate label side so neighbouring boxes stay readable
    above = s['name'] == 'car' and (inzoom[inzoom.name == 'car'].x < s.x).sum() == 1
    z.text(s.x + s.w / 2, (s.y - 0.004) if above else (s.y + s.h + 0.004), f'{s["name"]} {s.tok:.2f}',
           color='#ffe000', fontsize=5.6, ha='center', va='bottom' if above else 'top', fontweight='bold', clip_on=True,
           bbox=dict(fc='black', ec='none', alpha=0.6, pad=0.4))
z.set_xlim(zx, zx + zs)
z.set_ylim(zy + zs * 0.5, zy)
z.set_xticks([])
z.set_yticks([])
z.set_title('Zoom (cyan): GEM3 averages each 4×4\nblock of encoder patches into one token', fontsize=6.8)
for sp in z.spines.values():
    sp.set_edgecolor('#00e5ff')
    sp.set_linewidth(1.2)
t = fig.add_subplot(gs[2])
t.axis('off')
labels = sorted({l for d in SUMMARY.values() for k in d.values() for l in k},
                key=lambda l: o[o.name == re.sub(r'^\w+ \((\w+)\)$', r'\1', l)].tok.min())
cols3 = ['QVL-2.5-3B', 'IVL3-2B', 'GEM3-4B']
rh, x_lab, x_sz, x_c, cw3 = 1.0, 0.0, 1.95, 3.0, 1.1
t.set_xlim(0, x_c + 3 * cw3 + 0.05)
t.set_ylim(len(labels) + 1.4, -0.2)
t.text(x_lab, 0.55, 'label', fontsize=6.3, fontweight='bold', va='center')
t.text(x_sz + 0.5, 0.55, 'size\n(tokens)', fontsize=6.0, linespacing=1.0, fontweight='bold', va='center', ha='center')
for j, m in enumerate(cols3):
    t.text(x_c + (j + 0.5) * cw3, 0.55, '\n'.join(m.rsplit('-', 1)),
           fontsize=6.0, linespacing=1.0, fontweight='bold', va='center', ha='center', color=FAM[m[0]])
for i, l in enumerate(labels):
    y = 1.1 + i
    t.text(x_lab, y + 0.5, l, fontsize=6.0, va='center')
    t.text(x_sz + 0.5, y + 0.5, size_range(l), fontsize=5.8, va='center', ha='center')
    for j, m in enumerate(cols3):
        d = SUMMARY[m]
        kind = 'less' if l in d['less'] else ('more' if l in d['more'] else None)
        fc = BAD_C if kind == 'less' else OK_C if kind == 'more' else '#f2f2f2'
        t.add_patch(patches.Rectangle((x_c + j * cw3, y), cw3, rh, fc=fc, ec='white', lw=0.9))
        if kind:
            t.text(x_c + (j + 0.5) * cw3, y + 0.5, 'weaker' if kind == 'less' else 'stronger', fontsize=5.4,
                   va='center', ha='center')
t.set_title('Labels whose probe log-odds move by more than 1,\nvision encoder → projector output', fontsize=6.8)
fig.savefig(OUT / 'qual_pooling.pdf')
fig.savefig(OUT / 'qual_pooling.png', dpi=200)
plt.close(fig)
print('done')
