"""GQA data: download, scene-graph tables, concept vocabularies, probe tasks, question sets and answer scoring.

Everything here is model-independent. ``prepare(cfg)`` builds (or reloads from ``out_dir``) a ``GQAData`` object
that the other modules share:

* ``objdf``  one row per annotated object (normalised box, name, attribute set, split)
* ``reldf``  one row per relation edge between two kept objects
* ``tasks``  probe tasks (object / colour / material / size / state / hrel / vrel / srel) as row indices + labels

Scene graphs come from the GQA release (val split, because test-dev has no public scene graphs). Images and
question programs come from the ``lmms-lab-encoder/GQA`` parquet mirror on the Hugging Face Hub.
"""
import json
import random
import re
import string
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------------------------
# Concept vocabularies
# ----------------------------------------------------------------------------------------------------------------
ATTR_SYN = {'grey': 'gray', 'wood': 'wooden', 'metallic': 'metal', 'big': 'large', 'little': 'small'}
ATTR_FAMILIES = {
    'color': ['white', 'black', 'blue', 'green', 'red', 'brown', 'yellow', 'gray', 'orange', 'pink', 'purple',
              'silver', 'tan', 'beige', 'gold', 'dark brown', 'light blue', 'dark blue', 'maroon', 'khaki',
              'cream colored', 'navy'],
    'material': ['wooden', 'metal', 'glass', 'plastic', 'brick', 'concrete', 'stone', 'leather', 'wicker',
                 'porcelain', 'ceramic', 'paper', 'cardboard', 'marble', 'steel', 'denim', 'cotton'],
    'size': ['large', 'small', 'tall', 'short', 'long', 'tiny', 'huge', 'giant'],
    'state': ['standing', 'sitting', 'walking', 'parked', 'lying', 'running', 'open', 'closed', 'empty',
              'hanging', 'flying', 'playing', 'smiling'],
}
H_REL = {'to the left of': 0, 'to the right of': 1}
V_REL = {'above': 0, 'below': 1, 'under': 1}
POS_TASKS = {'hpos': {'ctype': 'position', 'classes': ['col q1', 'col q2', 'col q3', 'col q4']},
             'vpos': {'ctype': 'position', 'classes': ['row q1', 'row q2', 'row q3', 'row q4']}}

# ----------------------------------------------------------------------------------------------------------------
# Prompting and scoring (identical to Experiment 0)
# ----------------------------------------------------------------------------------------------------------------
DIRECT = """Answer the visual question using only the image. Return only the shortest correct answer (usually one or a few words). Do not explain.

Question: {question}"""
_NUM = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7',
        'eight': '8', 'nine': '9', 'ten': '10'}
_ART, _PUN = {'a', 'an', 'the'}, set(string.punctuation)


def normalize_answer(x):
    """GQA-style normalisation: lower-case, strip 'the answer is', articles, punctuation; spell numbers as digits."""
    x = str(x).strip().lower()
    x = re.sub(r'^(the\s+)?answer\s+(is|would be)\s*[:\-]?\s*', '', x, flags=re.I)
    x = re.sub(r'^answer\s*[:\-]\s*', '', x, flags=re.I)
    out = []
    for t in [_NUM.get(t, t) for t in x.split()]:
        t = ''.join(ch for ch in t if ch not in _PUN)
        if t and t not in _ART:
            out.append(t)
    return ' '.join(out).strip()


def first_line(raw):
    lines = [z.strip() for z in str(raw).splitlines() if z.strip()]
    return lines[0] if lines else ''


def contains(pred, gold):
    """1 if the normalised gold answer appears as a whole phrase inside the normalised prediction."""
    p, g = f' {normalize_answer(pred)} ', normalize_answer(gold)
    return int(bool(g) and f' {g} ' in p)


def first_present(cols, cands):
    return next((x for x in cands if x in cols), None)


# ----------------------------------------------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------------------------------------------
def load_hf_config(cfg, name):
    """One config of the GQA parquet mirror (e.g. 'val_balanced_images') as a HF Dataset, cached under hf_cache."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    snap = snapshot_download(repo_id=cfg.dataset_id, repo_type='dataset', allow_patterns=[f'{name}/*.parquet'],
                             cache_dir=str(cfg.paths.hf_cache / 'hub'))
    files = sorted((Path(snap) / name).glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'no parquet files for {name} in {cfg.dataset_id}')
    split = name.split('_', 1)[0]
    return load_dataset('parquet', name=name, data_files={split: [str(f) for f in files]}, split=split,
                        cache_dir=str(cfg.paths.hf_cache / 'datasets'))


def download_scene_graphs(cfg):
    """Fetch GQA sceneGraphs.zip once and extract val_sceneGraphs.json into data_dir."""
    d = cfg.paths.data_dir / 'gqa_sg'
    d.mkdir(parents=True, exist_ok=True)
    f = next(d.rglob('val_sceneGraphs.json'), None)
    if f is None:
        z = d / 'sceneGraphs.zip'
        if not z.exists():
            print('downloading', cfg.scene_graph_url)
            urllib.request.urlretrieve(cfg.scene_graph_url, z)
        with zipfile.ZipFile(z) as zz:
            zz.extract(next(n for n in zz.namelist() if n.endswith('val_sceneGraphs.json')), d)
        f = next(d.rglob('val_sceneGraphs.json'))
    return f


class ImageStore:
    """Lazy id -> PIL image lookup over one GQA image config ('val_balanced_images' or 'testdev_balanced_images')."""
    def __init__(self, cfg, name):
        self.cfg, self.name, self.ds, self.index = cfg, name, None, None

    def _load(self):
        if self.ds is None:
            self.ds = load_hf_config(self.cfg, self.name)
            self.id_col = first_present(self.ds.column_names, ['id', 'imageId', 'image_id'])
            self.img_col = first_present(self.ds.column_names, ['image', 'img'])
            self.index = {str(x): i for i, x in enumerate(self.ds[self.id_col])}

    def ids(self):
        self._load()
        return list(self.index)

    def __call__(self, iid, side=None):
        from PIL import Image
        self._load()
        im = self.ds[self.index[str(iid)]][self.img_col]
        im = (im if isinstance(im, Image.Image) else Image.open(im)).convert('RGB')
        return im.resize((side, side), Image.BICUBIC) if side else im


# ----------------------------------------------------------------------------------------------------------------
# Scene graphs -> tables -> vocabularies -> probe tasks
# ----------------------------------------------------------------------------------------------------------------
def make_split(sel, cfg):
    """Image-level split in SEL order: first test_frac -> test, next val_frac of the rest -> val, rest -> train."""
    n_te = int(cfg.data.test_frac * len(sel))
    n_va = int(cfg.data.val_frac * (len(sel) - n_te))
    return {iid: ('test' if i < n_te else 'val' if i < n_te + n_va else 'train') for i, iid in enumerate(sel)}


def build_tables(sg, sel, split, max_obj):
    """Scene graphs -> objdf (normalised xywh boxes, attribute sets) and reldf (edges between kept objects)."""
    orows, rrows = [], []
    for ii, iid in enumerate(sel):
        g = sg[iid]
        W, H = float(g['width']), float(g['height'])
        objs = [(k, o) for k, o in g['objects'].items() if o['w'] > 1 and o['h'] > 1][:max_obj]
        keep = {k for k, _ in objs}
        for k, o in objs:
            x0, y0 = max(0., o['x'] / W), max(0., o['y'] / H)
            x1, y1 = min(1., (o['x'] + o['w']) / W), min(1., (o['y'] + o['h']) / H)
            attrs = tuple(sorted({ATTR_SYN.get(a, a) for a in o.get('attributes', [])}))
            orows.append(dict(img_idx=ii, image_id=iid, obj_id=k, name=o['name'], attr_set=attrs,
                              x=x0, y=y0, w=max(x1 - x0, 1e-3), h=max(y1 - y0, 1e-3), split=split[iid]))
            for r in o.get('relations', []):
                if r['object'] in keep:
                    rrows.append(dict(img_idx=ii, subj=k, obj=r['object'], rel=r['name']))
    objdf = pd.DataFrame(orows)
    objdf['row'] = np.arange(len(objdf))
    objdf['area'] = objdf.w * objdf.h
    key2row = {(i, k): r for i, k, r in zip(objdf.img_idx, objdf.obj_id, objdf.row)}
    reldf = pd.DataFrame(rrows).drop_duplicates()
    reldf['s_row'] = [key2row[(i, s)] for i, s in zip(reldf.img_idx, reldf.subj)]
    reldf['o_row'] = [key2row[(i, o)] for i, o in zip(reldf.img_idx, reldf.obj)]
    reldf['split'] = objdf.split.values[reldf.s_row.values]
    return objdf, reldf.reset_index(drop=True)


def build_vocab(objdf, reldf, c):
    """Concept vocabularies from TRAIN images only: objects, attribute families with >= 2 values, semantic relations."""
    tr = objdf[objdf.split == 'train']
    obj_vocab = [n for n, k in tr.name.value_counts().items() if k >= c.min_count_obj][:c.top_obj]
    ac = Counter(a for t in tr.attr_set for a in t)
    attr_vocab = {f: [a for a in v if ac[a] >= c.min_count_attr] for f, v in ATTR_FAMILIES.items()}
    attr_vocab = {f: v for f, v in attr_vocab.items() if len(v) >= 2}
    rc = reldf[reldf.split == 'train'].rel.value_counts()
    srel = [r for r, k in rc.items() if k >= c.min_count_rel and r not in H_REL and r not in V_REL][:20]
    return obj_vocab, attr_vocab, srel


def build_tasks(objdf, reldf, obj_vocab, attr_vocab, srel_vocab):
    """Probe tasks. unit='obj': rows index objdf; unit='pair': (s, o) index objdf. y are class indices.
    Objects / pairs with zero or several labels in a family are dropped (single-label tasks)."""
    T = {}
    m = objdf.name.isin(obj_vocab).values
    T['object'] = dict(unit='obj', ctype='object', rows=objdf.row.values[m],
                       y=np.array([obj_vocab.index(n) for n in objdf.name.values[m]]), classes=list(obj_vocab))
    for fam, voc in attr_vocab.items():
        lab = [[a for a in t if a in voc] for t in objdf.attr_set]
        m = np.array([len(l) == 1 for l in lab])
        T[fam] = dict(unit='obj', ctype='attribute', rows=objdf.row.values[m],
                      y=np.array([voc.index(l[0]) for l, k in zip(lab, m) if k]), classes=list(voc))
    pairs = reldf.groupby(['s_row', 'o_row']).rel.apply(set).reset_index()

    def dir_task(mapping, classes):
        lab = [{mapping[r] for r in rs if r in mapping} for rs in pairs.rel]
        m = np.array([len(l) == 1 for l in lab])
        return dict(unit='pair', ctype='relation', s=pairs.s_row.values[m], o=pairs.o_row.values[m],
                    y=np.array([next(iter(l)) for l, k in zip(lab, m) if k]), classes=classes)
    T['hrel'] = dir_task(H_REL, ['left of', 'right of'])
    T['vrel'] = dir_task(V_REL, ['above', 'below'])
    lab = [[r for r in rs if r in srel_vocab] for rs in pairs.rel]
    m = np.array([len(l) == 1 for l in lab])
    T['srel'] = dict(unit='pair', ctype='relation', s=pairs.s_row.values[m], o=pairs.o_row.values[m],
                     y=np.array([srel_vocab.index(l[0]) for l, k in zip(lab, m) if k]), classes=list(srel_vocab))
    for t in T.values():
        t['split'] = objdf.split.values[t['rows'] if t['unit'] == 'obj' else t['s']]
    keep = {k: t for k, t in T.items() if (t['split'] == 'train').sum() >= 30 and (t['split'] == 'test').sum() >= 10
            and len(set(t['y'])) >= 2}
    if len(keep) < len(T):
        print('dropping tasks with too little data:', sorted(set(T) - set(keep)))
    return keep


def region_mask(boxes, g):
    """(n, 4) normalised xywh boxes -> (n, g*g) row-normalised weights over the token cells whose centre lies inside
    the box. A box smaller than a cell falls back to the cell containing its centre."""
    import torch
    b = torch.as_tensor(np.asarray(boxes), dtype=torch.float32)
    c = (torch.arange(g, dtype=torch.float32) + 0.5) / g
    x0, y0, w, h = b[:, 0:1, None], b[:, 1:2, None], b[:, 2:3, None], b[:, 3:4, None]
    inside = ((c.view(1, 1, g) >= x0) & (c.view(1, 1, g) <= x0 + w)
              & (c.view(1, g, 1) >= y0) & (c.view(1, g, 1) <= y0 + h)).reshape(len(b), -1).float()
    empty = inside.sum(1) == 0
    if empty.any():
        cy = ((b[empty, 1] + b[empty, 3] / 2) * g).long().clamp(0, g - 1)
        cx = ((b[empty, 0] + b[empty, 2] / 2) * g).long().clamp(0, g - 1)
        inside[empty.nonzero().squeeze(1), cy * g + cx] = 1.
    return inside / inside.sum(1, keepdim=True)


class GQAData:
    """Shared, model-independent state: selected images, split, tables, vocabularies, tasks and image access."""
    def __init__(self, cfg, sel, objdf, reldf, obj_vocab, attr_vocab, srel_vocab):
        self.cfg, self.sel, self.split = cfg, sel, make_split(sel, cfg)
        self.objdf, self.reldf = objdf, reldf
        self.obj_vocab, self.attr_vocab, self.srel_vocab = obj_vocab, attr_vocab, srel_vocab
        self.key2row = {(i, k): r for i, k, r in zip(objdf.img_idx, objdf.obj_id, objdf.row)}
        self.tasks = build_tasks(objdf, reldf, obj_vocab, attr_vocab, srel_vocab)
        self.box = objdf[['x', 'y', 'w', 'h']].values.astype(np.float32)
        self.img_rows = objdf.groupby('img_idx').row.apply(np.array).to_dict()
        self.lens_words = list(obj_vocab) + [a for f in ['color', 'material'] if f in attr_vocab for a in attr_vocab[f]]
        self.val_image = ImageStore(cfg, 'val_balanced_images')
        self.testdev_image = ImageStore(cfg, 'testdev_balanced_images')
        self._instr = {}

    def instructions(self, split):
        """'val' or 'testdev' balanced question programs (HF Dataset), loaded once."""
        if split not in self._instr:
            self._instr[split] = load_hf_config(self.cfg, f'{split}_balanced_instructions')
        return self._instr[split]

    def probe_tasks(self):
        return [t for t in ['object'] + list(self.attr_vocab) + ['hrel', 'vrel', 'srel'] if t in self.tasks]

    def task_info(self, name):
        return self.tasks[name] if name in self.tasks else POS_TASKS[name]

    # ---- model-free baseline features (shortcut controls) ----
    def box_feats(self, rows):
        x, y, w, h = self.box[rows].T
        return np.stack([x, y, w, h, x + w / 2, y + h / 2, np.log(w * h), np.log(w / h)], 1)

    def pair_box_feats(self, s, o):
        a, b = self.box_feats(s), self.box_feats(o)
        return np.concatenate([a, b, a[:, 4:6] - b[:, 4:6], a[:, 6:7] - b[:, 6:7]], 1)

    def name_onehot(self, rows):
        V = self.obj_vocab
        idx = np.array([V.index(n) if n in V else len(V) for n in self.objdf.name.values[rows]], dtype=int)
        return np.eye(len(V) + 1, dtype=np.float32)[idx]

    def summary(self):
        return pd.DataFrame({k: {'n': len(t['y']), 'classes': len(t['classes']), 'train': int((t['split'] == 'train').sum()),
                                 'test': int((t['split'] == 'test').sum())} for k, t in self.tasks.items()}).T


def prepare(cfg, rebuild=False):
    """Build GQAData from scene graphs, or reload objdf.pkl / reldf.pkl / vocab.json written by an earlier run."""
    out = cfg.paths.out_dir
    f_obj, f_rel, f_voc = out / 'objdf.pkl', out / 'reldf.pkl', out / 'vocab.json'
    if not rebuild and f_obj.exists() and f_rel.exists() and f_voc.exists():
        v = json.load(open(f_voc))
        if len(v['SEL']) == cfg.data.n_images:
            return GQAData(cfg, v['SEL'], pd.read_pickle(f_obj), pd.read_pickle(f_rel),
                           v['OBJ_VOCAB'], v['ATTR_VOCAB'], v['SREL_VOCAB'])
        print('cached tables were built for a different n_images; rebuilding')
    sg = json.load(open(download_scene_graphs(cfg)))
    images = ImageStore(cfg, 'val_balanced_images')
    common = sorted(set(sg) & set(images.ids()))
    random.Random(cfg.seed).shuffle(common)
    sel = common[:cfg.data.n_images]
    split = make_split(sel, cfg)
    print('images with scene graph + pixels:', len(common), '| selected:', len(sel), Counter(split.values()))
    # scene-graph coordinates must refer to the pixels we load
    mism = [i for i in sel[:50] if abs(images(i).size[0] / images(i).size[1] - sg[i]['width'] / sg[i]['height']) > 0.02]
    print('aspect-ratio mismatches in the first 50 images:', len(mism))
    objdf, reldf = build_tables(sg, sel, split, cfg.data.max_obj_per_img)
    vocab = build_vocab(objdf, reldf, cfg.data)
    objdf.to_pickle(f_obj)
    reldf.to_pickle(f_rel)
    json.dump({'OBJ_VOCAB': vocab[0], 'ATTR_VOCAB': vocab[1], 'SREL_VOCAB': vocab[2], 'SEL': sel}, open(f_voc, 'w'))
    return GQAData(cfg, sel, objdf, reldf, *vocab)


# ----------------------------------------------------------------------------------------------------------------
# GQA question programs -> required concepts
# ----------------------------------------------------------------------------------------------------------------
def parse_program(sem, gold, families):
    """Walk a GQA semantic program and collect object names, (family, value) attributes, relations, and whether the
    question involves horizontal position."""
    objs, attrs, rels, hposq = set(), set(), set(), False
    for op in sem:
        o, a = op['operation'], (op['argument'] or '')
        if 'hposition' in o or 'hposition' in a:
            hposq = True
        if o == 'select':
            n = re.sub(r'\s*\(.*\)\s*$', '', a).strip()
            if n and n != 'scene':
                objs.add(n)
        elif o.startswith('relate') or o in ('verify rel', 'choose rel'):
            parts = [p.strip() for p in a.split(',')]
            if len(parts) >= 2:
                if parts[0] and parts[0] != '_':
                    objs.add(parts[0])
                rels.update(r.strip() for r in parts[1].split('|'))
        elif o.startswith(('filter', 'verify', 'choose')):
            fam = o.split(' ', 1)[1] if ' ' in o else None
            for v in re.sub(r'not\((.*)\)', r'\1', a).split('|'):
                if v.strip():
                    attrs.add((fam, ATTR_SYN.get(v.strip(), v.strip())))
        elif o == 'query':
            if a in families:
                attrs.add((a, ATTR_SYN.get(str(gold), str(gold))))
            elif a == 'name':
                objs.add(str(gold))
    return objs, attrs, rels, hposq


def required_concepts(data, sem, gold):
    """Probe-concept keys a question needs: ('object', name), (family, value), ('srel', rel) or ('task', hrel/vrel/hpos)."""
    objs, attrs, rels, hposq = parse_program(sem, gold, set(data.attr_vocab))
    keys = [('object', o) for o in objs if o in data.obj_vocab]
    for fam, v in attrs:
        fams = [fam] if fam in data.attr_vocab else [f for f, voc in data.attr_vocab.items() if v in voc]
        keys += [(f, v) for f in fams if v in data.attr_vocab[f]]
    for r in rels:
        if r in H_REL:
            keys.append(('task', 'hrel'))
        elif r in V_REL:
            keys.append(('task', 'vrel'))
        elif r in data.srel_vocab:
            keys.append(('srel', r))
    if hposq:
        keys.append(('task', 'hpos'))
    return sorted(set(keys))


def _object_ids(sem):
    """Scene-graph object ids referenced in a program, in order of appearance."""
    return list(dict.fromkeys(x.strip() for o in sem for g in re.findall(r'\(([\d,\s]+)\)', o['argument'] or '')
                              for x in g.split(',') if x.strip()))


# ----------------------------------------------------------------------------------------------------------------
# Question sets
# ----------------------------------------------------------------------------------------------------------------
def causal_question_sets(cfg, data):
    """Test-dev questions for the erasure run: colour-attribute, horizontal-position and control (obj/cat, no colour or
    position) sets, n_causal each."""
    ti = data.instructions('testdev')
    df = pd.DataFrame({'question_id': [str(x) for x in ti['id']], 'image_id': [str(x) for x in ti['imageId']],
                       'question': ti['question'], 'gold': [str(a) for a in ti['answer']],
                       'sem': ti['semanticStr'], 'sem_type': [t['semantic'] for t in ti['types']]})
    sem = df.sem.astype('string')
    sets = {'color': df[sem.str.contains('color', na=False) & df.sem_type.eq('attr')],
            'position': df[sem.str.contains(r'hposition|to the left of|to the right of', na=False)],
            'control': df[df.sem_type.isin(['obj', 'cat']) & sem.notna()
                          & ~sem.str.contains(r'color|hposition|left|right', na=False)]}
    sets = {k: v.sample(min(cfg.qa.n_causal, len(v)), random_state=cfg.seed) for k, v in sets.items()}
    return pd.concat([v.assign(qset=k) for k, v in sets.items()], ignore_index=True)


def val_question_set(cfg, data):
    """Val questions on probe-TEST images, with the objdf rows each one refers to (instance-level analysis)."""
    vi = data.instructions('val')
    test_ids = {i for i in data.sel if data.split[i] == 'test'}
    img_idx = {iid: i for i, iid in enumerate(data.sel)}
    sub = vi.select([i for i, iid in enumerate(vi['imageId']) if str(iid) in test_ids])
    rows = []
    for r in sub:
        ii = img_idx[str(r['imageId'])]
        objrows = [data.key2row[(ii, k)] for k in _object_ids(r['semantic']) if (ii, k) in data.key2row]
        if not objrows:
            continue
        _, attrs, _, _ = parse_program(r['semantic'], r['answer'], set(data.attr_vocab))
        rows.append({'question_id': str(r['id']), 'image_id': str(r['imageId']), 'question': r['question'],
                     'gold': str(r['answer']), 'sem_type': r['types']['semantic'],
                     'struct_type': r['types']['structural'], 'obj_rows': objrows,
                     'needs_color': any(f == 'color' or v in data.attr_vocab.get('color', []) for f, v in attrs)})
    V = pd.DataFrame(rows)
    return V.sample(min(cfg.qa.n_valqa, len(V)), random_state=cfg.seed).reset_index(drop=True)


def flow_question_set(cfg, data):
    """Val questions on probe-TEST images for the information-flow run, n_per_type of each type:
    color ('What color is the X?', gold = X's single colour label), name ('What is the man holding?', gold = the
    queried object's name) and position (left/right). Each gets target token cells and an equal-size random region."""
    f = cfg.dirs.flow / 'flow_questions.pkl'
    if f.exists():
        return pd.read_pickle(f)
    G = cfg.image.grid
    vi = data.instructions('val')
    test_ids = {i for i in data.sel if data.split[i] == 'test'}
    img_idx = {iid: i for i, iid in enumerate(data.sel)}
    sub = vi.select([i for i, iid in enumerate(vi['imageId']) if str(iid) in test_ids])
    ct = data.tasks.get('color')
    row2col = dict(zip(ct['rows'], ct['y'])) if ct else {}
    rows = []
    for r in sub:
        sem = r['semantic']
        op, arg = sem[-1]['operation'], (sem[-1]['argument'] or '')
        gold = str(r['answer']).strip().lower()
        if op == 'query' and arg == 'color':
            qt = 'color'
        elif op == 'query' and arg == 'name':
            qt = 'name'
        elif (op == 'choose rel' and 'to the left of' in arg and 'to the right of' in arg) or op == 'choose hposition':
            qt = 'position'
        else:
            continue
        ii = img_idx[str(r['imageId'])]
        ids = _object_ids(sem)
        if not ids:
            continue
        trow = [data.key2row[(ii, k)] for k in (ids[-1:] if qt in ('color', 'name') else ids) if (ii, k) in data.key2row]
        if not trow:
            continue
        if qt == 'color' and (trow[0] not in row2col
                              or data.attr_vocab['color'][row2col[trow[0]]] != ATTR_SYN.get(gold, gold)):
            continue
        if qt == 'name' and (gold not in data.obj_vocab or data.objdf.name.values[trow[0]] != gold):
            continue
        if qt == 'position' and gold not in ('left', 'right'):
            continue
        cells = np.unique(np.concatenate([region_mask(data.box[[x]], G)[0].nonzero().squeeze(1).numpy() for x in trow]))
        comp = np.setdiff1d(np.arange(G * G), cells)
        if len(comp) < len(cells):
            continue
        rcells = np.random.default_rng(int(trow[0])).choice(comp, len(cells), replace=False)
        rows.append(dict(question_id=str(r['id']), image_id=str(r['imageId']), question=r['question'], gold=gold,
                         qtype=qt, target_rows=trow, target_cells=cells.tolist(), random_cells=sorted(rcells.tolist()),
                         n_cells=len(cells), sem_type=r['types']['semantic'], struct_type=r['types']['structural']))
    FQ = pd.DataFrame(rows)
    FQ = pd.concat([g.sample(min(cfg.flow.n_per_type, len(g)), random_state=cfg.seed)
                    for _, g in FQ.groupby('qtype')]).reset_index(drop=True)
    FQ.to_pickle(f)
    return FQ
