"""Feature extraction: one pass per model over the selected GQA images, saved as resumable shards.

Per image and stage this stores:

* ``obj``   region-pooled features of every annotated object (mean over the token cells inside its box), for every
            projector stage and the two LLM probe layers (llm25, llm50)
* ``geom``  24 random token cells (same cells for every model) for geometry and position (hpos / vpos) probes
* ``tb``    up to 2 cells inside each object at the projector norm and output, for fitting LEACE erasers
* ``lens_rank`` / ``lens_top``  logit-lens ranks of each object's name, its colour / material words and a
            wrong-name control, read at the projector output and at evenly spaced LLM layers

Shards live in ``out_dir/features/<model>/shard_XXX.pt`` with a ``meta.json`` (stages, dims, layer indices,
orientation check). ``load_features`` concatenates them.
"""
import json
import math
from collections import defaultdict

import numpy as np
import torch

from data import region_mask


def _new_buf(a, b):
    return {'img_range': (a, b), 'obj': defaultdict(list), 'obj_rows': [], 'geom': defaultdict(list), 'geom_meta': [],
            'tb': defaultdict(list), 'tb_meta': [], 'lens_rank': [], 'lens_top': [], 'lens_rows': []}


@torch.inference_mode()
def _process_image(cfg, data, W, ii, lens_ids, buf, st, llm):
    G, dev = cfg.image.grid, W.device
    for bank, feats in (('projector', st), ('llm', llm)):
        for stage, t in feats.items():
            if not torch.isfinite(t).all().item():
                raise ValueError(f'non-finite features: {W.name} image {data.sel[ii]} {bank}/{stage}')
    rows = data.img_rows.get(ii, np.array([], dtype=int))
    if len(rows):
        Ms = {g: region_mask(data.box[rows], g).to(dev) for g in set(W.grids.values())}
        M = Ms[G]
        for s, t in st.items():
            buf['obj'][s].append((Ms[W.grids[s]] @ t).float().cpu())
        for k, i in W.probe_idx.items():
            buf['obj'][k].append((M @ llm[f'L{i}']).float().cpu())
        buf['obj_rows'].append(rows)
        # ---- logit lens on region-pooled states: projector output (= LLM input) + evenly spaced layers
        names, attrs = data.objdf.name.values[rows], data.objdf.attr_set.values[rows]
        LW = data.lens_words
        rng = np.random.default_rng(int(rows[0]))
        name_t = [(j, lens_ids[n], LW.index(n)) for j, n in enumerate(names) if n in lens_ids]
        attr_t = [(j, lens_ids[a], LW.index(a)) for j, at in enumerate(attrs) for a in at if a in lens_ids]
        pool = [w for w in data.obj_vocab if w in lens_ids]
        ctrl_t = []                                   # control: a random OTHER vocab object read on the same region
        for j, n in enumerate(names):
            w = pool[rng.integers(len(pool))]
            if w != n:
                ctrl_t.append((j, lens_ids[w], LW.index(w)))
        tops = []
        for k, H in enumerate([st['proj']] + [llm[f'L{i}'] for i in W.lens_idx]):
            logits = W.lm_head(W.final_norm((M @ H).to(W.lm_head.weight.dtype))).float()
            tops.append(logits.topk(5, dim=-1).indices.int().cpu())
            for kind, tg in ((0, name_t), (1, attr_t), (2, ctrl_t)):
                if not tg:
                    continue
                j = torch.tensor([t[0] for t in tg], device=dev)
                tid = torch.tensor([t[1] for t in tg], device=dev)
                rank = (logits[j] > logits[j, tid][:, None]).sum(1).cpu()
                buf['lens_rank'].append(torch.stack([torch.as_tensor(rows)[j.cpu()], torch.full_like(rank, k),
                                                     torch.full_like(rank, kind), torch.tensor([t[2] for t in tg]), rank], 1))
        buf['lens_top'].append(torch.stack(tops, 1))
        buf['lens_rows'].append(rows)
        # ---- token bank for erasure fitting: up to tokens_per_object cells inside each object
        for j, r in enumerate(rows):
            cells = M[j].nonzero().squeeze(1).cpu().numpy()
            n = min(cfg.extract.tokens_per_object, len(cells))
            for c in np.random.default_rng(int(r)).choice(cells, n, replace=False):
                buf['tb_meta'].append((int(r), int(c) // G, int(c) % G))
                for s in ('norm', 'proj'):
                    buf['tb'][s].append(st[s][c].float().cpu())
    # ---- geometry / position bank: the same random cells for every model
    cells = np.random.default_rng(10_000 + ii).choice(G * G, cfg.extract.geom_tokens_per_image, replace=False)
    ct = torch.as_tensor(cells, device=dev)
    for s, t in st.items():
        if W.grids[s] == G:
            buf['geom'][s].append(t[ct].float().cpu())
    for k, i in W.probe_idx.items():
        buf['geom'][k].append(llm[f'L{i}'][ct].float().cpu())
    buf['geom_meta'].append(np.stack([np.full(len(cells), ii), cells // G, cells % G], 1))


def _save_shard(buf, f):
    cat = lambda v: torch.cat(v) if v else torch.empty(0)
    cat_np = lambda v: torch.as_tensor(np.concatenate(v)) if v else torch.empty(0, dtype=torch.long)
    torch.save({'img_range': buf['img_range'],
                'obj': {s: torch.cat(v) for s, v in buf['obj'].items()}, 'obj_rows': cat_np(buf['obj_rows']),
                'geom': {s: torch.cat(v) for s, v in buf['geom'].items()},
                'geom_meta': torch.as_tensor(np.concatenate(buf['geom_meta'])),
                'tb': {s: torch.stack(v) for s, v in buf['tb'].items()},
                'tb_meta': torch.as_tensor(np.array(buf['tb_meta'], dtype=np.int64).reshape(-1, 3)),
                'lens_rank': cat(buf['lens_rank']), 'lens_top': cat(buf['lens_top']), 'lens_rows': cat_np(buf['lens_rows'])},
               f)


def run_extraction(cfg, data, spec):
    """Extract all missing shards for one model (multi-GPU). Writes meta.json with the orientation check."""
    mdir = cfg.dirs.features / spec['name']
    mdir.mkdir(exist_ok=True)
    n_sh = math.ceil(len(data.sel) / cfg.extract.shard_size)
    todo = [k for k in range(n_sh) if not (mdir / f'shard_{k:03d}.pt').exists()]
    if not todo:
        print(spec['name'], 'features complete')
        return
    from PIL import Image
    from models import gpu_batches, lens_vocab, model_replicas, orientation_check
    S = cfg.image.side
    data.val_image.ids()                      # load the image index once, before the GPU worker threads
    with model_replicas(spec, cfg) as replicas:
        W = replicas[0]
        ori = orientation_check(W)
        lens_ids = lens_vocab(W.tok, data.lens_words)
        st, _ = W.extract(Image.new('RGB', (S, S), (128, 128, 128)))
        meta = {'name': spec['name'], 'family': spec['family'], 'stages': W.stages, 'grids': W.grids,
                'dims': {s: int(t.shape[1]) for s, t in st.items()}, 'n_layers': W.n_layers, 'lens_idx': W.lens_idx,
                'probe_idx': W.probe_idx, 'orientation': ori, 'perm_ok': W.last_perm_ok,
                'lens_words': [w for w in data.lens_words if w in lens_ids], 'n_images': len(data.sel)}
        json.dump(meta, open(mdir / 'meta.json', 'w'), indent=1)
        for k in todo:
            a, b = k * cfg.extract.shard_size, min((k + 1) * cfg.extract.shard_size, len(data.sel))
            buf = _new_buf(a, b)
            work = lambda w, idx: w.extract_batch([data.val_image(data.sel[ii], S) for ii in idx])
            for gpu, w, idx, feats in gpu_batches(replicas, range(a, b), cfg.extract.batch_size, work,
                                                  f"{spec['name']} shard {k}"):
                with torch.cuda.device(gpu):
                    for ii, (st, llm) in zip(idx, feats):
                        _process_image(cfg, data, w, ii, lens_ids, buf, st, llm)
            _save_shard(buf, mdir / f'shard_{k:03d}.pt')


def check_shards(cfg, repair=False):
    """Scan all shards for NaN / Inf. With repair=True, move bad shards aside (*.nonfinite) so the next extraction
    run recomputes them. Returns the list of bad shard paths."""
    bad = []
    for path in sorted(cfg.dirs.features.glob('*/shard_*.pt')):
        shard = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        issues = [f'{bank}/{s}' for bank in ('obj', 'geom', 'tb') for s, t in shard[bank].items()
                  if any(not torch.isfinite(b).all() for b in t.split(512))]
        if issues:
            bad.append(path)
            print(f'{path.parent.name}/{path.name}: non-finite in', ', '.join(issues))
            if repair:
                path.rename(path.with_name(path.name + '.nonfinite'))
    print(f'{len(bad)} shard(s) with non-finite values')
    return bad


def load_features(cfg, data, name):
    """Concatenate a model's shards. Adds 'loc' (objdf row -> row in D['obj'], -1 if missing) and the stage list."""
    mdir = cfg.dirs.features / name
    P = [torch.load(f, weights_only=False) for f in sorted(mdir.glob('shard_*.pt'))]
    if not P:
        raise FileNotFoundError(f'no feature shards in {mdir}; run --stage extract first')
    D = {'meta': json.load(open(mdir / 'meta.json'))}
    for bank in ('obj', 'geom', 'tb'):
        D[bank] = {s: torch.cat([p[bank][s] for p in P]) for s in P[0][bank]}
    for k in ('obj_rows', 'geom_meta', 'tb_meta', 'lens_rows'):
        D[k] = torch.cat([p[k] for p in P]).numpy()
    D['lens_rank'] = torch.cat([p['lens_rank'] for p in P if p['lens_rank'].numel()]).numpy()
    D['lens_top'] = torch.cat([p['lens_top'] for p in P if p['lens_top'].numel()])
    D['loc'] = np.full(len(data.objdf), -1)
    D['loc'][D['obj_rows']] = np.arange(len(D['obj_rows']))
    D['stages'] = D['meta']['stages'] + list(cfg.extract.llm_probe_fracs)
    return D
