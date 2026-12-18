"""Model wrappers, activation capture and in-LLM interventions for the three MLLM families.

Every wrapper exposes the same interface:

* ``stages``       projector stages in order, e.g. ['vision', 'norm', 'lin1', 'act', 'proj'] (Qwen / InternVL) or
                   ['vision', 'pool', 'norm', 'proj'] (Gemma), captured with forward hooks
* ``extract_batch(images)`` -> per image ({stage: (cells, d)}, {f'L{i}': (256, d)}), all in RASTER token order
* ``answer_batch(images, questions)`` greedy answers with the Experiment-0 DIRECT prompt
* ``set_edit(site, eraser)`` apply an Eraser at the projector norm input or projector output during forward passes

Token order: Qwen's merger runs in window order, so stage rows are permuted with the vision tower's window index and
checked to reproduce the LLM's layer-0 image inputs exactly. InternVL / Gemma rows are matched to the LLM input by
cosine similarity. ``orientation_check`` confirms the raster reading on a left-red / right-blue image.

The ``Tracer`` hooks every LLM layer and, while active, can mean-fill image tokens at the LLM input (all of them =
"no vision", a region = object ablation), mean-fill all image positions after a given layer ("vision cut-off"), and
record the answer-position state at every layer plus image / text states for the modality-gap analysis.
Hook targets follow module names in transformers==4.57.6; other versions may rename them.
"""
import gc
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from data import DIRECT


# ----------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------
def _tensor(x):
    """First tensor inside a module output (tensor, tuple, dict or ModelOutput)."""
    if torch.is_tensor(x):
        return x
    if hasattr(x, 'to_tuple'):
        x = x.to_tuple()
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        for y in x:
            t = _tensor(y)
            if t is not None:
                return t
    return None


def find_by_class(model, suffix):
    for n, m in model.named_modules():
        if type(m).__name__.endswith(suffix):
            return n, m
    raise RuntimeError(f'no module whose class ends with {suffix}')


def find_llm(model):
    """The decoder's layer list (longest ModuleList named *layers outside the vision tower) and its final norm."""
    best = None
    for n, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and n.endswith('layers') and not re.search(r'vision|visual|vit|siglip|encoder', n):
            if best is None or len(m) > len(best[1]):
                best = (n, m)
    parent = model.get_submodule(best[0].rsplit('.', 1)[0])
    return best[1], parent.norm


def find_lm_head(model):
    for f in (lambda: model.get_output_embeddings(), lambda: model.language_model.get_output_embeddings(),
              lambda: model.lm_head):
        try:
            h = f()
            if h is not None:
                return h
        except Exception:
            pass
    raise RuntimeError('lm_head not found')


def match_rows(ref, x):
    """perm with x[perm[i]] == ref[i] (cosine, so robust to a uniform rescale); ok=False if no clean match."""
    sim = F.normalize(ref.float(), dim=-1) @ F.normalize(x.float(), dim=-1).T
    best, perm = sim.max(1)
    return perm, bool(best.min() > 0.999 and perm.unique().numel() == perm.numel())


def gold_ids(tok, gold):
    """First-token ids of the gold answer in several casings, with and without a leading space."""
    ids = set()
    for v in {gold, gold.lower(), gold.capitalize()}:
        for pre in ('', ' '):
            e = tok.encode(pre + v, add_special_tokens=False)
            if e:
                ids.add(int(e[0]))
    return sorted(ids)


def lens_vocab(tok, words):
    """word -> token id for words that are a single token (with a leading space), so lens ranks are unambiguous."""
    ids = {}
    for w in words:
        e = tok.encode(' ' + w, add_special_tokens=False)
        if len(e) == 1:
            ids[w] = e[0]
    return ids


# ----------------------------------------------------------------------------------------------------------------
# Wrappers
# ----------------------------------------------------------------------------------------------------------------
class Wrapper:
    """Base class: loads the model (``_load`` in subclasses), finds the LLM, installs capture hooks."""
    def __init__(self, spec, cfg):
        self.spec, self.cfg, self.name, self.family = spec, cfg, spec['name'], spec['family']
        self.G, self.side = cfg.image.grid, cfg.image.side
        self.dtype = getattr(torch, cfg.dtype)
        self.cache = str(cfg.paths.hf_cache / 'hub')
        self.capturing, self.cap, self.img_pos, self.last_perm_ok = False, {}, None, True
        self._cap_h, self._edit_h = [], []
        self._load()
        self.layers, self.final_norm = find_llm(self.model)
        self.lm_head = find_lm_head(self.model)
        L = self.n_layers = len(self.layers)
        self.lens_idx = sorted(set(int(round(f * (L - 1))) for f in np.linspace(0, 1, cfg.extract.n_lens_layers)))
        self.probe_idx = {k: max(0, int(round(f * L)) - 1) for k, f in cfg.extract.llm_probe_fracs.items()}
        self._install_capture()

    @property
    def device(self):
        return next(self.model.parameters()).device

    # ---------- capture ----------
    def _store(self, key, t):
        if self.capturing and key not in self.cap and t is not None:
            self.cap[key] = t.detach()

    def _prefill_state(self, h):
        return (self.capturing and self.img_pos is not None and h is not None and h.ndim == 3
                and h.shape[1] > int(self.img_pos.max()))

    def _install_capture(self):
        for s, (mod, where) in self.stage_sites.items():
            if where == 'in':
                h = mod.register_forward_pre_hook(lambda m, a, k, s=s: self._store(s, a[0] if a else _tensor(k)),
                                                  with_kwargs=True)
            else:
                h = mod.register_forward_hook(lambda m, a, o, s=s: self._store(s, _tensor(o)))
            self._cap_h.append(h)

        def l0(m, a, k):
            h = a[0] if a else k.get('hidden_states')
            if self._prefill_state(h):
                self._store('llm_in', self._image_hidden(h))
        self._cap_h.append(self.layers[0].register_forward_pre_hook(l0, with_kwargs=True))
        for i in sorted(set(self.lens_idx) | set(self.probe_idx.values())):
            def lh(m, a, o, i=i):
                h = _tensor(o)
                if self._prefill_state(h):
                    self._store(f'L{i}', self._image_hidden(h))
            self._cap_h.append(self.layers[i].register_forward_hook(lh))

    def _post(self, s, raw):
        return raw.reshape(-1, raw.shape[-1])

    @torch.inference_mode()
    def extract(self, img):
        return self.extract_batch([img])[0]

    @torch.inference_mode()
    def extract_batch(self, images):
        """One prefill with the extraction prompt; returns [(stages, llm_layers)] per image, raster-ordered."""
        B, G = len(images), self.G
        self.cap, self.img_pos, self.capturing = {}, None, True
        try:
            self._prefill(images)
        finally:
            self.capturing = False
        layers = sorted(set(self.lens_idx) | set(self.probe_idx.values()))
        missing = [k for k in self.stages + ['llm_in'] + [f'L{i}' for i in layers] if k not in self.cap]
        if missing:
            raise RuntimeError(f'{self.name}: hooks did not fire: {missing}')
        assert self.img_pos.shape == (B, G * G)
        # Qwen packs patches along dim 0, Gemma / InternVL have a batch dim: equal-sized images split evenly in both.
        parts = {}
        for s in self.stages:
            raw = self.cap[s]
            if raw.shape[0] % B:
                raise ValueError(f'{self.name}/{s}: cannot split {tuple(raw.shape)} over {B} images')
            parts[s] = raw.chunk(B, dim=0)
        result, self.last_perm_ok = [], True
        for j in range(B):
            st = {s: self._post(s, parts[s][j]) for s in self.stages}
            for s, t in st.items():
                assert t.shape[0] == self.grids[s] ** 2, (s, t.shape, self.grids[s])
            if self.spec['kind'] == 'qwen':
                perm, ref = self._qwen_perm[j], self.cap['llm_in'][j]
                if not torch.equal(st['proj'].index_select(0, perm).to(ref.dtype), ref):
                    raise RuntimeError(f'{self.name}: Qwen window permutation did not reproduce the LLM image inputs')
            else:
                perm, ok = match_rows(self.cap['llm_in'][j], st['proj'])
                if not ok:
                    self.last_perm_ok = False
                    warnings.warn(f'{self.name}: projector rows did not match the LLM input; assuming raster order')
                    perm = torch.arange(G * G, device=st['proj'].device)
            st = {s: (t[perm] if t.shape[0] == perm.numel() else t).float() for s, t in st.items()}
            result.append((st, {f'L{i}': self.cap[f'L{i}'][j].float() for i in layers}))
        self.cap.clear()
        return result

    # ---------- interventions ----------
    def set_edit(self, site, eraser):
        """Apply eraser at edit site 'norm' (projector norm output / MLP input) or 'proj' (projector output)."""
        self.clear_edit()
        if eraser is None:
            return
        mod, where = self.edit_sites[site]
        if where == 'in':
            h = mod.register_forward_pre_hook(lambda m, a: (eraser(a[0]),) + tuple(a[1:]))
        else:
            h = mod.register_forward_hook(lambda m, a, o: eraser(o) if torch.is_tensor(o) else o)
        self._edit_h.append(h)

    def clear_edit(self):
        for h in self._edit_h:
            h.remove()
        self._edit_h = []

    def close(self):
        for h in self._cap_h + self._edit_h:
            h.remove()
        if hasattr(self, '_emb_h'):
            self._emb_h.remove()
        if hasattr(self, 'tracer'):
            self.tracer.remove()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()

    def _set_img_pos(self, ids):
        mask = ids == self.image_token_id
        counts = mask.sum(dim=1)
        if not (counts == self.G * self.G).all():
            raise ValueError(f'{self.name}: expected {self.G * self.G} image tokens per example, got {counts.tolist()}')
        self.img_pos = mask.nonzero(as_tuple=True)[1].reshape(ids.shape[0], -1)

    def _image_hidden(self, h):
        return h[torch.arange(h.shape[0], device=h.device)[:, None], self.img_pos]

    def run_prompts(self, images, prompts):
        """One prefill (no generation) with arbitrary prompts; img_pos is set exactly as during extraction."""
        inp = self._inputs(images, prompts)
        self._set_img_pos(inp['input_ids'])
        try:
            self.model(**inp, logits_to_keep=1)
        except TypeError:
            self.model(**inp)


class HFMixin:
    """Chat-template inputs and generation for the processor-based families (Qwen, Gemma)."""
    def _inputs(self, images, texts):
        self.processor.tokenizer.padding_side = 'left'
        conv = [[{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': t}]}]
                for img, t in zip(images, texts)]
        inp = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, padding=True,
                                                 return_dict=True, return_tensors='pt')
        inp = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inp.items()}
        if 'pixel_values' in inp:
            inp['pixel_values'] = inp['pixel_values'].to(self.dtype)
        return inp

    def _prefill(self, images):
        inp = self._inputs(images, [self.cfg.extract.prompt] * len(images))
        if self.spec['kind'] == 'qwen':
            visual = self.model.model.visual
            self._qwen_perm = [visual.get_window_index(g.unsqueeze(0))[0].argsort().to(inp['input_ids'].device)
                               for g in inp['image_grid_thw'].detach().cpu()]
        self._set_img_pos(inp['input_ids'])
        try:
            self.model(**inp, logits_to_keep=1)
        except TypeError:
            self.model(**inp)

    @torch.inference_mode()
    def answer_batch(self, images, questions, max_new_tokens=16):
        inp = self._inputs(images, [DIRECT.format(question=q) for q in questions])
        width = inp['input_ids'].shape[1]
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return [t.strip() for t in self.processor.batch_decode(out[:, width:], skip_special_tokens=True)]


class QwenW(HFMixin, Wrapper):
    """Qwen2.5-VL: vision (2x2 ViT patches concatenated, 5120-d) -> ln_q -> Linear -> GELU -> Linear."""
    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mid, px = self.spec['model_id'], self.side * self.side
        self.processor = AutoProcessor.from_pretrained(mid, cache_dir=self.cache, min_pixels=px, max_pixels=px)
        self.tok = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            mid, cache_dir=self.cache, dtype=self.dtype, device_map={'': torch.cuda.current_device()}).eval()
        _, merger = find_by_class(self.model, 'PatchMerger')
        mlp = merger.mlp
        assert len(mlp) == 3 and isinstance(mlp[0], nn.Linear), mlp
        self.stages = ['vision', 'norm', 'lin1', 'act', 'proj']
        self.stage_sites = {'vision': (merger, 'in'), 'norm': (mlp[0], 'in'), 'lin1': (mlp[0], 'out'),
                            'act': (mlp[1], 'out'), 'proj': (mlp[2], 'out')}
        self.edit_sites = {'norm': (mlp[0], 'in'), 'proj': (mlp[2], 'out')}
        self.grids = {s: self.G for s in self.stages}
        self.image_token_id = self.model.config.image_token_id

    def _post(self, s, raw):
        if s == 'vision':
            return raw.reshape(-1, raw.shape[-1] * 4)        # merge-unit groups of 4 patches are contiguous
        return raw.reshape(-1, raw.shape[-1])


class GemmaW(HFMixin, Wrapper):
    """Gemma 3: vision (64x64 SigLIP patches) -> 4x4 avg-pool -> RMSNorm -> one linear map (no nonlinearity)."""
    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mid = self.spec['model_id']
        self.processor = AutoProcessor.from_pretrained(mid, cache_dir=self.cache)
        self.tok = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            mid, cache_dir=self.cache, dtype=self.dtype, device_map={'': torch.cuda.current_device()}).eval()
        _, proj = find_by_class(self.model, 'MultiModalProjector')
        self.stages = ['vision', 'pool', 'norm', 'proj']
        self.stage_sites = {'vision': (proj, 'in'), 'pool': (proj.avg_pool, 'out'),
                            'norm': (proj.mm_soft_emb_norm, 'out'), 'proj': (proj, 'out')}
        self.edit_sites = {'norm': (proj.mm_soft_emb_norm, 'out'), 'proj': (proj, 'out')}
        self.grids = {'vision': proj.patches_per_image, 'pool': self.G, 'norm': self.G, 'proj': self.G}
        cfg = self.model.config
        self.image_token_id = getattr(cfg, 'image_token_id', None) or getattr(cfg, 'image_token_index')

    def _post(self, s, raw):
        if s == 'pool':
            return raw[0].flatten(1).T                       # (1, C, 16, 16) -> (256, C)
        return raw.reshape(-1, raw.shape[-1])


class InternW(Wrapper):
    """InternVL3: vision (pixel-shuffled 2x2 ViT patches) -> LayerNorm -> Linear -> GELU -> Linear; one 448 tile."""
    def _load(self):
        import torchvision.transforms as TV
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoModel, AutoTokenizer
        mid = self.spec['model_id']
        self.model = AutoModel.from_pretrained(mid, cache_dir=self.cache, torch_dtype=self.dtype, low_cpu_mem_usage=True,
                                               trust_remote_code=True, device_map={'': torch.cuda.current_device()}).eval()
        self.tok = AutoTokenizer.from_pretrained(mid, cache_dir=self.cache, trust_remote_code=True, use_fast=False)
        self.tf = TV.Compose([TV.Resize((self.side, self.side), interpolation=InterpolationMode.BICUBIC), TV.ToTensor(),
                              TV.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        mlp = self.model.mlp1
        assert len(mlp) == 4, mlp
        self.stages = ['vision', 'norm', 'lin1', 'act', 'proj']
        self.stage_sites = {'vision': (mlp, 'in'), 'norm': (mlp[0], 'out'), 'lin1': (mlp[1], 'out'),
                            'act': (mlp[2], 'out'), 'proj': (mlp[3], 'out')}
        self.edit_sites = {'norm': (mlp[1], 'in'), 'proj': (mlp[3], 'out')}
        self.grids = {s: self.G for s in self.stages}
        self.image_token_id = self.tok.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.model.img_context_token_id = self.image_token_id

        def eh(m, a):     # batch_chat builds input ids internally: read image positions at the embedding layer
            if self.capturing and self.img_pos is None and a and torch.is_tensor(a[0]) and a[0].dim() == 2:
                self._set_img_pos(a[0])
        self._emb_h = self.model.language_model.get_input_embeddings().register_forward_pre_hook(eh)

    def _chat_batch(self, images, prompts, max_new_tokens):
        pixels = torch.stack([self.tf(img.convert('RGB')) for img in images])
        return self.model.batch_chat(tokenizer=self.tok, pixel_values=pixels.to(self.device, self.dtype),
                                     num_patches_list=[1] * len(images), questions=['<image>\n' + p for p in prompts],
                                     generation_config={'max_new_tokens': max_new_tokens, 'do_sample': False})

    def _prefill(self, images):
        self._chat_batch(images, [self.cfg.extract.prompt] * len(images), 1)

    def run_prompts(self, images, prompts):
        self.cap, self.img_pos, self.capturing = {}, None, True
        try:
            self._chat_batch(images, prompts, 1)
        finally:
            self.capturing, self.cap = False, {}

    @torch.inference_mode()
    def answer_batch(self, images, questions, max_new_tokens=16):
        return [s.strip() for s in self._chat_batch(images, [DIRECT.format(question=q) for q in questions],
                                                    max_new_tokens)]


def load_wrapper(spec, cfg):
    print('loading', spec['model_id'])
    return {'qwen': QwenW, 'gemma': GemmaW, 'internvl': InternW}[spec['kind']](spec, cfg)


@torch.inference_mode()
def orientation_check(W):
    """Left-red / right-blue image: in the correct raster reading the left- and right-half token means differ
    strongly, in the transposed reading they do not. Catches wrong token ordering at every stage."""
    from PIL import Image
    S = W.side
    a = np.zeros((S, S, 3), np.uint8)
    a[:, :S // 2] = (220, 30, 30)
    a[:, S // 2:] = (30, 60, 220)
    st, _ = W.extract(Image.fromarray(a))
    out = {}
    for s, t in st.items():
        g = W.grids[s]
        X = F.normalize(t - t.mean(0), dim=-1).view(g, g, -1)
        sep = lambda Z: (Z[:, :g // 2].reshape(-1, Z.shape[-1]).mean(0)
                         - Z[:, g // 2:].reshape(-1, Z.shape[-1]).mean(0)).norm().item()
        out[s] = {'raster': round(sep(X), 4), 'transposed': round(sep(X.transpose(0, 1)), 4)}
    bad = [s for s, v in out.items() if v['raster'] < 2 * v['transposed']]
    print(W.name, 'orientation', 'OK' if not bad else f'SUSPECT at {bad}', '| perm matched:', W.last_perm_ok)
    return out


def in_out_embeddings(w):
    """(input embedding matrix E, unembedding matrix U) of the language model."""
    E = None
    for f in (lambda: w.model.get_input_embeddings(), lambda: w.model.language_model.get_input_embeddings()):
        try:
            E = f()
            if E is not None and hasattr(E, 'weight'):
                break
        except Exception:
            pass
    return E.weight, w.lm_head.weight


# ----------------------------------------------------------------------------------------------------------------
# Tracer: question-conditioned interventions and recording inside the LLM
# ----------------------------------------------------------------------------------------------------------------
class Tracer:
    """Hooks on every LLM layer of one replica. Configure with reset(cells=..., cut=..., capture=...), set
    active=True, run a prefill. cells='all' -> no vision; cells=[per-item cell lists] -> region ablation;
    cut=i -> mean-fill all image positions after layer i. Mean-filling keeps activations in-distribution: the tokens
    still look like an image but carry no image-specific content."""
    def __init__(self, W, cfg):
        self.W, self.active, self.h = W, False, []
        L = W.n_layers
        self.gap_layers = sorted(set(int(round(f * (L - 1))) for f in np.linspace(0, 1, 9)))
        self.gap_cells = np.linspace(0, W.G * W.G - 1, cfg.flow.gap_cells).round().astype(int)
        self.gap_text = cfg.flow.gap_text
        self.h.append(W.layers[0].register_forward_pre_hook(self._pre0, with_kwargs=True))
        for i, layer in enumerate(W.layers):
            self.h.append(layer.register_forward_hook(lambda m, a, o, i=i: self._post(i, o)))
        self.h.append(W.lm_head.register_forward_hook(self._head))
        # img_pos must describe THIS batch even inside answer_batch / generate: read token ids at every prefill
        if W.spec['kind'] == 'internvl':
            emb = W.model.language_model.get_input_embeddings()
            self.h.append(emb.register_forward_pre_hook(lambda m, a: self._ids(a[0] if a else None)))
        else:
            self.h.append(W.model.register_forward_pre_hook(
                lambda m, a, k: self._ids(k.get('input_ids', a[0] if a else None)), with_kwargs=True))
        self.reset()

    def _ids(self, ids):
        if (self.active and torch.is_tensor(ids) and ids.ndim == 2 and ids.shape[1] > 1
                and (ids == self.W.image_token_id).any()):
            self.W._set_img_pos(ids)

    def reset(self, cells=None, cut=None, capture=False):
        self.cells, self.cut, self.capture = cells, cut, capture
        self.last, self.gap, self.logits = {}, {}, None

    def _ok(self, h):
        ip = self.W.img_pos
        return self.active and ip is not None and torch.is_tensor(h) and h.ndim == 3 and h.shape[1] > int(ip.max())

    def _mean_fill(self, h, cells):
        ip = self.W.img_pos
        for b in range(h.shape[0]):
            c = cells if isinstance(cells, str) else cells[b]
            idx = ip[b] if isinstance(c, str) and c == 'all' else ip[b, torch.as_tensor(c, device=ip.device, dtype=torch.long)]
            h[b, idx] = h[b, ip[b]].mean(0).to(h.dtype)

    def _store_gap(self, i, h):
        ip = self.W.img_pos
        cells = torch.as_tensor(self.gap_cells, device=ip.device)
        img = torch.stack([h[b, ip[b, cells]] for b in range(h.shape[0])]).cpu()   # keep dtype: bf16 can overflow fp16
        self.gap[i] = (img, h[:, -self.gap_text:].to(device='cpu', copy=True))

    def _pre0(self, m, a, k):
        h = a[0] if a else k.get('hidden_states')
        if not self._ok(h):
            return
        if self.cells is not None:
            self._mean_fill(h, self.cells)
        if self.capture:
            self._store_gap(-1, h)

    def _post(self, i, o):
        h = _tensor(o)
        if not self._ok(h):
            return
        if self.cut is not None and i == self.cut:
            self._mean_fill(h, 'all')
        if self.capture:
            self.last[i] = h[:, -1].clone()             # answer position only
            if i in self.gap_layers:
                self._store_gap(i, h)

    def _head(self, m, a, o):
        if self.active and self.logits is None and torch.is_tensor(o) and o.ndim == 3:
            self.logits = o[:, -1].float()

    def remove(self):
        for x in self.h:
            x.remove()


def attach_tracer(w):
    if not hasattr(w, 'tracer'):
        w.tracer = Tracer(w, w.cfg)
    return w.tracer


# ----------------------------------------------------------------------------------------------------------------
# Multi-GPU execution: one replica per visible GPU, batches dispatched round-robin with threads
# ----------------------------------------------------------------------------------------------------------------
def gpu_ids():
    ids = list(range(torch.cuda.device_count()))
    if not ids:
        raise RuntimeError('no CUDA GPU visible; model stages need at least one GPU')
    return ids


@contextmanager
def model_replicas(spec, cfg):
    """Load one copy of the model per GPU; always release them, even on error."""
    replicas = []
    try:
        for gpu in gpu_ids():
            with torch.cuda.device(gpu):
                w = load_wrapper(spec, cfg)
                replicas.append(w)
                if w.device != torch.device('cuda', gpu):
                    raise RuntimeError(f'expected cuda:{gpu}, got {w.device}')
        yield replicas
    finally:
        for w in replicas:
            w.close()
        replicas.clear()


def gpu_batches(replicas, items, batch_size, work, desc):
    """Run work(wrapper, chunk) on all replicas in parallel; yield (gpu, wrapper, chunk, result) in input order."""
    gpus = gpu_ids()[:len(replicas)]

    def run(gpu, w, chunk):
        with torch.cuda.device(gpu), torch.inference_mode():
            return work(w, chunk)
    width = batch_size * len(replicas)
    with ThreadPoolExecutor(max_workers=len(replicas)) as pool, tqdm(total=len(items), desc=desc) as bar:
        for start in range(0, len(items), width):
            jobs = []
            for j, (gpu, w) in enumerate(zip(gpus, replicas)):
                chunk = items[start + j * batch_size: start + (j + 1) * batch_size]
                if len(chunk):
                    jobs.append((gpu, w, chunk, pool.submit(run, gpu, w, chunk)))
            for gpu, w, chunk, job in jobs:
                result = job.result()
                bar.update(len(chunk))
                yield gpu, w, chunk, result
