"""Probing and erasure math (pure PyTorch, works on CPU or GPU).

Probe protocols, applied per stage with statistics fit on TRAIN objects only:

* ``pcaw``  project onto the top ``pca_dim`` principal components and whiten inside that subspace. Every stage is
            probed with the same capacity, which removes the v1 artefact where a full-width whitened probe tracked
            the layer's width instead of its content (main protocol).
* ``std``   per-dimension z-scoring on all dimensions (independent check).
* ``white`` v1 full-width whitening with covariance shrinkage (kept only to reproduce the width-artefact table).

Readers are an L2 softmax regression fit with L-BFGS (lambda picked on the val split by balanced accuracy), a small
MLP on the PCA features, and leave-one-out k-NN. LEACE (Belrose et al., 2023) gives closed-form linear erasure.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------------------------
# Feature transforms
# ----------------------------------------------------------------------------------------------------------------
def pca_whitener(X, k=512, floor=1e-7):
    """Top-k PCA + whitening fit on X. Returns (mu, P) with features = (Z - mu) @ P, at most k columns
    (fewer if the spectrum falls below floor * largest eigenvalue)."""
    if not torch.isfinite(X).all():
        raise ValueError('non-finite training features before PCA')
    X64 = X.double()
    mu = X64.mean(0)
    Xc = X64 - mu
    C = (Xc.T @ Xc) / (X.shape[0] - 1)
    C = 0.5 * (C + C.T)
    scale = C.diagonal().mean()
    ev, V = torch.linalg.eigh((C / scale).float())          # fp32 eigh is accurate for the leading subspace
    ev, V = ev.flip(0).double() * scale, V.flip(1).double()
    keep = int(min(k, int((ev > ev[0] * floor).sum())))
    P = V[:, :keep] / ev[:keep].sqrt()
    return mu.float(), P.float()


def whitener(X, shrink=1e-6):
    """v1 protocol: full-width whitening with covariance shrinkage. Returns (mu, W) with features = (Z - mu) @ W."""
    if X.ndim != 2 or X.shape[0] < 2 or not torch.isfinite(X).all():
        raise ValueError(f'whitening needs >= 2 finite training rows, got {tuple(X.shape)}')
    X = X.double()
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.T @ Xc) / (X.shape[0] - 1)
    C = (C + C.T) * 0.5
    avg_var = C.diagonal().mean()
    C.mul_(1 - shrink)
    C.diagonal().add_(shrink * avg_var)
    L = torch.linalg.cholesky(C)
    W = torch.linalg.solve_triangular(L.T, torch.eye(C.shape[0], dtype=C.dtype, device=C.device), upper=True)
    return mu.float(), W.float()


def zscore_fit_apply(Xtr, *others):
    """z-score every matrix with the mean / std of Xtr."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    return [(Z - mu) / sd for Z in (Xtr,) + others]


# ----------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------
def bal_acc(logits, y, K):
    """Balanced accuracy = mean per-class recall over classes present in y."""
    pred = logits.argmax(1)
    conf = torch.bincount(y * K + pred, minlength=K * K).view(K, K).float()
    sup = conf.sum(1)
    m = sup > 0
    return (conf.diag()[m] / sup[m]).mean().item()


def auroc_cols(S, Y, min_pos=1):
    """One-vs-rest AUROC per column via Mann-Whitney ranks. S scores (n, K), Y binary (n, K)."""
    S, Y = S.float(), Y.float()
    n = S.shape[0]
    ranks = S.argsort(0).argsort(0).float() + 1
    npos = Y.sum(0)
    nneg = n - npos
    auc = ((ranks * Y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg).clamp_min(1)
    auc[(npos < min_pos) | (nneg < 1)] = float('nan')
    return auc


def score(P, y, K, min_pos=8):
    """Balanced accuracy and macro AUROC of class probabilities P."""
    auc = auroc_cols(P, F.one_hot(y, K).float(), min_pos)
    ok = ~auc.isnan()
    return {'bal_acc': bal_acc(P.log(), y, K),
            'macro_auroc': float(np.nanmean(auc.cpu().numpy())) if ok.any() else float('nan')}


# ----------------------------------------------------------------------------------------------------------------
# Readers
# ----------------------------------------------------------------------------------------------------------------
def fit_softmax(X, y, K, lam, iters=100):
    """Class-weighted multinomial logistic regression with an L2 penalty, full-batch L-BFGS."""
    n, d = X.shape
    w_cls = (n / (K * torch.bincount(y, minlength=K).float().clamp_min(1))).to(X.device)
    Wt = torch.zeros(d, K, device=X.device, requires_grad=True)
    b = torch.zeros(K, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([Wt, b], lr=1, max_iter=iters, history_size=10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ Wt + b, y, weight=w_cls) + lam * (Wt * Wt).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    return Wt.detach(), b.detach()


def linear_probe(Xtr, ytr, Xva, yva, Xte, K, lams=(1e-4, 1e-3, 1e-2, 1e-1), iters=100):
    """Fit one softmax probe per lambda, keep the best on val (balanced accuracy). Returns test probabilities, lambda."""
    best = None
    for lam in lams:
        Wt, b = fit_softmax(Xtr, ytr, K, lam, iters)
        s = bal_acc(Xva @ Wt + b, yva, K)
        if best is None or s > best[0]:
            best = (s, lam, Wt, b)
    _, lam, Wt, b = best
    return torch.softmax(Xte @ Wt + b, 1), lam


def mlp_probe(Xtr, ytr, Xva, yva, Xte, K, hidden=512, epochs=40, bs=512):
    """One-hidden-layer MLP (GELU, dropout 0.2, AdamW, class-weighted), early stopping on val balanced accuracy."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, K)).to(Xtr.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    w_cls = (len(ytr) / (K * torch.bincount(ytr, minlength=K).float().clamp_min(1))).to(Xtr.device)
    best, state, bad = -1, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(ytr), device=Xtr.device).split(bs):
            with torch.enable_grad():
                loss = F.cross_entropy(net(Xtr[idx]), ytr[idx], weight=w_cls)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            s = bal_acc(net(Xva), yva, K)
        if s > best:
            best, state, bad = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(Xte), 1)


def knn_bal_acc(X, y, K, k=10):
    """Leave-one-out cosine k-NN on the test items: a probe-free view of class structure."""
    Xn = F.normalize(X, dim=-1)
    S = Xn @ Xn.T
    S.fill_diagonal_(-2)
    votes = F.one_hot(y[S.topk(k, 1).indices], K).sum(1).float()
    return bal_acc(votes, y, K)


def cv_probe_by_layer(S, y, K, k=64, folds=5):
    """5-fold PCA-k linear probe at every layer of S (n, L, d): when is the answer linearly decodable?"""
    out, n = [], len(y)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    fold = torch.arange(n) % folds
    for l in range(S.shape[1]):
        X = S[:, l].float().to(y.device)
        accs = []
        for f in range(folds):
            te, tr = perm[fold == f], perm[fold != f]
            mu, P = pca_whitener(X[tr], k=min(k, len(tr) - 1))
            Z = (X - mu) @ P
            va, tr2 = tr[: len(tr) // 5], tr[len(tr) // 5:]
            Pr, _ = linear_probe(Z[tr2], y[tr2], Z[va], y[va], Z[te], K, lams=[1e-2, 1e-1, 1.0])
            accs.append(bal_acc(Pr.log(), y[te], K))
        out.append(np.mean(accs))
    return np.array(out)


# ----------------------------------------------------------------------------------------------------------------
# Concept erasure
# ----------------------------------------------------------------------------------------------------------------
class Eraser:
    """Rank-r affine edit x -> x - ((x - mu) A) B, used as LEACE or as a random control of the same rank."""
    def __init__(self, mu, A, B):
        self.mu, self.A, self.B = mu.float(), A.float(), B.float()

    def to(self, dev):
        """A copy on another device (each GPU replica needs its own)."""
        return Eraser(self.mu.to(dev), self.A.to(dev), self.B.to(dev))

    @property
    def rank(self):
        return self.A.shape[1]

    def __call__(self, x):
        sh, dt = x.shape, x.dtype
        z = x.reshape(-1, sh[-1]).float()
        z = z - ((z - self.mu) @ self.A) @ self.B
        return z.to(dt).reshape(sh)


def leace_fit(X, y, K, shrink=1e-4):
    """Closed-form LEACE: the least-squares edit after which no linear classifier predicts y from X better than a
    constant. Returns (eraser, whitening pair Wh, Wi) - the pair is reused to build random controls."""
    X = X.double()
    mu = X.mean(0)
    Xc = X - mu
    n, d = X.shape
    C = Xc.T @ Xc / (n - 1)
    C = C + shrink * (C.trace() / d) * torch.eye(d, dtype=C.dtype, device=C.device)
    ev, V = torch.linalg.eigh(C)
    ev = ev.clamp_min(1e-12)
    Wh, Wi = (V * ev.rsqrt()) @ V.T, (V * ev.sqrt()) @ V.T
    Z = F.one_hot(y, K).double()
    Z = Z - Z.mean(0)
    U, S, _ = torch.linalg.svd(Wh @ (Xc.T @ Z / (n - 1)), full_matrices=False)
    U = U[:, S > S.max() * 1e-6]
    return Eraser(mu.float(), (Wh @ U).float(), (U.T @ Wi).float()), Wh.float(), Wi.float()


def random_eraser(mu, Wh, Wi, r, seed=0):
    """Control eraser: same rank and whitening as LEACE, but a random subspace."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(Wh.shape[0], r, generator=g).to(Wh.device))
    return Eraser(mu, Wh @ U, U.T @ Wi)
