# train.py: training loops, metrics, run logging
# note to self: same optimizer, epochs and early-stopping rule for GCN and GAT, only `kind` changes

import copy, os, random, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lifelines.utils import concordance_index
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader as TorchLoader
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader as GeoLoader

import models
from data import NODE_DIM


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ---------- metrics ----------
def reg_metrics(y, p):
    return dict(mae=float(mean_absolute_error(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))),
                r2=float(r2_score(y, p)))


def cls_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return dict(acc=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                auc=float(roc_auc_score(y, prob)))


def dti_metrics(y, p):
    mse = float(mean_squared_error(y, p))
    return dict(mse=mse, rmse=float(np.sqrt(mse)), mae=float(mean_absolute_error(y, p)),
                ci=float(concordance_index(y, p)))


# ---------- run logging ----------
def log_run(row, path):
    df = pd.DataFrame([row])
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def already_done(path, dataset, model, seed):
    # note to self: lets me rerun a loop after a Colab reset without repeating finished runs
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    return bool(((df.dataset == dataset) & (df.model == model) & (df.seed == seed)).any())


def _save(path_dir, fname, obj, kind):
    if path_dir is None:
        return
    os.makedirs(path_dir, exist_ok=True)
    if kind == "torch":
        torch.save(obj, f"{path_dir}/{fname}.pt")
    else:
        np.savez(f"{path_dir}/{fname}.npz", **obj)


# ---------- ESOL and BBBP ----------
def _prop_epoch(model, loader, loss_fn, device, mu, sd, opt=None):
    train = opt is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for b in loader:
            b = b.to(device)
            loss = loss_fn(model(b), (b.y - mu) / sd)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * b.num_graphs
            n += b.num_graphs
    return total / n


@torch.no_grad()
def _prop_predict(model, loader, device, task, mu, sd):
    model.eval()
    ys, ps = [], []
    for b in loader:
        b = b.to(device)
        out = model(b)
        ps.append((out * sd + mu if task == "regression" else torch.sigmoid(out)).cpu())
        ys.append(b.y.cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run_property(D, name, kind, seed, device, hid=128, heads=4, drop=0.2, lr=1e-3,
                 epochs=150, patience=20, batch=64, runs_csv=None, ckpt_dir=None, pred_dir=None):
    t0 = time.time()
    set_seed(seed)
    out = D[name]
    task = out["info"]["task"]
    G = out["graphs"]
    tr = [G[i] for i in out["train"]]
    va = [G[i] for i in out["val"]]
    te = [G[i] for i in out["test"]]
    ytr = np.array([g.y.item() for g in tr])

    # note to self: normalization stats come from the training set only
    mu, sd = (float(ytr.mean()), float(ytr.std())) if task == "regression" else (0.0, 1.0)
    if task == "regression":
        loss_fn = nn.MSELoss()
    else:
        pos_w = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], dtype=torch.float, device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    gen = torch.Generator().manual_seed(seed)
    tr_loader = GeoLoader(tr, batch_size=batch, shuffle=True, generator=gen)
    va_loader = GeoLoader(va, batch_size=batch)
    te_loader = GeoLoader(te, batch_size=batch)

    model = models.PropertyNet(NODE_DIM, kind, hid, heads, drop).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    best_val, best_ep, best_state, wait = float("inf"), 0, None, 0
    hist_tr, hist_va = [], []
    for ep in range(1, epochs + 1):
        hist_tr.append(_prop_epoch(model, tr_loader, loss_fn, device, mu, sd, opt))
        hist_va.append(_prop_epoch(model, va_loader, loss_fn, device, mu, sd))
        if hist_va[-1] < best_val:
            best_val, best_ep, wait = hist_va[-1], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    yt, pt = _prop_predict(model, te_loader, device, task, mu, sd)
    m = reg_metrics(yt, pt) if task == "regression" else cls_metrics(yt, pt)
    row = dict(dataset=name, model=kind, seed=seed, hid=hid, heads=heads if kind == "gat" else 0, drop=drop, lr=lr,
               params=models.n_params(model), epochs_run=len(hist_tr), best_epoch=best_ep,
               val_loss=best_val, seconds=round(time.time() - t0, 1), **m)

    tag = f"{name}_{kind}_s{seed}"
    _save(ckpt_dir, tag, dict(state=best_state, cfg=dict(kind=kind, hid=hid, heads=heads, drop=drop),
                              mu=mu, sd=sd), "torch")
    _save(pred_dir, tag, dict(y_true=yt, y_pred=pt, train_loss=np.array(hist_tr),
                              val_loss=np.array(hist_va)), "npz")
    if runs_csv:
        log_run(row, runs_csv)
    return dict(row=row, y_true=yt, y_pred=pt, train_loss=hist_tr, val_loss=hist_va)


# ---------- KIBA drug-target affinity ----------
def _collate_factory(graphs, prot_tokens, split):
    def collate(idx):
        ix = np.asarray(idx)
        b = Batch.from_data_list([graphs[i] for i in split["drug"][ix]])
        seq = prot_tokens[torch.as_tensor(split["prot"][ix])]
        y = torch.from_numpy(split["y"][ix]).float()
        return b, seq, y
    return collate


def _dti_epoch(model, loader, device, mu, sd, opt=None):
    train = opt is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for b, seq, y in loader:
            b, seq, y = b.to(device), seq.to(device), ((y - mu) / sd).to(device)
            loss = nn.functional.mse_loss(model(b, seq), y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
            n += len(y)
    return total / n


@torch.no_grad()
def _dti_predict(model, loader, device, mu, sd):
    model.eval()
    ys, ps = [], []
    for b, seq, y in loader:
        ps.append((model(b.to(device), seq.to(device)) * sd + mu).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run_dti(K, kind, seed, device, hid=128, heads=4, drop=0.2, lr=1e-3, epochs=50, patience=10,
            batch=256, max_train=None, runs_csv=None, ckpt_dir=None, pred_dir=None):
    t0 = time.time()
    set_seed(seed)
    # note to self: edge attributes are not used by the models, dropping them makes batching faster
    graphs = [Data(x=g.x, edge_index=g.edge_index) for g in K["graphs"]]
    tokens = K["prot_tokens"]
    train = K["train"]
    if max_train:
        # note to self: documented random subset, mention it on the limitations slide
        ix = np.random.default_rng(seed).choice(len(train["y"]), max_train, replace=False)
        train = {k: v[ix] for k, v in train.items()}
    mu, sd = float(train["y"].mean()), float(train["y"].std())

    def loader(split, shuffle):
        kw = dict(generator=torch.Generator().manual_seed(seed)) if shuffle else {}
        return TorchLoader(range(len(split["y"])), batch_size=batch, shuffle=shuffle,
                           collate_fn=_collate_factory(graphs, tokens, split), **kw)

    tr_loader, va_loader, te_loader = loader(train, True), loader(K["val"], False), loader(K["test"], False)
    model = models.DTINet(NODE_DIM, kind, hid, heads, drop).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    best_val, best_ep, best_state, wait = float("inf"), 0, None, 0
    hist_tr, hist_va = [], []
    for ep in range(1, epochs + 1):
        hist_tr.append(_dti_epoch(model, tr_loader, device, mu, sd, opt))
        hist_va.append(_dti_epoch(model, va_loader, device, mu, sd))
        sched.step(hist_va[-1])
        print(f"  epoch {ep:3d} | train {hist_tr[-1]:.4f} | val {hist_va[-1]:.4f} | {time.time() - t0:.0f}s")
        if hist_va[-1] < best_val:
            best_val, best_ep, wait = hist_va[-1], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    yt, pt = _dti_predict(model, te_loader, device, mu, sd)
    row = dict(dataset="kiba", model=kind, seed=seed, hid=hid, heads=heads if kind == "gat" else 0, drop=drop, lr=lr,
               params=models.n_params(model), train_pairs=len(train["y"]), epochs_run=len(hist_tr),
               best_epoch=best_ep, val_loss=best_val, seconds=round(time.time() - t0, 1),
               **dti_metrics(yt, pt))

    tag = f"kiba_{kind}_s{seed}"
    _save(ckpt_dir, tag, dict(state=best_state, cfg=dict(kind=kind, hid=hid, heads=heads, drop=drop),
                              mu=mu, sd=sd), "torch")
    _save(pred_dir, tag, dict(y_true=yt, y_pred=pt, train_loss=np.array(hist_tr),
                              val_loss=np.array(hist_va)), "npz")
    if runs_csv:
        log_run(row, runs_csv)
    return dict(row=row, y_true=yt, y_pred=pt, train_loss=hist_tr, val_loss=hist_va)
