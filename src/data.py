# data.py: molecule cleaning, graph building, scaffold split, KIBA loading, protein tokens
# note to self: everything data-related lives here so the notebook only calls build/get functions

import json, os, pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

# ---------- featurizer ----------
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # note to self: C N O F P S Cl Br I, fixed for all datasets


def one_hot(x, choices):
    # note to self: last slot is "other" so unseen values never crash
    v = [0] * (len(choices) + 1)
    v[choices.index(x) if x in choices else -1] = 1
    return v


def atom_feats(a):
    return (one_hot(a.GetAtomicNum(), ATOM_LIST)
            + one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5])
            + one_hot(a.GetFormalCharge(), [-1, 0, 1])
            + one_hot(str(a.GetHybridization()), ["SP", "SP2", "SP3", "SP3D", "SP3D2"])
            + [int(a.GetIsAromatic()), a.GetTotalNumHs(), int(a.IsInRing())])


NODE_DIM = len(atom_feats(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
EDGE_DIM = 3  # bond order, conjugated, in ring


def clean_mol(smi):
    # note to self: parse, then keep the largest fragment so salts and counter-ions are dropped
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    return max(frags, key=lambda m: m.GetNumAtoms())


def mol_to_graph(mol, y=None):
    x = torch.tensor([atom_feats(a) for a in mol.GetAtoms()], dtype=torch.float)
    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = [b.GetBondTypeAsDouble(), int(b.GetIsConjugated()), int(b.IsInRing())]
        ei += [[i, j], [j, i]]
        ea += [f, f]
    if ei:
        ei = torch.tensor(ei, dtype=torch.long).t().contiguous()
        ea = torch.tensor(ea, dtype=torch.float)
    else:
        # note to self: single-atom molecules have no bonds
        ei = torch.empty((2, 0), dtype=torch.long)
        ea = torch.empty((0, EDGE_DIM), dtype=torch.float)
    d = Data(x=x, edge_index=ei, edge_attr=ea)
    if y is not None:
        d.y = torch.tensor([y], dtype=torch.float)
    return d


# ---------- scaffold split ----------
def scaffold_split(mols, frac=(0.8, 0.1, 0.1)):
    # note to self: same logic as DeepChem, biggest scaffold groups go to train first, fully deterministic
    groups = defaultdict(list)
    for i, m in enumerate(mols):
        groups[MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)].append(i)
    ordered = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n = len(mols)
    train_cut, valid_cut = frac[0] * n, (frac[0] + frac[1]) * n
    tr, va, te = [], [], []
    for g in ordered:
        if len(tr) + len(g) > train_cut:
            if len(tr) + len(va) + len(g) > valid_cut:
                te += g
            else:
                va += g
        else:
            tr += g
    return tr, va, te


# ---------- ESOL and BBBP ----------
PROPERTY = {
    "esol": dict(file="ESOL.csv", smiles="smiles",
                 target="measured log solubility in mols per litre", task="regression"),
    "bbbp": dict(file="BBBP.csv", smiles="smiles", target="p_np", task="classification"),
}


def build_property(name, raw_dir):
    cfg = PROPERTY[name]
    df = pd.read_csv(f"{raw_dir}/{cfg['file']}")
    n_rows = len(df)
    df = df[[cfg["smiles"], cfg["target"]]].dropna()
    n_missing = n_rows - len(df)
    mols, smiles, ys = [], [], []
    seen, n_bad, n_dup = set(), 0, 0
    for s, y in zip(df[cfg["smiles"]], df[cfg["target"]]):
        mol = clean_mol(s)
        if mol is None:
            n_bad += 1
            continue
        can = Chem.MolToSmiles(mol)
        if can in seen:
            n_dup += 1
            continue
        seen.add(can)
        mols.append(mol); smiles.append(can); ys.append(float(y))
    graphs = [mol_to_graph(m, y) for m, y in zip(mols, ys)]
    tr, va, te = scaffold_split(mols)
    info = dict(rows=n_rows, missing=n_missing, invalid=n_bad, duplicates=n_dup, kept=len(graphs),
                train=len(tr), val=len(va), test=len(te), task=cfg["task"])
    return dict(graphs=graphs, smiles=smiles, y=np.array(ys), train=tr, val=va, test=te, info=info)


# ---------- KIBA ----------
AA = "ABCDEFGHIKLMNOPQRSTUVWXYZ"  # 25 letters, index 0 is padding
AA_IDX = {c: i + 1 for i, c in enumerate(AA)}
VOCAB_SIZE = len(AA) + 1
MAX_LEN = 1000


def encode_protein(seq, max_len=MAX_LEN):
    t = torch.zeros(max_len, dtype=torch.long)
    for i, c in enumerate(seq[:max_len]):
        t[i] = AA_IDX.get(c, 0)  # note to self: unknown letters become padding
    return t


def build_kiba(raw_dir):
    d = f"{raw_dir}/KIBA"
    ligands = json.load(open(f"{d}/ligands_can.txt"))
    proteins = json.load(open(f"{d}/proteins.txt"))
    with open(f"{d}/Y", "rb") as f:
        Y = np.asarray(pickle.load(f, encoding="latin1"), dtype=float)
    drug_ids, prot_ids = list(ligands.keys()), list(proteins.keys())
    assert Y.shape == (len(drug_ids), len(prot_ids)), "Y shape does not match ligands and proteins"

    graphs = []
    for k in drug_ids:
        mol = clean_mol(ligands[k])
        assert mol is not None, f"drug {k} failed to parse"
        graphs.append(mol_to_graph(mol))
    prot_tokens = torch.stack([encode_protein(proteins[k]) for k in prot_ids])

    # note to self: the DeepDTA fold files index into the list of known (non-NaN) pairs, row-major order
    rows, cols = np.where(~np.isnan(Y))
    train_folds = json.load(open(f"{d}/folds/train_fold_setting1.txt"))
    test_idx = json.load(open(f"{d}/folds/test_fold_setting1.txt"))
    val_idx = train_folds[0]                                   # fold 0 is validation
    train_idx = [i for fold in train_folds[1:] for i in fold]  # folds 1-4 are training

    def pack(idx):
        idx = np.asarray(idx)
        return dict(drug=rows[idx], prot=cols[idx], y=Y[rows[idx], cols[idx]].astype(np.float32))

    return dict(graphs=graphs, prot_tokens=prot_tokens, drug_ids=drug_ids, prot_ids=prot_ids,
                train=pack(train_idx), val=pack(val_idx), test=pack(test_idx),
                info=dict(pairs=len(rows), train=len(train_idx), val=len(val_idx), test=len(test_idx)))


# ---------- cache on Drive ----------
def get_data(name, raw_dir, proc_dir):
    # note to self: weights_only=False because the cache holds PyG Data objects that I made myself
    path = f"{proc_dir}/{name}.pt"
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    out = build_kiba(raw_dir) if name == "kiba" else build_property(name, raw_dir)
    os.makedirs(proc_dir, exist_ok=True)
    torch.save(out, path)
    return out
