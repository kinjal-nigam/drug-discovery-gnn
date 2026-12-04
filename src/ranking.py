# ranking.py: candidates, RDKit descriptors, Lipinski, applicability domain, scoring
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Lipinski, Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

# note to self: one fingerprint generator, Morgan radius 2, same as the plan
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_chooser = rdMolStandardize.LargestFragmentChooser()

# note to self: group is only used for the sanity check (known kinase drugs should not land at the bottom)
CANDIDATES = [
    ("imatinib",   "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "kinase_drug"),
    ("gefitinib",  "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "kinase_drug"),
    ("erlotinib",  "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC", "kinase_drug"),
    ("sorafenib",  "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1", "kinase_drug"),
    ("sunitinib",  "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C", "kinase_drug"),
    ("lapatinib",  "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1", "kinase_drug"),
    ("dasatinib",  "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1", "kinase_drug"),
    ("aspirin",    "CC(=O)Oc1ccccc1C(=O)O", "other"),
    ("caffeine",   "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "other"),
    ("ibuprofen",  "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "other"),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1", "other"),
    ("palmitic_acid", "CCCCCCCCCCCCCCCC(=O)O", "other"),
]

def clean(smi):
    # note to self: parse + keep largest fragment, None if invalid
    mol = Chem.MolFromSmiles(smi)
    return None if mol is None else _chooser.choose(mol)

def descriptors(mol):
    return dict(mw=Descriptors.MolWt(mol), logp=Crippen.MolLogP(mol),
                hbd=Lipinski.NumHDonors(mol), hba=Lipinski.NumHAcceptors(mol),
                tpsa=rdMolDescriptors.CalcTPSA(mol),
                rotb=rdMolDescriptors.CalcNumRotatableBonds(mol))

def lipinski_violations(d):
    # note to self: rule of five, count how many are broken
    return int(d["mw"] > 500) + int(d["logp"] > 5) + int(d["hbd"] > 5) + int(d["hba"] > 10)

def fps_from_smiles(smiles):
    out = []
    for s in smiles:
        m = clean(s)
        if m is not None:
            out.append(_gen.GetFingerprint(m))
    return out

def max_sim(mol, ref_fps):
    return max(DataStructs.BulkTanimotoSimilarity(_gen.GetFingerprint(mol), ref_fps))

def _smiles_col(df):
    for c in df.columns:
        if c.lower() == "smiles":
            return c
    raise KeyError(f"no smiles column in {list(df.columns)}")

def load_reference_fps(raw):
    # note to self: reference sets = all molecules of each dataset (not only the train split), close enough for a flag
    ref = {}
    for name, fn in [("esol", "ESOL.csv"), ("bbbp", "BBBP.csv")]:
        df = pd.read_csv(f"{raw}/{fn}")
        ref[name] = fps_from_smiles(df[_smiles_col(df)].astype(str).tolist())
    with open(f"{raw}/KIBA/ligands_can.txt") as f:
        lig = json.load(f)
    ref["kiba"] = fps_from_smiles(list(lig.values()))
    return ref

def rank_score(row, w):
    # note to self: only active terms, weights renormalized to sum to 1
    active = {k: v for k, v in w.items() if row.get(k) is not None and v > 0}
    tot = sum(active.values())
    return sum(row[k] * v / tot for k, v in active.items())
