\# Implementation Plan: Drug Discovery Using Graph Neural Networks



\*\*Title:\*\* Drug Discovery Using Graph Neural Networks: Molecular Property Prediction and Drug-Target Affinity Prediction

\*\*Team:\*\* 2 people, working together on one shared laptop, one step at a time

\*\*Deadline:\*\* Friday 2026-12-04 (about 24 hours from planning start, Thu 2026-12-03 \~13:00 IST)

\*\*Compute:\*\* Google Colab free tier

\*\*Status legend:\*\* \[ ] todo, \[\~] in progress, \[x] done, \[-] cut



This file is the single source of truth for scope, decisions and progress. Update the checkboxes and the Decisions Log as we go.



\---



\## 1. Project Overview



Build a deep learning pipeline that represents molecules as graphs and uses GNNs to predict molecular properties and drug-target binding affinity, then ranks candidate molecules.



\- \*\*Nodes:\*\* atoms. \*\*Edges:\*\* bonds.

\- \*\*Node features:\*\* atomic number, degree, formal charge, hybridization, aromaticity, attached hydrogens, ring membership.

\- \*\*Edge features (computed, see Decision D4):\*\* bond type, conjugation, ring membership.



\*\*Models:\*\* GCN and GAT (PyTorch Geometric), plus a 1D CNN protein encoder for drug-target affinity.



\*\*Primary research question:\*\* Do attention-based GNNs (GAT) learn better molecular representations than GCN for molecular property prediction and drug-target affinity estimation, under equivalent conditions?



\*\*Three modules:\*\*

1\. Molecular property prediction (ESOL, BBBP)

2\. Drug-target affinity prediction (KIBA)

3\. Candidate molecule prioritization



\*\*Pipeline:\*\* datasets (SMILES, protein sequences) -> RDKit graphs + protein tokens -> GCN/GAT -> property heads + DTI head -> multi-criteria ranking -> results, metrics, figures.



\---



\## 2. Datasets



| Dataset | Task | Target | Size |

|---|---|---|---|

| ESOL | Regression | Water solubility | \~1,128 molecules |

| BBBP | Binary classification | Blood-brain barrier penetration | \~2,053 molecules |

| KIBA | Regression | Drug-target affinity (KIBA score) | 2,111 drugs, 229 targets, 118,254 pairs |



Optional, not in scope: Tox21 (toxicity), BindingDB (large-scale expansion), ESM-2 embeddings.



\*\*Known data caveats (read before coding):\*\*

\- BBBP has a handful of SMILES that RDKit fails to parse. Expect to drop them and log how many.

\- KIBA scores are a combined bioactivity score, not raw IC50/Ki/Kd. The direction of "stronger binding" must be confirmed and recorded (Decision D5) before any ranking is done, otherwise the ranking can be inverted.

\- The standard KIBA benchmark split (DeepDTA/GraphDTA) is a random 80/20 split of pairs. The same drugs and proteins appear in train and test, so it measures warm-start performance only. We report it for comparability and state this limitation in the presentation.



\---



\## 3. Technology Stack



| Component | Tool |

|---|---|

| Language | Python |

| Deep learning | PyTorch |

| Graph learning | PyTorch Geometric (GCNConv, GATConv/GATv2Conv) |

| Chemistry | RDKit |

| Data | Pandas, NumPy |

| Metrics | scikit-learn, plus a concordance index implementation (lifelines or own) |

| Plots | Matplotlib, Seaborn |

| Protein handling | Plain integer tokenization (Biopython only if needed) |

| Tracking | CSV result logs per run (TensorBoard optional) |



Everything is developed in Colab first, then moved to the GitHub repo.



\---



\## 4. Decisions Log



| ID | Decision | Reason | Status |

|---|---|---|---|

| D1 | Datasets: ESOL, BBBP, KIBA only | Covers regression, classification, DTI | Fixed |

| D2 | Scaffold split (Murcko, deterministic) for ESOL and BBBP | Tests generalization to new scaffolds; reproducible | Fixed |

| D3 | 3 random seeds for ESOL and BBBP, report mean +/- std. KIBA: 1 seed, 3 if time allows | Small datasets give noisy GCN-vs-GAT gaps | Fixed |

| D4 | Edge features: MVP drops them for BOTH models. Stretch: edge-aware variant (GATv2Conv with edge\_dim, GINEConv for GCN side) | GCNConv cannot use edge features; computing them and ignoring them would weaken the fair comparison | Fixed for MVP |

| D5 | KIBA score direction | Must verify on a few known strong binders and note here which direction means stronger binding | OPEN |

| D6 | KIBA split: standard random 80/20 (warm start) as main result. Stretch: cold-drug scaffold split | Comparability with GraphDTA-style work, honest limitation noted | Fixed |

| D7 | Readout: mean + max pooling concatenated, same for both models | Cheap improvement over mean only | Fixed |

| D8 | Tuning: same small budget for both models (e.g. 3 hidden sizes, 2 head counts for GAT) | Avoids favoring one architecture | Fixed |

| D9 | Ranking: BBB term OFF by default; toxicity term only if a Tox21 model exists; weights renormalized over active terms | Avoids arbitrary or invalid weights | Fixed |



\---



\## 5. Sequential Task Order (24-hour plan)



We work together on one laptop. Steps are done strictly in order, and a step is only checked off when its "done when" line is true. Effort estimates exclude Colab waiting time.



| Step | Task | Effort | Priority |

|---|---|---|---|

| 1 | Laptop folder + GitHub repo skeleton | 15 min | Must |

| 2 | Colab notebook, T4, session restart cell | 20 min | Must |

| 3 | Download ESOL, BBBP, KIBA and inspect them (resolve D5) | 30 min | Must |

| 4 | Preprocessing: featurizer, graphs, scaffold split, KIBA tokenizer | 60 min | Must |

| 5 | Models and training loop (GCN, GAT, protein CNN, DTI) | 60 min | Must |

| 6 | ESOL runs: GCN vs GAT, 3 seeds | 45 min | Must |

| 7 | BBBP runs: GCN vs GAT, 3 seeds | 45 min | Must |

| 8 | KIBA runs: GCN+CNN and GAT+CNN | 90-120 min | Must |

| 9 | Candidate ranking module with safeguards | 45 min | Must |

| 10 | Presentation draft | 90 min | Must |

| 11 | Stretch: attention + masking, hidden-dim and head sweeps, ablation, cold-drug KIBA split | as time allows | Cut first |

| 12 | Final cleanup: README, push all files to GitHub, rehearse | 30 min | Must |



Done-when conditions:

\- Step 1: GitHub repo shows README.md, requirements.txt, implementationPlan.md, .gitignore

\- Step 2: restart cell runs clean, prints the T4 GPU name and library versions

\- Step 3: three datasets are in Drive `data/raw`, row counts match the Datasets section, D5 is recorded

\- Step 4: one graph prints correct shapes, scaffold split has zero overlap, KIBA pairs load with token tensors

\- Step 5: one GCN, one GAT and one DTI forward pass run on a single batch without error

\- Step 6 and 7: `results/runs.csv` has 12 rows (2 datasets x 2 models x 3 seeds)

\- Step 8: `runs.csv` has KIBA rows for both variants with MSE, RMSE, MAE, CI

\- Step 9: ranked table, weight-sensitivity check and applicability flags are produced

\- Step 10: slides cover problem, data, methods, results, ranking demo, limitations

\- Step 12: GitHub repo matches the Drive working copy



\### Cut line (decide after Step 9 at the latest)



\*\*Must complete (MVP):\*\*

\- \[ ] Preprocessing for ESOL, BBBP, KIBA

\- \[ ] GCN and GAT on ESOL and BBBP, 3 seeds, scaffold split

\- \[ ] GCN+CNN and GAT+CNN on KIBA, standard split

\- \[ ] GCN vs GAT comparison tables

\- \[ ] Candidate ranking module with the safeguards in Section 9

\- \[ ] Presentation with a limitations slide



\*\*Do if time allows:\*\*

\- \[ ] Attention visualization with masking check

\- \[ ] Hidden-dimension and head-count experiments

\- \[ ] Ablation: drug only, protein only, combined

\- \[ ] KIBA cold-drug split

\- \[ ] Edge-aware variant (D4 stretch)



\*\*Cut first if behind schedule:\*\* KIBA multiple seeds, ablation, cold-drug split, Streamlit demo, ESM-2, BindingDB.



\*\*Colab risk on KIBA:\*\* 118k pairs on a free GPU is the bottleneck. Mitigations: precompute and cache all drug graphs once, use batch size 128+, cap at a fixed epoch budget (e.g. 50 with early stopping), save checkpoints to Drive every few epochs so a disconnect does not lose the run. If time is short, train on a documented random subset and say so in the presentation.



\---



\## 6. Implementation Phases



\### Phase 1: Data and preprocessing (Steps 3-4)



\- \[ ] Load ESOL, BBBP, KIBA

\- \[ ] Remove invalid SMILES (log counts), handle missing targets, drop duplicates where appropriate

\- \[ ] Standardize structures (RDKit sanitize, largest fragment)

\- \[ ] Check BBBP class imbalance, record ratio

\- \[ ] Normalize ESOL targets using training-set mean and std only

\- \[ ] Scaffold split (deterministic) for ESOL and BBBP

\- \[ ] Convert each molecule to a PyG `Data(x, edge\_index, edge\_attr, y)`

\- \[ ] Cache processed datasets to disk



Reference snippets:



```python

from rdkit import Chem

import torch

from torch\_geometric.data import Data



ATOM\_LIST = \[6, 7, 8, 9, 15, 16, 17, 35, 53]  # note to self: fixed list, same for all datasets



def one\_hot(x, choices):

&#x20;   # note to self: last slot is "other" so unseen atoms don't crash

&#x20;   v = \[0] \* (len(choices) + 1)

&#x20;   v\[choices.index(x) if x in choices else -1] = 1

&#x20;   return v



def atom\_feats(a):

&#x20;   return (one\_hot(a.GetAtomicNum(), ATOM\_LIST)

&#x20;           + one\_hot(a.GetDegree(), \[0, 1, 2, 3, 4, 5])

&#x20;           + one\_hot(a.GetFormalCharge(), \[-1, 0, 1])

&#x20;           + one\_hot(str(a.GetHybridization()), \["SP", "SP2", "SP3", "SP3D", "SP3D2"])

&#x20;           + \[int(a.GetIsAromatic()), a.GetTotalNumHs(), int(a.IsInRing())])



def smiles\_to\_graph(smi, y=None):

&#x20;   mol = Chem.MolFromSmiles(smi)

&#x20;   if mol is None:

&#x20;       return None  # note to self: count these and log them

&#x20;   x = torch.tensor(\[atom\_feats(a) for a in mol.GetAtoms()], dtype=torch.float)

&#x20;   ei, ea = \[], \[]

&#x20;   for b in mol.GetBonds():

&#x20;       i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()

&#x20;       f = \[b.GetBondTypeAsDouble(), int(b.GetIsConjugated()), int(b.IsInRing())]

&#x20;       ei += \[\[i, j], \[j, i]]; ea += \[f, f]

&#x20;   ei = torch.tensor(ei, dtype=torch.long).t().contiguous()

&#x20;   ea = torch.tensor(ea, dtype=torch.float)

&#x20;   return Data(x=x, edge\_index=ei, edge\_attr=ea,

&#x20;               y=None if y is None else torch.tensor(\[y], dtype=torch.float))

```



```python

from rdkit.Chem.Scaffolds import MurckoScaffold

from collections import defaultdict



def scaffold\_split(smiles, frac=(0.8, 0.1, 0.1)):

&#x20;   # note to self: biggest scaffold groups go to train first, so split is deterministic

&#x20;   groups = defaultdict(list)

&#x20;   for i, s in enumerate(smiles):

&#x20;       groups\[MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)].append(i)

&#x20;   ordered = sorted(groups.values(), key=lambda g: (-len(g), g\[0]))

&#x20;   n = len(smiles); tr, va, te = \[], \[], \[]

&#x20;   for g in ordered:

&#x20;       if len(tr) + len(g) <= frac\[0] \* n: tr += g

&#x20;       elif len(va) + len(g) <= frac\[1] \* n: va += g

&#x20;       else: te += g

&#x20;   return tr, va, te

```



\### Phase 2: GCN



Layer rule: `H(l+1) = sigma( D^-1/2 (A + I) D^-1/2 H(l) W(l) )`



Architecture: Input graph -> GCNConv -> ReLU + Dropout -> GCNConv -> ReLU + Dropout -> mean+max pooling -> FC -> prediction head.



\- \[ ] Regression head for ESOL (MSE loss)

\- \[ ] Classification head for BBBP (BCEWithLogitsLoss, use `pos\_weight` if imbalance is notable)



\### Phase 3: GAT



Attention: `alpha\_ij = softmax\_j( e\_ij )` over neighbors of atom i, with multiple heads.



Architecture: Input graph -> GATConv (multi-head) -> ELU + Dropout -> GATConv -> mean+max pooling -> FC -> prediction head.



\- \[ ] Same splits, hidden size, optimizer, epochs, early stopping rule as GCN (Decision D8)

\- \[ ] Attention weights are not assumed to equal chemical importance; they are validated in Phase 7



```python

import torch, torch.nn as nn

from torch\_geometric.nn import GCNConv, GATConv, global\_mean\_pool, global\_max\_pool



class GNN(nn.Module):

&#x20;   def \_\_init\_\_(self, in\_dim, hid=128, kind="gcn", heads=4, drop=0.2):

&#x20;       super().\_\_init\_\_()

&#x20;       # note to self: GAT hidden is hid//heads per head so total width matches GCN

&#x20;       if kind == "gcn":

&#x20;           self.c1, self.c2 = GCNConv(in\_dim, hid), GCNConv(hid, hid)

&#x20;           self.act = nn.ReLU()

&#x20;       else:

&#x20;           self.c1 = GATConv(in\_dim, hid // heads, heads=heads)

&#x20;           self.c2 = GATConv(hid, hid // heads, heads=heads)

&#x20;           self.act = nn.ELU()

&#x20;       self.drop = nn.Dropout(drop)

&#x20;       self.out = hid \* 2  # mean + max pooling



&#x20;   def forward(self, d):

&#x20;       h = self.drop(self.act(self.c1(d.x, d.edge\_index)))

&#x20;       h = self.drop(self.act(self.c2(h, d.edge\_index)))

&#x20;       return torch.cat(\[global\_mean\_pool(h, d.batch), global\_max\_pool(h, d.batch)], dim=1)

```



\### Phase 4: Training and evaluation



Four configurations: ESOL x {GCN, GAT}, BBBP x {GCN, GAT}, each with 3 seeds.



| Task | Metrics |

|---|---|

| ESOL | MAE, RMSE, R2 |

| BBBP | Accuracy, Precision, Recall, F1, ROC-AUC |



Outputs:

\- \[ ] Training and validation loss curves

\- \[ ] BBBP confusion matrix and ROC curves

\- \[ ] ESOL actual vs predicted scatter

\- \[ ] Comparison table with mean +/- std over seeds

\- \[ ] Note whether differences are larger than seed-to-seed spread. If not, state "no clear difference" instead of declaring a winner



\### Phase 5: Drug-target affinity on KIBA



\- Drug encoder: GCN or GAT from Phase 3, output `Z\_d`

\- Protein encoder: amino acid tokenization (cap sequence length, e.g. 1000, pad/truncate) -> embedding -> 1D CNN layers -> global max pooling, output `Z\_p`

\- Fusion: `Z = \[Z\_d || Z\_p]` -> Dense -> ReLU -> Dropout -> Dense -> affinity



Variants: GCN + CNN, GAT + CNN.

Training: MSE loss, Adam, early stopping on validation MSE, LR scheduler (ReduceLROnPlateau).

Metrics: MSE, RMSE, MAE, Concordance Index.



\- \[ ] Resolve D5 (score direction) and record it

\- \[ ] Standard benchmark split (random 80/20, validation carved from train)

\- \[ ] Both variants trained and evaluated

\- \[ ] Stretch: cold-drug scaffold split run



```python

class DTI(nn.Module):

&#x20;   def \_\_init\_\_(self, drug\_enc, vocab=26, emb=64, filt=32):

&#x20;       super().\_\_init\_\_()

&#x20;       self.drug = drug\_enc

&#x20;       self.emb = nn.Embedding(vocab, emb, padding\_idx=0)

&#x20;       # note to self: three conv layers with growing width, same idea as GraphDTA

&#x20;       self.cnn = nn.Sequential(

&#x20;           nn.Conv1d(emb, filt, 8), nn.ReLU(),

&#x20;           nn.Conv1d(filt, filt \* 2, 8), nn.ReLU(),

&#x20;           nn.Conv1d(filt \* 2, filt \* 3, 8), nn.ReLU())

&#x20;       self.head = nn.Sequential(

&#x20;           nn.Linear(drug\_enc.out + filt \* 3, 256), nn.ReLU(), nn.Dropout(0.2),

&#x20;           nn.Linear(256, 1))



&#x20;   def forward(self, d, seq):

&#x20;       zd = self.drug(d)

&#x20;       zp = self.cnn(self.emb(seq).transpose(1, 2)).max(dim=2).values

&#x20;       return self.head(torch.cat(\[zd, zp], dim=1)).squeeze(-1)

```



\### Phase 6: Candidate ranking



See Section 9 for the safeguards. Steps:

\- \[ ] Collect predictions per candidate: solubility (ESOL model), BBB probability (BBBP model, optional use), affinity (KIBA model), toxicity (only if Tox21 model exists)

\- \[ ] RDKit descriptors: molecular weight, LogP, HBD, HBA, TPSA, rotatable bonds

\- \[ ] Lipinski Rule of Five filter

\- \[ ] Applicability-domain check

\- \[ ] Weighted score, ranked table, bar chart, RDKit structure images of top candidates



\### Phase 7: Explainability (if time allows)



\- \[ ] Molecular graph visualization

\- \[ ] GAT attention visualization (highlight bonds with high attention)

\- \[ ] Atom-masking check: mask the top-attention atoms vs random atoms, compare prediction change. This is the test that tells us whether attention is informative or not

\- \[ ] Drug-target affinity heatmap for one selected protein

\- \[ ] Optional: Integrated Gradients



\---



\## 7. Experiments



| # | Comparison | Objective | Priority |

|---|---|---|---|

| 1 | GCN vs GAT on ESOL | Regression performance | Must |

| 2 | GCN vs GAT on BBBP | Classification performance | Must |

| 3 | GCN vs GAT on KIBA | Affinity prediction | Must |

| 4 | Candidate ranking with weight sensitivity | Check ranking is stable | Must |

| 5 | Attention visualization + masking test | Inspect learned representations | If time |

| 6 | Hidden dimensions | Model capacity | If time |

| 7 | Attention heads | GAT architecture | If time |

| 8 | Ablation: drug only, protein only, combined | Contribution of each encoder | If time |



\---



\## 8. Reproducibility Rules



\- Fixed seeds, seed list recorded: 0, 1, 2

\- Same split files, hidden sizes, optimizer, learning rate, epoch cap and early-stopping rule for GCN and GAT

\- Normalization statistics from the training set only

\- Every run writes one row to `results/runs.csv` with dataset, model, seed, hidden size, heads, metrics, and git commit or notebook version

\- Checkpoints saved per run



```python

import random, numpy as np, torch



def set\_seed(s):

&#x20;   # note to self: call this first in every training script

&#x20;   random.seed(s); np.random.seed(s); torch.manual\_seed(s); torch.cuda.manual\_seed\_all(s)

```



\---



\## 9. Candidate Ranking Safeguards



The affinity model (KIBA kinase inhibitors) and the property models (ESOL, BBBP) are trained on different chemical spaces. Applying property models to KIBA molecules can be out of distribution. Rules:



1\. \*\*Applicability domain:\*\* compute max Tanimoto similarity (Morgan fingerprint, radius 2) of each candidate to each model's training set. Flag candidates below a threshold (start with 0.3, record the choice) and show the flag in the table.

2\. \*\*BBB term:\*\* off by default. Switch on only when the intended application needs CNS penetration. A BBBP probability is not a general drug-quality measure.

3\. \*\*Toxicity term:\*\* only included if a Tox21 model is trained. Otherwise it is dropped.

4\. \*\*Weights:\*\* configurable. After dropping inactive terms, renormalize the remaining weights to sum to 1.

5\. \*\*Default illustrative weights (not scientifically universal):\*\* affinity 0.5, solubility 0.5 when BBB and toxicity are off. With all four active: affinity 0.40, solubility 0.20, BBB 0.15, toxicity 0.25.

6\. \*\*Validation (since there is no ground truth for the ranking):\*\*

&#x20;  - Weight sensitivity: perturb weights, report how stable the top-k is (e.g. rank correlation or top-k overlap)

&#x20;  - Sanity check: include a few known approved drugs and check they are not ranked at the very bottom

7\. \*\*Score direction:\*\* affinity is converted so that higher normalized score always means stronger predicted binding, using the direction recorded in D5.



```python

def rank\_score(row, w):

&#x20;   # note to self: only use terms that are active, then renormalize weights

&#x20;   active = {k: v for k, v in w.items() if row.get(k) is not None and v > 0}

&#x20;   tot = sum(active.values())

&#x20;   return sum(row\[k] \* v / tot for k, v in active.items())

```



\*\*Disclaimer (keep in presentation and README):\*\* the ranking is computational prioritization for further investigation. It does not establish that a candidate is safe, effective, or suitable for clinical use.



\---



\## 10. Folder Structure (laptop, Drive and GitHub all use this)



Collapsed from the original 25-file layout into 5 modules for the one-day sprint. Behavior is identical; seeds and hyperparameters live at the top of the notebook instead of in config files.



```

drug-discovery-gnn/

├── README.md

├── implementationPlan.md

├── requirements.txt

├── .gitignore

├── notebooks/

│   └── main.ipynb          # single Colab notebook, run top to bottom

├── src/

│   ├── data.py             # featurizer, graph builder, scaffold split, KIBA loader, protein tokenizer

│   ├── models.py           # GCN, GAT, protein CNN, DTI model

│   ├── train.py            # training loop, metrics, seeds, run logging

│   ├── ranking.py          # descriptors, Lipinski, applicability domain, scoring

│   └── viz.py              # plots, molecule images, attention maps

├── data/

│   ├── raw/                # ESOL, BBBP, KIBA files (kept off GitHub)

│   └── processed/          # cached graphs (kept off GitHub)

├── checkpoints/            # model weights (kept off GitHub)

└── results/

&#x20;   ├── runs.csv

&#x20;   └── figures/

```



`.gitignore` contents:



```

data/

checkpoints/

\_\_pycache\_\_/

.ipynb\_checkpoints/

\*.pt

```



GitHub web does not upload empty folders. Folders appear in the repo as soon as a file is uploaded into them.



\---



\## 11. Deliverables



\- \[ ] Preprocessed graph datasets

\- \[ ] GCN and GAT for ESOL and BBBP

\- \[ ] Drug-target affinity model (GNN + protein CNN) on KIBA

\- \[ ] Comparative evaluation with mean +/- std

\- \[ ] Candidate ranking module with safeguards

\- \[ ] Visualizations (loss curves, ROC, scatter, ranking chart, and attention if completed)

\- \[ ] Presentation (slides) including limitations

\- \[ ] README and GitHub repo (final push via GitHub web)



\*\*Final demonstration:\*\* the user selects a protein target and supplies candidate SMILES. The system builds graphs, predicts properties and affinity, flags out-of-domain candidates, and outputs a ranked list for further research.



\---



\## 12. Risks



| Risk | Impact | Mitigation |

|---|---|---|

| Colab disconnects during KIBA training | Lost run | Checkpoint to Drive every few epochs, cap epochs |

| Not enough time for all experiments | Incomplete project | Follow the cut line, decide after Step 9 |

| GCN vs GAT gap within noise | No clear winner | Report honestly, 3 seeds, mean +/- std |

| KIBA score direction wrong | Inverted ranking | Resolve D5 early with known binders |

| KIBA random split inflates results | Overclaiming | State warm-start limitation, add cold-drug split if time |

| Property models out of domain on KIBA molecules | Unreliable ranking inputs | Applicability-domain flag |

| Work lost on Colab reset or Drive and GitHub drifting apart | Lost time | Drive is the working copy, restart cell every session, push to GitHub at each milestone |



\---



\## 13. References



| Resource | Relevance |

|---|---|

| Velickovic et al., Graph Attention Networks, https://arxiv.org/abs/1710.10903 | GAT |

| Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks, https://arxiv.org/abs/1609.02907 | GCN |

| Nguyen et al., GraphDTA, Bioinformatics 2021, https://academic.oup.com/bioinformatics/article/37/8/1140/5942970 | GNN-based affinity prediction |

| Ozturk et al., DeepDTA, https://arxiv.org/abs/1801.10193 | KIBA benchmark splits |

| Wu et al., MoleculeNet, https://arxiv.org/abs/1703.00564 | ESOL, BBBP |

| PyTorch Geometric docs, https://pytorch-geometric.readthedocs.io/ | Implementation |

| RDKit docs, https://www.rdkit.org/docs/ | Chemistry tooling |

| DeepChem MoleculeNet docs, https://deepchem.readthedocs.io/en/stable/api\_reference/moleculenet.html | Dataset access |



\---



\## 14. Progress Tracker



| Step | Task | Status | Notes |

|---|---|---|---|

| 1 | Laptop folder + GitHub skeleton | \[ ] | |

| 2 | Colab notebook + restart cell | \[ ] | |

| 3 | Datasets downloaded, D5 resolved | \[ ] | |

| 4 | Preprocessing | \[ ] | |

| 5 | Models and training loop | \[ ] | |

| 6 | ESOL runs | \[ ] | |

| 7 | BBBP runs | \[ ] | |

| 8 | KIBA runs | \[ ] | |

| 9 | Ranking module | \[ ] | |

| 10 | Presentation draft | \[ ] | |

| 11 | Stretch items | \[ ] | |

| 12 | Final cleanup and push | \[ ] | |



\---



\## 15. Colab Session Restart Cell and Sync Routine



Colab on the free tier resets the runtime without warning. `/content` is wiped, Google Drive is not. Rules:

\- Runtime must be set to T4 each new session: Runtime, Change runtime type, T4 GPU.

\- The working copy of the project lives on Drive at `MyDrive/drug-discovery-gnn`.

\- The first cell of `main.ipynb` is the restart cell below. Run it after every reset, before anything else.



```python

\# ===== SESSION RESTART CELL: run this first, every time the runtime resets =====

\# note to self: /content is wiped on reset, Drive is not. Everything important lives on Drive.

%load\_ext autoreload

%autoreload 2



\# 1. GPU check (set Runtime > Change runtime type > T4 GPU first)

import torch

assert torch.cuda.is\_available(), "No GPU: switch runtime to T4 and rerun"

print("GPU:", torch.cuda.get\_device\_name(0))



\# 2. mount Drive and enter the project folder

import os, sys

from google.colab import drive

drive.mount("/content/drive")

PROJECT = "/content/drive/MyDrive/drug-discovery-gnn"

for d in \["src", "data/raw", "data/processed", "results/figures", "checkpoints", "notebooks"]:

&#x20;   os.makedirs(f"{PROJECT}/{d}", exist\_ok=True)

os.chdir(PROJECT)

if f"{PROJECT}/src" not in sys.path:

&#x20;   sys.path.insert(0, f"{PROJECT}/src")



\# 3. install packages (PyG needs no extra wheels for GCNConv and GATConv)

import subprocess

subprocess.run(\[sys.executable, "-m", "pip", "install", "-q",

&#x20;               "torch\_geometric", "rdkit", "lifelines"], check=True)



\# 4. device, seed helper, version printout

import random, numpy as np

DEVICE = torch.device("cuda")

def set\_seed(s):

&#x20;   # note to self: call before every run

&#x20;   random.seed(s); np.random.seed(s); torch.manual\_seed(s); torch.cuda.manual\_seed\_all(s)

import torch\_geometric, rdkit

print("torch", torch.\_\_version\_\_, "| PyG", torch\_geometric.\_\_version\_\_, "| RDKit", rdkit.\_\_version\_\_)

print("Project folder:", os.getcwd())

```



Training rule: every long run saves a checkpoint to `checkpoints/` every few epochs and appends its result row to `results/runs.csv` on Drive, so a reset never loses finished work.



Sync routine (Drive to laptop to GitHub web), done after Steps 4, 5, 8, 9 and at the end:

1\. In Drive, download the changed files from `src/`, the notebook, and `results/`.

2\. Copy them into the matching folders in the laptop project folder.

3\. On GitHub, open the repo, Add file, Upload files, drag the files or folders in, commit with a message like "step 5: models and training loop".

4\. Never upload `data/` or `checkpoints/`.

