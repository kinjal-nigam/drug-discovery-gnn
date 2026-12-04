# Drug Discovery Using Graph Neural Networks

Molecular property prediction and drug-target affinity estimation with GCN and GAT, plus a small candidate-ranking demo.

Deep Learning course project, B.Tech Computer Science and Engineering (Artificial Intelligence), Gautam Buddha University.
Authors: Disha Sharma, Kinjal Nigam.

> **Disclaimer:** the ranking in this repository is computational prioritisation for further investigation. It does not establish that any molecule is safe, effective or suitable for clinical use.

## Report

The full two-column report (method, results, ranking demo and limitations) is here:
[Drug_Discovery_GNN_Report.pdf](report/Drug_Discovery_GNN_Report.pdf).
The LaTeX source is [report/main.tex](report/main.tex). It expects the four result figures in a `figures/` folder next to it, which are copies of the files in `results/figures/`.

[![Report preview](report/preview.png)](report/Drug_Discovery_GNN_Report.pdf)

## What this project does

Molecules are converted into graphs (atoms are nodes, bonds are edges) and fed to two graph neural networks:

- **GCN**: graph convolution with fixed, normalised neighbour aggregation.
- **GAT**: graph attention with learned weights over neighbours (4 heads).

Research question: can attention-based GNNs learn better molecular representations than GCNs, under equivalent conditions?

| Module | Dataset | Task | Status |
|---|---|---|---|
| Molecular property prediction | ESOL | Regression (water solubility) | Done, 3 seeds, scaffold split |
| Molecular property prediction | BBBP | Binary classification (blood-brain barrier) | Done, 3 seeds, scaffold split |
| Drug-target affinity | KIBA | Regression (affinity score) | Trained on a 10,000-pair subset, 1 seed |
| Candidate ranking | 12 hand-picked molecules, target EGFR | Weighted score | Demo only, not validated |

## Results

All numbers come from `results/runs.csv`, `results/summary_property.csv` and the files listed under Repository layout.

### ESOL (test set, scaffold split, mean +/- std over 3 seeds)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| GCN | 0.838 +/- 0.035 | 1.099 +/- 0.038 | 0.732 +/- 0.019 |
| GAT | 0.805 +/- 0.033 | 1.056 +/- 0.031 | 0.752 +/- 0.014 |

GAT is slightly ahead, but the RMSE gap (0.042) is barely larger than the seed-to-seed spread (0.038). Treat it as borderline.

![ESOL measured versus predicted log solubility, seed 0](results/figures/esol_scatter.png)

### BBBP (test set, scaffold split, mean +/- std over 3 seeds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| GCN | 0.645 +/- 0.030 | 0.641 +/- 0.021 | 0.728 +/- 0.051 | 0.681 +/- 0.034 | 0.677 +/- 0.026 |
| GAT | 0.657 +/- 0.030 | 0.655 +/- 0.032 | 0.728 +/- 0.010 | 0.689 +/- 0.021 | 0.698 +/- 0.017 |

The ROC-AUC gap (0.021) is inside the seed noise (0.026): no clear difference.

![BBBP ROC curves and confusion matrices, seed 0](results/figures/bbbp_roc_confusion.png)

### Training and validation loss (seed 0)

Training loss ends far below validation loss on ESOL and BBBP, so the models overfit these small datasets. BBBP validation loss is noisy from epoch to epoch.

![Loss curves for ESOL, BBBP and KIBA, seed 0](results/figures/loss_curves.png)

### Effect of tuning

With the default dropout of 0.2, GAT on ESOL did not learn properly (untuned test RMSE 2.296 +/- 0.190, kept in `results/runs_untuned.csv`). Validation loss became unstable at dropout 0.1 and 0.2, and at dropout 0.0 it was stable. Both models then got the same small grid (dropout 0.0, 0.1, 0.2 and learning rate 0.001, 0.003), chosen on validation loss only (`results/tuning.csv`). After tuning, GAT on ESOL reached RMSE 1.056. We think dropout interacts badly with attention and max-pool readout in this setup, but we did not prove this.

### KIBA (test set of 19,709 pairs, seed 0)

| Model | MSE | RMSE | MAE | CI |
|---|---|---|---|---|
| GCN + CNN | 0.510 | 0.714 | 0.502 | 0.706 |
| GAT + CNN | 0.491 | 0.701 | 0.485 | 0.711 |

Both models were trained on a random 10,000-pair subset of the 78,836 training pairs (about 13 percent), for 15 epochs, on CPU, with dropout 0.0 and learning rate 0.001. A 20,000-pair, 8-epoch dropout check (`results/tuning_kiba.csv`) preferred dropout 0.0 for both models. Both runs were still improving at the last epoch, and one seed gives no noise estimate, so there is no winner. Published KIBA models reach a concordance index (CI) of roughly 0.86 to 0.89, so these numbers are a reduced-data baseline, not a replication.

![KIBA predicted versus measured score, seed 0](results/figures_white/kiba_scatter.png)

### Candidate ranking demo (target EGFR, UniProt P00533)

Twelve molecules (7 known kinase inhibitors, 5 other molecules) were scored with the GAT checkpoints (seed 0): score = 0.7 x normalised predicted affinity + 0.3 x normalised predicted solubility. Normalisation is min-max over these 12 molecules. The BBB term and a toxicity term are switched off.

![Candidate ranking for EGFR at 0.7 affinity and 0.3 solubility](results/figures/ranking_P00533.png)

| Rank | Molecule | Group | Score | Lipinski violations | Outside ESOL domain |
|---|---|---|---|---|---|
| 1 | dasatinib | kinase drug | 0.88 | 0 | yes |
| 2 | erlotinib | kinase drug | 0.78 | 0 | yes |
| 3 | sorafenib | kinase drug | 0.76 | 1 | no |
| 4 | aspirin | other | 0.76 | 0 | no |
| 5 | imatinib | kinase drug | 0.75 | 0 | yes |
| 6 | paracetamol | other | 0.73 | 0 | no |
| 7 | lapatinib | kinase drug | 0.65 | 2 | yes |
| 8 | sunitinib | kinase drug | 0.63 | 0 | yes |
| 9 | caffeine | other | 0.60 | 0 | no |
| 10 | gefitinib | kinase drug | 0.57 | 0 | yes |
| 11 | ibuprofen | other | 0.51 | 0 | no |
| 12 | palmitic acid | other | 0.06 | 1 | no |

Weight sensitivity (Spearman correlation against the 0.5/0.5 ranking):

| Affinity weight | Top 3 | Rank correlation |
|---|---|---|
| 0.3 | aspirin, caffeine, paracetamol | 0.94 |
| 0.5 (base) | aspirin, dasatinib, paracetamol | 1.00 |
| 0.7 (shown above) | dasatinib, erlotinib, sorafenib | 0.66 |
| 0.9 | dasatinib, erlotinib, sorafenib | 0.34 |

How to read this ranking:

- The order depends strongly on the weights. The 0.7/0.3 weights are illustrative and were chosen after the sanity check (known kinase inhibitors should not rank at the bottom), so they are not validated.
- Sorafenib and aspirin tie at 0.76, and gefitinib, a known EGFR inhibitor, ranks 10th of 12.
- Sunitinib is part of the KIBA data, and caffeine and paracetamol appear in the ESOL and BBBP data, so those molecules are not held-out checks.
- A molecule is flagged as outside a model's domain when its maximum Tanimoto similarity (Morgan fingerprint, radius 2, 2048 bits) to that model's dataset is below 0.3. Six of the seven kinase inhibitors are outside the ESOL domain, so their solubility predictions are unreliable.

## Method summary

- **Cleaning:** RDKit parse, keep the largest fragment, drop invalid SMILES, remove duplicates. ESOL: 1,128 raw, 1,117 after cleaning. BBBP: 2,050 raw (11 unparseable SMILES, 73 duplicates), 1,966 after cleaning, about 76 percent positive.
- **Graphs:** 30 node features (atom type, degree, formal charge, hybridisation, aromaticity, hydrogen count, ring membership) and 3 edge features (bond order, conjugation, ring membership). Edge features are stored but not used by the current GCN and GAT layers.
- **Splits:** deterministic Murcko scaffold split, 80/10/10 for ESOL (893/112/112) and BBBP (1,572/197/197). KIBA uses the DeepDTA setting-1 split (random pairs, warm start): 78,836 train, 19,709 validation, 19,709 test.
- **Encoders:** two GCN or GAT layers (hidden size 128), then mean and max pooling concatenated (256 dimensions). Protein sequences are tokenised by amino acid (length 1,000) and passed through an embedding and three 1D convolutions with global max pooling (96 dimensions).
- **Heads:** property head Linear(256,128), ReLU, Dropout, Linear(128,1). Drug-target head on the concatenation of the drug and protein vectors: Linear(352,256), ReLU, Dropout, Linear(256,1).
- **Parameters:** property models 53,505 (GCN) and 54,017 (GAT). Drug-target models 194,881 (GCN) and 195,393 (GAT).
- **Training:** Adam, weight decay 0.00001, batch size 64 (property) and 256 (KIBA), early stopping on validation loss. ESOL and KIBA targets are standardised with training-set statistics. BBBP uses a weighted binary cross-entropy loss. KIBA also uses ReduceLROnPlateau.
- **KIBA score direction:** a higher score means stronger binding in this dataset version (checked on staurosporine).

## Repository layout

```
drug-discovery-gnn/
├── README.md
├── implementationPlan.md
├── requirements.txt
├── .gitignore
├── report/
│   ├── Drug_Discovery_GNN_Report.pdf
│   ├── main.tex                # LaTeX source (IEEEtran, two columns)
│   └── preview.png
├── notebooks/
│   └── main.ipynb              # Colab notebook, run top to bottom
├── src/
│   ├── data.py                 # cleaning, graphs, scaffold split, KIBA loader, protein tokens
│   ├── models.py               # GNN encoder, property net, protein CNN, drug-target net
│   ├── train.py                # training loops, metrics, run logging
│   └── ranking.py              # candidates, descriptors, Lipinski, applicability domain, scoring
└── results/
    ├── runs.csv                # 12 tuned property runs and 2 KIBA runs
    ├── runs_untuned.csv        # 12 untuned property runs (before tuning)
    ├── tuning.csv              # ESOL and BBBP tuning grid
    ├── tuning_kiba.csv         # KIBA dropout check
    ├── summary_property.csv    # mean and std tables for ESOL and BBBP
    ├── candidates_chem.csv     # descriptors, Lipinski and similarity for the 12 candidates
    ├── ranking_P00533.csv      # ranking at 0.5 / 0.5 weights
    ├── ranking_P00533_w07.csv  # ranking at 0.7 / 0.3 weights
    ├── figures/                # PNG figures shown in this README
    └── preds/                  # test predictions and loss curves per run (.npz)
```

The folders `data/` and `checkpoints/` are not uploaded (see `.gitignore`).

## How to reproduce

1. Open `notebooks/main.ipynb` in Google Colab. A GPU runtime (T4) is used for ESOL and BBBP. The KIBA runs reported here were done on CPU.
2. Run the first cell (session restart cell) at the start of every session. It mounts Google Drive, adds `src/` to the path, installs the packages and defines `PROJECT`, `DEVICE` and `set_seed`.
3. Put the datasets in `data/raw/`:
   - ESOL: `delaney-processed.csv` from the DeepChem repository
   - BBBP: `BBBP.csv` from DeepChem datasets
   - KIBA: `ligands_can.txt`, `proteins.txt`, `Y` and the fold files from the DeepDTA repository (`data/kiba/`)
4. Run the notebook cells in order: preprocessing, models, ESOL and BBBP runs, KIBA runs, ranking.
5. Seeds 0, 1 and 2 are used for the property runs. Every run appends one row to `results/runs.csv`, and finished runs are skipped after a Colab reset.

Environment used: Python 3.13, PyTorch 2.14.1, PyTorch Geometric 2.8.1, RDKit 2026.09.3, plus lifelines, scikit-learn, pandas, NumPy and Matplotlib.

## Limitations

- Property models use only three seeds and small scaffold-split test sets (112 ESOL and 197 BBBP molecules). The GCN versus GAT gaps are small, and no definitive winner can be named.
- KIBA used a 10,000-pair training subset, one seed and a warm-start split, where the same drugs and proteins appear in training and test.
- KIBA predictions are compressed towards the mean (about 9.5 to 13.6 predicted against measured scores of 6.1 to 16.1).
- Edge features are not used by the current GCN and GAT layers.
- The ranking has 12 molecules, one target, no ground truth and illustrative weights. Most kinase inhibitors are outside the ESOL training domain.
- The explanation for GAT's sensitivity to dropout is a hypothesis.

## Next steps

Full KIBA training on all 78,836 pairs, several seeds, an edge-aware GNN variant, attention visualisation with an atom-masking check, a cold-drug KIBA split, and a ranking validated against known bioactivity data.

## References

- Velickovic et al., Graph Attention Networks, https://arxiv.org/abs/1710.10903
- Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks, https://arxiv.org/abs/1609.02907
- Nguyen et al., GraphDTA, Bioinformatics 2021, https://academic.oup.com/bioinformatics/article/37/8/1140/5942970
- Ozturk et al., DeepDTA, https://arxiv.org/abs/1801.10193
- Wu et al., MoleculeNet, https://arxiv.org/abs/1703.00564
- PyTorch Geometric, https://pytorch-geometric.readthedocs.io/
- RDKit, https://www.rdkit.org/docs/
