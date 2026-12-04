# models.py: GCN / GAT encoder, property model, protein CNN, drug-target model
# note to self: GCN and GAT share everything except the conv layer, so the comparison stays fair

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool

from data import VOCAB_SIZE


class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hid=128, kind="gcn", heads=4, drop=0.2):
        super().__init__()
        assert kind in ("gcn", "gat")
        if kind == "gcn":
            self.c1, self.c2 = GCNConv(in_dim, hid), GCNConv(hid, hid)
            self.act = nn.ReLU()
        else:
            # note to self: hid // heads per head with concat, so the total width equals the GCN width
            assert hid % heads == 0
            self.c1 = GATConv(in_dim, hid // heads, heads=heads)
            self.c2 = GATConv(hid, hid // heads, heads=heads)
            self.act = nn.ELU()
        self.drop = nn.Dropout(drop)
        self.out_dim = hid * 2  # mean pooling + max pooling

    def forward(self, d):
        h = self.drop(self.act(self.c1(d.x, d.edge_index)))
        h = self.drop(self.act(self.c2(h, d.edge_index)))
        return torch.cat([global_mean_pool(h, d.batch), global_max_pool(h, d.batch)], dim=1)


class PropertyNet(nn.Module):
    # note to self: one output neuron, MSE for ESOL and BCE-with-logits for BBBP decide what it means
    def __init__(self, in_dim, kind="gcn", hid=128, heads=4, drop=0.2):
        super().__init__()
        self.enc = GNNEncoder(in_dim, hid, kind, heads, drop)
        self.head = nn.Sequential(nn.Linear(self.enc.out_dim, hid), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(hid, 1))

    def forward(self, d):
        return self.head(self.enc(d)).squeeze(-1)


class ProteinCNN(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE, emb=64, filt=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.cnn = nn.Sequential(
            nn.Conv1d(emb, filt, 8), nn.ReLU(),
            nn.Conv1d(filt, filt * 2, 8), nn.ReLU(),
            nn.Conv1d(filt * 2, filt * 3, 8), nn.ReLU())
        self.out_dim = filt * 3

    def forward(self, seq):
        # note to self: (B, L) tokens -> (B, L, emb) -> (B, emb, L) -> conv -> max over the length
        return self.cnn(self.emb(seq).transpose(1, 2)).max(dim=2).values


class DTINet(nn.Module):
    def __init__(self, in_dim, kind="gcn", hid=128, heads=4, drop=0.2):
        super().__init__()
        self.drug = GNNEncoder(in_dim, hid, kind, heads, drop)
        self.prot = ProteinCNN()
        self.head = nn.Sequential(
            nn.Linear(self.drug.out_dim + self.prot.out_dim, 256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, 1))

    def forward(self, d, seq):
        z = torch.cat([self.drug(d), self.prot(seq)], dim=1)
        return self.head(z).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
