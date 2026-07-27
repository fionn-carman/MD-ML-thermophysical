from __future__ import annotations

import os

# RDKit and the current PyTorch build each link OpenMP on macOS.  The benchmark executes them
# in isolated processes and sets this compatibility switch before either library is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, NNConv, global_mean_pool


def graph_from_smiles(smiles: str, target: float | None = None, seed: int = 20260624) -> Data:
    """3D graph per SI Table S2, using deterministic ETKDG/MMFF geometry."""
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    if AllChem.EmbedMolecule(molecule, parameters) != 0:
        parameters.useRandomCoords = True
        if AllChem.EmbedMolecule(molecule, parameters) != 0:
            raise ValueError(f"Could not embed {smiles!r}")
    AllChem.MMFFOptimizeMolecule(molecule)
    conformer = molecule.GetConformer()
    properties = AllChem.MMFFGetMoleculeProperties(molecule)
    nodes = []
    for atom in molecule.GetAtoms():
        index = atom.GetIdx()
        nodes.append([
            atom.GetAtomicNum(), atom.GetDegree(), atom.GetTotalValence(), atom.GetFormalCharge(), int(atom.GetIsAromatic()),
            properties.GetMMFFPartialCharge(index), int(atom.GetHybridization()), atom.GetTotalNumHs(), int(atom.IsInRing()),
            int(atom.GetChiralTag()), atom.GetAtomicNum() ** 0.5,
            sum(neighbour.GetAtomicNum() == 6 for neighbour in atom.GetNeighbors()),
            sum(neighbour.GetAtomicNum() == 8 for neighbour in atom.GetNeighbors()),
        ])
    edges, edge_values = [], []
    for bond in molecule.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        point_a, point_b = conformer.GetAtomPosition(begin), conformer.GetAtomPosition(end)
        attributes = [
            float(point_a.Distance(point_b)), int(bond.GetIsConjugated()), float(bond.GetBondTypeAsDouble()),
            float(bond.GetBondTypeAsDouble()), int(bond.GetStereo()), int(bond.IsInRing()),
        ]
        edges.extend([[begin, end], [end, begin]])
        edge_values.extend([attributes, attributes])
    graph = Data(x=torch.tensor(nodes, dtype=torch.float32), edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(), edge_attr=torch.tensor(edge_values, dtype=torch.float32))
    if target is not None:
        graph.y = torch.tensor([target], dtype=torch.float32)
    return graph


class GATRegressor(nn.Module):
    def __init__(self, features: int, hidden: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.convolutions = nn.ModuleList()
        self.convolutions.append(GATConv(features, hidden, heads=heads, concat=False, dropout=dropout))
        self.convolutions.extend(GATConv(hidden, hidden, heads=heads, concat=False, dropout=dropout) for _ in range(layers - 1))
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.dropout = dropout

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        for convolution in self.convolutions:
            x = F.relu(convolution(x, data.edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(global_mean_pool(x, data.batch)).squeeze(-1)


class MPNNRegressor(nn.Module):
    def __init__(self, features: int, edge_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.input = nn.Linear(features, hidden)
        self.convolutions = nn.ModuleList()
        for _ in range(layers):
            edge_network = nn.Sequential(nn.Linear(edge_features, hidden * hidden), nn.ReLU(), nn.Linear(hidden * hidden, hidden * hidden))
            self.convolutions.append(NNConv(hidden, hidden, edge_network, aggr="add"))
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.dropout = dropout

    def forward(self, data: Data) -> torch.Tensor:
        x = F.relu(self.input(data.x))
        for convolution in self.convolutions:
            x = F.relu(convolution(x, data.edge_index, data.edge_attr))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(global_mean_pool(x, data.batch)).squeeze(-1)
