import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv


class GNN(nn.Module):
    def __init__(self, input_channels, output_channels, dropout = 0.5):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(input_channels, 256)
        self.conv2 = GCNConv(256, 128)
        self.mlp = GCNConv(128, output_channels)
        self.dropout = nn.Dropout(p=dropout)
        self.decoder = nn.Linear(128, input_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        z = self.conv2(x, edge_index)
        h = F.relu(z)
        h = self.dropout(h)

        out = self.mlp(h, edge_index)
        out = F.normalize(out)

        return z, out