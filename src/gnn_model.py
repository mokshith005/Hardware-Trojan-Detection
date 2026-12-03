import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GlobalAttention


class HardwareTrojanGCN(nn.Module):
    def __init__(self, input_dim=38, hidden_dim=64, embedding_dim=128):
        super().__init__()

        # GCN layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Learnable attention pooling
        self.attention_gate = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.global_attention = GlobalAttention(
            gate_nn=self.attention_gate
        )

        # Final projection
        # mean (64) + max (64) + attention (64) = 192
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 3, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

    def forward(self, x, edge_index, batch=None, return_node_embeddings=False):

        # Create batch vector for a single graph
        if batch is None:
            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device
            )

        # GCN layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        # GCN layer 2
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # Keep node embeddings if required
        node_embeddings = x

        # Mean pooling
        mean_pool = torch.zeros(
            batch.max().item() + 1,
            x.size(1),
            device=x.device
        )

        mean_pool.index_add_(0, batch, x)

        counts = torch.bincount(batch).float().unsqueeze(1)
        counts = counts.to(x.device)

        mean_pool = mean_pool / counts.clamp(min=1)

        # Max pooling
        max_pool = torch.full(
            (
                batch.max().item() + 1,
                x.size(1)
            ),
            -float("inf"),
            device=x.device
        )

        for i in range(batch.max().item() + 1):
            mask = batch == i
            if mask.any():
                max_pool[i] = x[mask].max(dim=0).values

        # Attention pooling
        attention_pool = self.global_attention(x, batch)

        # Combine all three representations
        combined = torch.cat(
            [
                mean_pool,
                max_pool,
                attention_pool
            ],
            dim=1
        )

        # 192 → 128
        embedding = self.projection(combined)

        if return_node_embeddings:
            return embedding, node_embeddings

        return embedding


class HardwareTrojanClassifier(nn.Module):
    def __init__(
        self,
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        num_classes=2
    ):
        super().__init__()

        self.encoder = HardwareTrojanGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x, edge_index, batch=None):

        embedding = self.encoder(
            x,
            edge_index,
            batch
        )

        logits = self.classifier(embedding)

        return logits