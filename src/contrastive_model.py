import torch
import torch.nn as nn
import torch.nn.functional as F

from gnn_model import HardwareTrojanGCN


class GraphAugmentation:
    """
    Creates an augmented view of a graph by:
    1. Randomly masking node features.
    2. Randomly dropping edges.
    """

    def __init__(
        self,
        feature_mask_ratio=0.10,
        edge_drop_ratio=0.10
    ):
        self.feature_mask_ratio = feature_mask_ratio
        self.edge_drop_ratio = edge_drop_ratio

    def __call__(self, data):

        x = data.x.clone()
        edge_index = data.edge_index.clone()

        # --------------------------------------------------
        # Feature masking
        # --------------------------------------------------

        if self.feature_mask_ratio > 0:

            mask = torch.rand_like(x)

            feature_mask = (
                mask < self.feature_mask_ratio
            )

            x[feature_mask] = 0.0

        # --------------------------------------------------
        # Edge dropping
        # --------------------------------------------------

        if edge_index.shape[1] > 1:

            keep_probability = (
                1.0 - self.edge_drop_ratio
            )

            keep_mask = (
                torch.rand(
                    edge_index.shape[1]
                ) < keep_probability
            )

            # Ensure at least one edge remains.
            if keep_mask.sum() == 0:
                keep_mask[
                    torch.randint(
                        0,
                        edge_index.shape[1],
                        (1,)
                    )
                ] = True

            edge_index = edge_index[
                :,
                keep_mask
            ]

        augmented_data = data.clone()

        augmented_data.x = x
        augmented_data.edge_index = edge_index

        return augmented_data


class ContrastiveHardwareTrojanModel(nn.Module):

    def __init__(
        self,
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        temperature=0.5
    ):
        super().__init__()

        self.encoder = HardwareTrojanGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim
        )

        self.temperature = temperature

    def encode(self, data):

        embedding = self.encoder(
            data.x,
            data.edge_index
        )

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding

    def contrastive_loss(
        self,
        embedding_1,
        embedding_2
    ):

        similarity = torch.mm(
            embedding_1,
            embedding_2.t()
        )

        similarity = (
            similarity /
            self.temperature
        )

        labels = torch.arange(
            embedding_1.size(0),
            device=embedding_1.device
        )

        loss_1 = F.cross_entropy(
            similarity,
            labels
        )

        loss_2 = F.cross_entropy(
            similarity.t(),
            labels
        )

        return (
            loss_1 + loss_2
        ) / 2


if __name__ == "__main__":

    print("=" * 70)
    print("CONTRASTIVE LEARNING MODEL")
    print("=" * 70)

    model = ContrastiveHardwareTrojanModel()

    augmentation = GraphAugmentation()

    print()
    print(model)

    print()
    print("Configuration:")
    print("  Input features     : 38")
    print("  Hidden dimension   : 64")
    print("  Embedding dimension: 128")
    print("  Temperature        : 0.5")
    print("  Feature masking    : 10%")
    print("  Edge dropping      : 10%")

    print()
    print("Model initialization: PASS")
