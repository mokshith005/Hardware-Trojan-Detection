import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from gnn_model import HardwareTrojanGCN


DATASET_FILE = (
    "data/processed/"
    "augmented_dataset.pkl"
)

MODEL_FILE = (
    "data/processed/"
    "classifier_model.pt"
)
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


class HardwareTrojanClassifier(nn.Module):

    def __init__(
        self,
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128
    ):
        super().__init__()

        self.encoder = HardwareTrojanGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim
        )

        self.classifier = nn.Linear(
            embedding_dim,
            2
        )

    def forward(self, data):

        embedding = self.encoder(
            data.x,
            data.edge_index
        )

        logits = self.classifier(
            embedding
        )

        return logits


def main():

    print("=" * 70)
    print("SUPERVISED HARDWARE TROJAN CLASSIFICATION")
    print("=" * 70)

    with open(
        DATASET_FILE,
        "rb"
    ) as file:
        dataset = pickle.load(file)

    print()
    print(
        f"Augmented graphs: {len(dataset)}"
    )

    graph_data = []
    labels = []

    for item in dataset:

        data = item["data"]

        graph_data.append(data)

        labels.append(
            data.y.item()
        )

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    print()
    print("Dataset verification:")
    print(
        f"  Total graphs : "
        f"{len(graph_data)}"
    )
    print(
        f"  Clean graphs : "
        f"{(labels == 0).sum().item()}"
    )
    print(
        f"  Trojan graphs: "
        f"{(labels == 1).sum().item()}"
    )

    model = HardwareTrojanClassifier()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    criterion = nn.CrossEntropyLoss()

    epochs = 100

    print()
    print(
        f"Epochs: {epochs}"
    )
    print(
        "Learning rate: 0.001"
    )

    model.train()

    print()
    print("Training...")

    for epoch in range(
        1,
        epochs + 1
    ):

        optimizer.zero_grad()

        logits_list = []

        for data in graph_data:

            logits = model(data)

            logits_list.append(
                logits
            )

        logits = torch.cat(
            logits_list,
            dim=0
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        predictions = (
            logits.argmax(
                dim=1
            )
        )

        accuracy = (
            predictions == labels
        ).float().mean().item()

        if (
            epoch == 1
            or epoch % 10 == 0
        ):

            print(
                f"Epoch {epoch:3d}/"
                f"{epochs} "
                f"Loss: {loss.item():.6f} "
                f"Accuracy: "
                f"{accuracy * 100:.2f}%"
            )

    torch.save(
        model.state_dict(),
        MODEL_FILE
    )

    print()
    print(
        f"Model saved to: {MODEL_FILE}"
    )

    print()
    print(
        "Supervised classifier training: PASS"
    )


if __name__ == "__main__":
    main()