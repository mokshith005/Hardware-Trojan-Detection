import pickle

import torch
import torch.nn.functional as F
import torch.optim as optim

from contrastive_model import ContrastiveHardwareTrojanModel


DATASET_FILE = (
    "data/processed/"
    "augmented_dataset.pkl"
)

MODEL_FILE = (
    "data/processed/"
    "contrastive_model.pt"
)


def load_dataset():

    with open(
        DATASET_FILE,
        "rb"
    ) as file:
        return pickle.load(file)


def supervised_contrastive_loss(
    embeddings,
    labels,
    temperature=0.5
):
    """
    Supervised contrastive loss.

    Same-label samples are positives.
    Different-label samples are negatives.
    """

    embeddings = F.normalize(
        embeddings,
        p=2,
        dim=1
    )

    similarity = torch.matmul(
        embeddings,
        embeddings.T
    ) / temperature

    batch_size = embeddings.size(0)

    identity_mask = torch.eye(
        batch_size,
        device=embeddings.device
    )

    labels = labels.view(-1, 1)

    positive_mask = (
        torch.eq(
            labels,
            labels.T
        ).float()
    )

    # Remove self-comparisons.
    positive_mask = (
        positive_mask - identity_mask
    )

    # Remove self-similarity from denominator.
    similarity = similarity.masked_fill(
        identity_mask.bool(),
        -1e9
    )

    log_prob = (
        similarity
        - torch.logsumexp(
            similarity,
            dim=1,
            keepdim=True
        )
    )

    positive_count = (
        positive_mask.sum(
            dim=1
        )
    )

    mean_log_prob_pos = (
        (
            positive_mask * log_prob
        ).sum(dim=1)
        / positive_count.clamp(min=1.0)
    )

    valid_samples = (
        positive_count > 0
    )

    loss = -mean_log_prob_pos[
        valid_samples
    ].mean()

    return loss


def same_design_separation_loss(embeddings, names, margin=0.5):
    embeddings = F.normalize(embeddings, p=2, dim=1)
    losses = []
    for clean, trojan in [("aes_clean", "aes_trojan"), ("pic_clean", "pic_trojan")]:
        ci = [i for i,n in enumerate(names) if n.startswith(clean)]
        ti = [i for i,n in enumerate(names) if n.startswith(trojan)]
        if ci and ti:
            sim = torch.matmul(embeddings[ci], embeddings[ti].T)
            losses.append(F.relu(sim - margin).mean())
    return torch.stack(losses).mean() if losses else embeddings.new_tensor(0.0)


def main():

    print("=" * 70)
    print("SUPERVISED CONTRASTIVE LEARNING")
    print("=" * 70)

    dataset = load_dataset()

    print()
    print(
        f"Augmented graphs: {len(dataset)}"
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = ContrastiveHardwareTrojanModel(
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        temperature=0.5
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    epochs = 100

    print(
        f"Epochs: {epochs}"
    )

    print(
        "Learning rate: 0.001"
    )

    print(
        "Temperature: 0.5"
    )

    # --------------------------------------------------
    # Prepare all augmented graphs
    # --------------------------------------------------

    graph_data = []
    labels = []
    names = []

    for item in dataset:

        data = item["data"]

        graph_data.append(data)

        labels.append(data.y.item())
        names.append(item["name"])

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

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    model.train()

    print()
    print("Training...")

    for epoch in range(
        1,
        epochs + 1
    ):

        optimizer.zero_grad()

        embeddings = []

        for data in graph_data:

            embedding = model.encode(
                data
            )

            embeddings.append(
                embedding
            )

        embeddings = torch.cat(
            embeddings,
            dim=0
        )

        contrastive_loss = supervised_contrastive_loss(embeddings, labels, temperature=0.5)
        separation_loss = same_design_separation_loss(embeddings, names, margin=0.5)
        loss = contrastive_loss + 2.0 * separation_loss

        loss.backward()

        optimizer.step()

        if (
            epoch == 1
            or epoch % 10 == 0
        ):

            print(
                f"Epoch {epoch:3d}/"
                f"{epochs} "
                f"Loss: {loss.item():.6f}"
            )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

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
        "Supervised contrastive training: PASS"
    )


if __name__ == "__main__":
    main()
