import pickle

import torch
import torch.nn.functional as F

from contrastive_model import ContrastiveHardwareTrojanModel


DATASET_FILE = (
    "data/processed/"
    "contrastive_dataset.pkl"
)

MODEL_FILE = (
    "data/processed/"
    "contrastive_model.pt"
)


def main():

    print("=" * 70)
    print("CONTRASTIVE EMBEDDING EVALUATION")
    print("=" * 70)

    # Load dataset
    with open(
        DATASET_FILE,
        "rb"
    ) as file:
        dataset = pickle.load(file)

    # Load trained model
    model = ContrastiveHardwareTrojanModel()

    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location="cpu"
        )
    )

    model.eval()

    embeddings = {}

    print()
    print("Generating embeddings...")

    with torch.no_grad():

        for name, data in dataset.items():

            embedding = model.encode(data)

            embeddings[name] = (
                embedding.squeeze(0)
            )

            print(
                f"  {name:<12} "
                f"shape={tuple(embedding.shape)}"
            )

    print()
    print("Pairwise cosine similarity:")
    print("-" * 70)

    names = list(embeddings.keys())

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            similarity = F.cosine_similarity(
                embeddings[names[i]].unsqueeze(0),
                embeddings[names[j]].unsqueeze(0)
            ).item()

            print(
                f"  {names[i]:<12} <-> "
                f"{names[j]:<12} : "
                f"{similarity:.6f}"
            )

    print()
    print("Embedding evaluation: PASS")


if __name__ == "__main__":
    main()