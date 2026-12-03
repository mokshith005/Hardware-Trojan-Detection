import pickle

import torch

from contrastive_model import GraphAugmentation


INPUT_FILE = (
    "data/processed/"
    "contrastive_dataset.pkl"
)

OUTPUT_FILE = (
    "data/processed/"
    "augmented_dataset.pkl"
)

AUGMENTATIONS_PER_GRAPH = 25


def main():

    print("=" * 70)
    print("GRAPH AUGMENTATION DATASET")
    print("=" * 70)

    with open(
        INPUT_FILE,
        "rb"
    ) as file:
        dataset = pickle.load(file)

    augmentation = GraphAugmentation(
        feature_mask_ratio=0.10,
        edge_drop_ratio=0.10
    )

    augmented_dataset = []

    print()
    print(
        f"Augmentations per graph: "
        f"{AUGMENTATIONS_PER_GRAPH}"
    )

    for name, data in dataset.items():

        print()
        print(f"Processing: {name}")

        for index in range(
            AUGMENTATIONS_PER_GRAPH
        ):

            augmented_data = augmentation(
                data
            )

            # Preserve the original label.
            augmented_data.y = data.y.clone()

            augmented_dataset.append(
                {
                    "name": name,
                    "augmentation": index + 1,
                    "data": augmented_data
                }
            )

        print(
            f"  Generated: "
            f"{AUGMENTATIONS_PER_GRAPH}"
        )

    with open(
        OUTPUT_FILE,
        "wb"
    ) as file:
        pickle.dump(
            augmented_dataset,
            file
        )

    print()
    print(
        f"Total augmented graphs: "
        f"{len(augmented_dataset)}"
    )

    print(
        f"Dataset saved to: {OUTPUT_FILE}"
    )

    # Verify labels.
    label_counts = {
        0: 0,
        1: 0
    }

    for item in augmented_dataset:

        label = item["data"].y.item()

        label_counts[label] += 1

    print()
    print("Label distribution:")
    print(
        f"  Clean  (0): {label_counts[0]}"
    )
    print(
        f"  Trojan (1): {label_counts[1]}"
    )

    print()
    print("Augmentation dataset: PASS")


if __name__ == "__main__":
    main()