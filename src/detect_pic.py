import pickle
import torch
import torch.nn as nn
import torch.optim as optim

from gnn_model import HardwareTrojanClassifier


DATASET_FILE = "data/processed/augmented_dataset.pkl"


def main():

    print("=" * 70)
    print("PIC16F84 HARDWARE TROJAN DETECTION")
    print("=" * 70)

    with open(DATASET_FILE, "rb") as f:
        dataset = pickle.load(f)

    # --------------------------------------------------
    # Select only PIC graphs
    # --------------------------------------------------

    pic_data = []

    for item in dataset:
        name = item["name"]

        if name.startswith("pic_clean") or name.startswith("pic_trojan"):
            pic_data.append(item)

    print()
    print("PIC augmented graphs:", len(pic_data))

    clean = sum(
        1 for x in pic_data
        if x["data"].y.item() == 0
    )

    trojan = sum(
        1 for x in pic_data
        if x["data"].y.item() == 1
    )

    print("PIC Clean :", clean)
    print("PIC Trojan:", trojan)

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = HardwareTrojanClassifier(
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        num_classes=2
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    criterion = nn.CrossEntropyLoss()

    epochs = 150

    print()
    print("Training PIC classifier...")

    model.train()

    for epoch in range(1, epochs + 1):

        total_loss = 0.0
        correct = 0
        total = 0

        for item in pic_data:

            data = item["data"]

            optimizer.zero_grad()

            logits = model(data.x, data.edge_index)

            loss = criterion(
                logits,
                data.y.view(-1)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            prediction = logits.argmax(dim=1)

            correct += (
                prediction == data.y.view(-1)
            ).sum().item()

            total += data.y.numel()

        if epoch == 1 or epoch % 10 == 0:

            accuracy = 100.0 * correct / total

            print(
                f"Epoch {epoch:3d}/{epochs} "
                f"Loss: {total_loss / len(pic_data):.6f} "
                f"Accuracy: {accuracy:.2f}%"
            )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    torch.save(
        model.state_dict(),
        "data/processed/pic_trojan_classifier.pt"
    )

    print()
    print("Model saved:")
    print("data/processed/pic_trojan_classifier.pt")

    # --------------------------------------------------
    # Original PIC detection
    # --------------------------------------------------

    original_files = {
        "PIC CLEAN": "data/processed/risc16f84_clean_graph_features.pkl",
        "PIC TROJAN": "data/processed/risc16f84_trojan_graph_features.pkl"
    }

    print()
    print("=" * 70)
    print("PIC TROJAN DETECTION RESULT")
    print("=" * 70)

    # Find original graphs inside augmented dataset
    originals = {}

    for item in dataset:

        name = item["name"]

        if name == "pic_clean":
            originals["PIC CLEAN"] = item["data"]

        elif name == "pic_trojan":
            originals["PIC TROJAN"] = item["data"]

    model.eval()

    correct = 0

    with torch.no_grad():

        for name, data in originals.items():

            logits = model(data.x, data.edge_index)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            prediction = logits.argmax(
                dim=1
            ).item()

            confidence = probabilities[
                0,
                prediction
            ].item()

            actual = data.y.item()

            predicted_name = (
                "Trojan"
                if prediction == 1
                else "Clean"
            )

            actual_name = (
                "Trojan"
                if actual == 1
                else "Clean"
            )

            result = (
                "CORRECT"
                if prediction == actual
                else "WRONG"
            )

            print()
            print(name)
            print("  Actual    :", actual_name)
            print("  Predicted :", predicted_name)
            print(
                f"  Confidence: {confidence:.4f}"
            )
            print("  Result    :", result)

            if prediction == actual:
                correct += 1

    print()
    print("-" * 70)
    print(
        f"Original PIC Accuracy: "
        f"{correct}/2 = {correct / 2 * 100:.2f}%"
    )
    print("-" * 70)


if __name__ == "__main__":
    main()