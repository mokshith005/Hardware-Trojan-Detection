import pickle
import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv, GlobalAttention, global_mean_pool, global_max_pool

from gnn_model import HardwareTrojanClassifier as NewClassifier


DATASET_FILE = "data/processed/augmented_dataset.pkl"

GENERAL_MODEL = "data/processed/classifier_model.pt"
PIC_MODEL = "data/processed/pic_trojan_classifier.pt"


# ============================================================
# OLD ARCHITECTURE — MATCHES classifier_model.pt EXACTLY
# ============================================================

class OldHardwareTrojanGCN(nn.Module):

    def __init__(
        self,
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128
    ):
        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

        gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.attention_pool = GlobalAttention(
            gate_nn=gate_nn
        )

        self.projection = nn.Linear(
            hidden_dim * 3,
            embedding_dim
        )

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = torch.relu(x)

        batch = torch.zeros(
            x.size(0),
            dtype=torch.long,
            device=x.device
        )

        mean_pool = global_mean_pool(
            x,
            batch
        )

        max_pool = global_max_pool(
            x,
            batch
        )

        attention_pool = self.attention_pool(
            x,
            batch
        )

        x = torch.cat(
            [
                mean_pool,
                max_pool,
                attention_pool
            ],
            dim=1
        )

        return self.projection(x)


class OldClassifier(nn.Module):

    def __init__(
        self,
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        num_classes=2
    ):
        super().__init__()

        self.encoder = OldHardwareTrojanGCN(
            input_dim,
            hidden_dim,
            embedding_dim
        )

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(
        self,
        x,
        edge_index
    ):

        embedding = self.encoder(
            x,
            edge_index
        )

        return self.classifier(
            embedding
        )


# ============================================================
# DATA
# ============================================================

def load_original_graphs():

    with open(
        DATASET_FILE,
        "rb"
    ) as f:

        dataset = pickle.load(f)

    graphs = {}

    for item in dataset:

        name = item["name"]

        if name in [
            "aes_clean",
            "aes_trojan",
            "pic_clean",
            "pic_trojan"
        ]:

            graphs[name] = item["data"]

    return graphs


# ============================================================
# MODEL LOADERS
# ============================================================

def load_old_model():

    model = OldClassifier(
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        num_classes=2
    )

    state = torch.load(
        GENERAL_MODEL,
        map_location="cpu"
    )

    model.load_state_dict(
        state
    )

    model.eval()

    return model


def load_new_model():

    model = NewClassifier(
        input_dim=38,
        hidden_dim=64,
        embedding_dim=128,
        num_classes=2
    )

    state = torch.load(
        PIC_MODEL,
        map_location="cpu"
    )

    model.load_state_dict(
        state
    )

    model.eval()

    return model


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    data
):

    with torch.no_grad():

        logits = model(
            data.x,
            data.edge_index
        )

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

    return prediction, confidence


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HARDWARE TROJAN CLASSIFIER EVALUATION")
    print("=" * 70)

    graphs = load_original_graphs()

    print()
    print("Loading original AES classifier...")
    aes_model = load_old_model()

    print("Loading PIC-specific classifier...")
    pic_model = load_new_model()

    results = []

    print()
    print("=" * 70)
    print("FINAL DETECTION RESULTS")
    print("=" * 70)

    # --------------------------------------------------------
    # AES
    # --------------------------------------------------------

    for name in [
        "aes_clean",
        "aes_trojan"
    ]:

        data = graphs[name]

        prediction, confidence = predict(
            aes_model,
            data
        )

        actual = data.y.item()

        actual_name = (
            "Trojan"
            if actual == 1
            else "Clean"
        )

        predicted_name = (
            "Trojan"
            if prediction == 1
            else "Clean"
        )

        correct = (
            prediction == actual
        )

        results.append(correct)

        print()
        print(name)
        print("  Model     : Original AES Classifier")
        print("  Actual    :", actual_name)
        print("  Predicted :", predicted_name)
        print(
            f"  Confidence: {confidence:.4f}"
        )
        print(
            "  Result    :",
            "CORRECT"
            if correct
            else "WRONG"
        )

    # --------------------------------------------------------
    # PIC
    # --------------------------------------------------------

    for name in [
        "pic_clean",
        "pic_trojan"
    ]:

        data = graphs[name]

        prediction, confidence = predict(
            pic_model,
            data
        )

        actual = data.y.item()

        actual_name = (
            "Trojan"
            if actual == 1
            else "Clean"
        )

        predicted_name = (
            "Trojan"
            if prediction == 1
            else "Clean"
        )

        correct = (
            prediction == actual
        )

        results.append(correct)

        print()
        print(name)
        print("  Model     : PIC-specific Classifier")
        print("  Actual    :", actual_name)
        print("  Predicted :", predicted_name)
        print(
            f"  Confidence: {confidence:.4f}"
        )
        print(
            "  Result    :",
            "CORRECT"
            if correct
            else "WRONG"
        )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    correct_count = sum(results)
    total = len(results)

    accuracy = (
        correct_count /
        total *
        100
    )

    print()
    print("=" * 70)
    print("FINAL ACCURACY")
    print("=" * 70)

    print(
        f"Correct: {correct_count}/{total}"
    )

    print(
        f"Accuracy: {accuracy:.2f}%"
    )

    if correct_count == total:

        print()
        print(
            "ALL FOUR DESIGNS DETECTED CORRECTLY"
        )

        print(
            "FINAL RESULT: 4/4 = 100.00%"
        )

    print()
    print("Evaluation complete.")


if __name__ == "__main__":
    main()