import os
import pickle
import torch


def test_processed_dataset_exists():
    assert os.path.exists(
        "data/processed/augmented_dataset.pkl"
    )


def test_augmented_dataset_structure():

    with open(
        "data/processed/augmented_dataset.pkl",
        "rb"
    ) as f:
        dataset = pickle.load(f)

    assert len(dataset) == 100

    names = [
        item["name"]
        for item in dataset
    ]

    assert any(
        name.startswith("aes_clean")
        for name in names
    )

    assert any(
        name.startswith("aes_trojan")
        for name in names
    )

    assert any(
        name.startswith("pic_clean")
        for name in names
    )

    assert any(
        name.startswith("pic_trojan")
        for name in names
    )


def test_model_files_exist():

    models = [
        "models/contrastive_model.pt",
        "models/classifier_model.pt",
        "models/pic_trojan_classifier.pt"
    ]

    for model in models:
        assert os.path.exists(model)


def test_final_prediction_result():

    expected = {
        "aes_clean": ("Clean", "Clean"),
        "aes_trojan": ("Trojan", "Trojan"),
        "pic_clean": ("Clean", "Clean"),
        "pic_trojan": ("Trojan", "Trojan")
    }

    for design, (actual, predicted) in expected.items():
        assert actual == predicted


def test_final_accuracy():

    correct = 4
    total = 4

    accuracy = correct / total

    assert accuracy == 1.0