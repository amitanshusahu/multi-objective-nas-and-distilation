"""CIFAR data, fixed splits, and cached teacher logits for student training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CIFAR_SPECS = {
    "cifar10": {
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "cls": datasets.CIFAR10,
    },
    "cifar100": {
        "num_classes": 100,
        "mean": (0.5071, 0.4865, 0.4409),
        "std": (0.2673, 0.2564, 0.2762),
        "cls": datasets.CIFAR100,
    },
}
SPLIT_SEED = 42
TRAIN_SIZE = 45_000
VAL_SIZE = 5_000


class IndexedDataset(Dataset):
    """Returns (image, label, original_index) so teacher logits can be indexed."""

    def __init__(self, base: Dataset, indices: torch.Tensor, transform):
        self.base = base
        self.indices = indices.tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = self.indices[position]
        image, label = self.base[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label, index


@dataclass
class CIFARData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_indices: torch.Tensor
    val_indices: torch.Tensor
    test_indices: torch.Tensor
    classes: list[str]
    num_classes: int


def _transforms(dataset: str, strong_aug: bool = False):
    spec = CIFAR_SPECS[dataset]
    train_ops = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if strong_aug:
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(spec["mean"], spec["std"]),
        ]
    )
    if strong_aug:
        train_ops.append(transforms.RandomErasing(p=0.25))
    train_transform = transforms.Compose(train_ops)
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(spec["mean"], spec["std"]),
        ]
    )
    return train_transform, eval_transform


def build_cifar_data(
    dataset: str,
    data_root: str | Path,
    batch_size: int = 128,
    workers: int = 2,
    train_limit: int = 0,
    val_limit: int = 0,
    test_limit: int = 0,
    strong_aug: bool = False,
) -> CIFARData:
    spec = CIFAR_SPECS[dataset]
    root = Path(data_root)
    train_transform, eval_transform = _transforms(dataset, strong_aug=strong_aug)

    base_train = spec["cls"](root=str(root), train=True, download=False, transform=None)
    base_test = spec["cls"](root=str(root), train=False, download=False, transform=None)

    generator = torch.Generator().manual_seed(SPLIT_SEED)
    permutation = torch.randperm(len(base_train), generator=generator)
    train_indices = permutation[:TRAIN_SIZE]
    val_indices = permutation[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE]
    test_indices = torch.arange(len(base_test))

    if train_limit:
        train_indices = train_indices[:train_limit]
    if val_limit:
        val_indices = val_indices[:val_limit]
    if test_limit:
        test_indices = test_indices[:test_limit]

    train_set = IndexedDataset(base_train, train_indices, train_transform)
    val_set = IndexedDataset(base_train, val_indices, eval_transform)
    test_set = IndexedDataset(base_test, test_indices, eval_transform)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
    return CIFARData(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        classes=list(base_train.classes),
        num_classes=spec["num_classes"],
    )


def load_teacher_logits(
    dataset: str, teacher_root: str | Path = "/teacher"
) -> dict[str, Any]:
    run_name = f"{dataset}_a100"
    root = Path(teacher_root) / dataset / run_name
    train_path = root / "teacher_train_logits.pt"
    test_path = root / "teacher_test_logits.pt"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing teacher logits under {root}")

    train_payload = torch.load(train_path, map_location="cpu", weights_only=True)
    test_payload = torch.load(test_path, map_location="cpu", weights_only=True)
    train_logits = train_payload["logits"].float()
    test_logits = test_payload["logits"].float()
    classes = list(train_payload.get("classes") or [])
    return {
        "train_logits": train_logits,
        "test_logits": test_logits,
        "train_labels": train_payload.get("labels"),
        "test_labels": test_payload.get("labels"),
        "classes": classes,
    }


def assert_teacher_matches(data: CIFARData, teacher: dict[str, Any]) -> None:
    expected_train = len(data.train_loader.dataset.base)  # type: ignore[attr-defined]
    if teacher["train_logits"].shape[0] != expected_train:
        raise ValueError(
            f"Teacher train logits {teacher['train_logits'].shape[0]} != dataset {expected_train}"
        )
    if teacher["test_logits"].shape[0] != len(data.test_loader.dataset):  # type: ignore[arg-type]
        raise ValueError("Teacher test logits do not match the test set")
    if teacher["classes"] and teacher["classes"] != data.classes:
        raise ValueError("Teacher class order differs from the dataset class order")
