import modal

app = modal.App("inspect-teacher-logits")
volume = modal.Volume.from_name("cifar-resnet50-teacher")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1", "numpy==1.26.4", index_url="https://pypi.org/simple"
)


@app.function(image=image, volumes={"/teacher": volume}, timeout=600)
def inspect(dataset: str = "cifar10") -> None:
    import torch

    path = f"/teacher/{dataset}/{dataset}_a100/teacher_train_logits.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    logits = payload["logits"].float()
    labels = payload["labels"]
    probabilities = torch.softmax(logits, dim=1)
    max_probability = probabilities.max(dim=1).values
    entropy = -(probabilities * torch.log(probabilities + 1e-9)).sum(dim=1)
    accuracy = (logits.argmax(dim=1) == labels).float().mean()
    print("shape", tuple(logits.shape))
    print("logits min/max/mean/std", logits.min().item(), logits.max().item(), logits.mean().item(), logits.std().item())
    print("maxprob mean/median/p10/p90", max_probability.mean().item(), max_probability.median().item(), max_probability.quantile(0.1).item(), max_probability.quantile(0.9).item())
    print("entropy mean/median/p10/p90", entropy.mean().item(), entropy.median().item(), entropy.quantile(0.1).item(), entropy.quantile(0.9).item())
    print("train accuracy", accuracy.item())


@app.local_entrypoint()
def main(dataset: str = "cifar10") -> None:
    inspect.remote(dataset)
