from .cnn1d import CNN1DClassifier
from .gru import GRUClassifier
from .lstm import LSTMClassifier
from .resnet1d import ResNet1DClassifier
from .tcn import TCNClassifier
from .cldnn import CLDNNClassifier

MODEL_REGISTRY = {
    "cnn1d": CNN1DClassifier,
    "gru": GRUClassifier,
    "lstm": LSTMClassifier,
    "resnet1d": ResNet1DClassifier,
    "tcn": TCNClassifier,
    "cldnn": CLDNNClassifier,
}


def build_model(name: str, num_classes: int):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Choices: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes)