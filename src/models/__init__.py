from .mlp import MLP5
from .cnn import VGGCNN, ZaidCNN
from .resnet import ResNet18SCA
from .inception import InceptionNetSCA
from .attention import SECNN, CBAMCNN
from .lstm import LSTMSCA
from .transformer import TransformerEncoderSCA
from .hybrid import CNNTransformer

ARCHITECTURE_REGISTRY = {
    "mlp5": MLP5,
    "vgg_cnn": VGGCNN,
    "zaid_cnn": ZaidCNN,
    "resnet18": ResNet18SCA,
    "inception_sca": InceptionNetSCA,
    "se_cnn": SECNN,
    "cbam_cnn": CBAMCNN,
    "lstm_sca": LSTMSCA,
    "transformer_enc": TransformerEncoderSCA,
    "cnn_transformer": CNNTransformer,
}


def build_model(arch_name: str, input_length: int, num_classes: int, **kwargs):
    if arch_name not in ARCHITECTURE_REGISTRY:
        raise ValueError(f"Unknown architecture '{arch_name}'. "
                         f"Available: {list(ARCHITECTURE_REGISTRY.keys())}")
    return ARCHITECTURE_REGISTRY[arch_name](
        input_length=input_length, num_classes=num_classes, **kwargs
    )


__all__ = [
    "MLP5", "VGGCNN", "ZaidCNN", "ResNet18SCA", "InceptionNetSCA",
    "SECNN", "CBAMCNN", "LSTMSCA", "TransformerEncoderSCA", "CNNTransformer",
    "ARCHITECTURE_REGISTRY", "build_model",
]
