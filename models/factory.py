from .linear_regression import LinearRegression
from .polynomial_regression2 import PolynomialRegression2
from .polynomial_regression3 import PolynomialRegression3
from .tiny_mlp import TinyMLP


def build_model(model_name, hidden_size=16):
    model_name = model_name.lower()
    if model_name == "linear":
        return LinearRegression()
    if model_name == "poly2":
        return PolynomialRegression2()
    if model_name == "poly3":
        return PolynomialRegression3()
    if model_name == "mlp":
        return TinyMLP(hidden_size=hidden_size)
    raise ValueError(f"未知模型类型: {model_name}")


def available_models():
    return ["linear", "poly2", "poly3", "mlp"]

