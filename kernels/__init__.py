from importlib import import_module

__all__ = [
    "add",
    "softmax",
    "matmul",
    "seeded_dropout",
    "layernorm",
    "LayerNorm",
    "triton_attention",
]

_EXPORTS = {
    "add": (".vector_addition", "add"),
    "softmax": (".fused_softmax", "softmax"),
    "matmul": (".matmul", "matmul"),
    "seeded_dropout": (".dropout", "seeded_dropout"),
    "layernorm": (".layernorm", "layernorm"),
    "LayerNorm": (".layernorm", "LayerNorm"),
    "triton_attention": (".flash_attention", "triton_attention"),
}


def __getattr__(name):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
