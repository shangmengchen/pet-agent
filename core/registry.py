import importlib

_REGISTRY: dict[str, dict[str, type]] = {}


def register(kind: str, name: str):
    def deco(cls):
        _REGISTRY.setdefault(kind, {})[name] = cls
        return cls

    return deco


def create(kind: str, cfg: dict, **deps):
    name = cfg.get("type")
    cls = _REGISTRY.get(kind, {}).get(name)
    if cls is None:
        known = sorted(_REGISTRY.get(kind, {}))
        raise ValueError(f"未注册的 {kind} 类型: {name!r}，已注册: {known}")
    return cls(cfg, **deps)


def load_plugins(modules: list[str]) -> None:
    """导入用户插件模块，模块内用 @register 注册自己的实现。"""
    for m in modules:
        importlib.import_module(m)
