"""Pure Python tree utilities replacing jax.tree.map and flax.traverse_util.flatten_dict/unflatten_dict."""

from typing import Any, Callable


def tree_map(fn: Callable, tree: Any, *rest: Any) -> Any:
    """Recursively apply fn to leaves of nested dict/list structures.

    A leaf is any value that is not a dict or list.
    If additional trees are provided in *rest, they must have the same structure as tree,
    and fn will be called with corresponding leaves from all trees.
    """
    if isinstance(tree, dict):
        return {k: tree_map(fn, tree[k], *(r[k] for r in rest)) for k in tree}
    elif isinstance(tree, list):
        return [tree_map(fn, tree[i], *(r[i] for r in rest)) for i in range(len(tree))]
    else:
        return fn(tree, *(r for r in rest))


def flatten_dict(tree: dict, sep: str = "/", *, prefix: str = "") -> dict:
    """Flatten a nested dict to a single-level dict with keys joined by sep."""
    result = {}
    for k, v in tree.items():
        key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            result.update(flatten_dict(v, sep=sep, prefix=key))
        else:
            result[key] = v
    return result


def unflatten_dict(flat: dict, sep: str = "/") -> dict:
    """Restore a flattened dict (with sep-joined keys) to a nested dict."""
    result: dict = {}
    for key, value in flat.items():
        parts = key.split(sep)
        d = result
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return result
