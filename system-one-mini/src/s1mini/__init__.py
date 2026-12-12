"""A small System One model for hierarchical two-step decisions."""

from s1mini.schema import Schema

__all__ = ["Schema", "SystemOne"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "SystemOne":  # imported lazily so that `import s1mini` does not pull in torch
        from s1mini.infer import SystemOne

        return SystemOne
    raise AttributeError(name)
