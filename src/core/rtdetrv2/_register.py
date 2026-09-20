"""
No-op stand-in for RT-DETR's `register` decorator.

Upstream, `register` enters a class into a global registry so their YAML config
system can instantiate it by name. We construct the modules directly with
explicit keyword arguments read off the checkpoint, so none of that machinery is
needed - this shim lets the vendored files stay byte-identical to upstream apart
from their import line, which keeps future re-vendoring a copy-and-patch rather
than a merge.
"""
from typing import Any


def register(cls: Any = None, **kwargs: Any) -> Any:
    """Return the class unchanged. Usable bare or called with arguments."""
    if cls is None:
        def _wrap(inner):
            return inner
        return _wrap
    return cls
