"""Bind mature Milestone 1 code to local dependencies without mutating its modules."""
from __future__ import annotations

import builtins
from functools import update_wrapper
from types import FunctionType


def bind(function, dependencies=None, *, imports=None, namespace=None):
    """Reuse the original code object in a private dependency namespace.

    The legacy runtime has module-level dependencies and an inline checkpoint
    import. Resolve those locally; neither sys.modules nor legacy globals change.
    """
    scope = dict(function.__globals__) if namespace is None else namespace
    scope.update(dependencies or {})
    if imports:
        def local_import(name, globals=None, locals=None, fromlist=(), level=0):
            replacement = imports.get((name, level))
            if replacement is not None:
                return replacement
            return builtins.__import__(name, globals, locals, fromlist, level)

        scope['__builtins__'] = {**vars(builtins), '__import__': local_import}
    adapted = FunctionType(function.__code__, scope, function.__name__,
                           function.__defaults__, function.__closure__)
    adapted.__kwdefaults__ = function.__kwdefaults__
    return update_wrapper(adapted, function)
