"""Compatibility module: the chat code now lives in the csoulgpt package.

Every name the old single-file local_chat.py had, including its imports and private helpers, is
available here as the same object, so `from local_chat import ...` keeps working.

Setting a name here, as unittest.mock.patch("local_chat.NAME") does, also sets it in each csoulgpt
module that holds the same object. That keeps the old behaviour of one shared namespace: patching
local_chat.stream_reply, for example, still changes the function the terminal chat calls.
"""

import sys
import types

import csoulgpt.compaction
import csoulgpt.errors
import csoulgpt.language
import csoulgpt.ollama
import csoulgpt.prompts
import csoulgpt.replies
import csoulgpt.terminal


MODULES = (
    csoulgpt.errors, csoulgpt.language, csoulgpt.prompts, csoulgpt.ollama, csoulgpt.replies, csoulgpt.compaction,
    csoulgpt.terminal,
)
_MISSING = object()


def _shared_names():
    """Return every non-dunder global of the package modules; one name must mean one object."""
    shared = {}
    for module in MODULES:
        for name, value in vars(module).items():
            if name.startswith("__"):
                continue
            if shared.get(name, value) is not value:
                raise ImportError(f"{name} means different objects in the csoulgpt modules")
            shared[name] = value
    return shared


globals().update(_shared_names())


class _SharedModule(types.ModuleType):
    """A module whose assignments reach every csoulgpt module that holds the replaced object."""

    def _owners(self, name):
        current = self.__dict__.get(name, _MISSING)
        return [module for module in MODULES if vars(module).get(name, _MISSING) is current is not _MISSING]

    def __setattr__(self, name, value):
        for module in self._owners(name):
            setattr(module, name, value)
        super().__setattr__(name, value)

    # Deleting a name removes it here only, so the package keeps working and a later assignment stays local.


sys.modules[__name__].__class__ = _SharedModule
