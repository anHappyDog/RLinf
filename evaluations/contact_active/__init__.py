# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contact-active closed-loop evaluation environment adapters.

Adapters are lazily imported via PEP 562 ``__getattr__`` so MuJoCo EGL and
ManiSkill3 Vulkan are never imported in the same process unless explicitly
requested.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from evaluations.contact_active.drawer_env import (
        LiberoDrawerContactEnv,
        MuJoCoDrawerContactEnv,
    )
    from evaluations.contact_active.peg_env import PegInsertionContactEnv

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PegInsertionContactEnv": (
        "evaluations.contact_active.peg_env",
        "PegInsertionContactEnv",
    ),
    "MuJoCoDrawerContactEnv": (
        "evaluations.contact_active.drawer_env",
        "MuJoCoDrawerContactEnv",
    ),
    "LiberoDrawerContactEnv": (
        "evaluations.contact_active.drawer_env",
        "LiberoDrawerContactEnv",
    ),
}

__all__ = [
    "LiberoDrawerContactEnv",
    "MuJoCoDrawerContactEnv",
    "PegInsertionContactEnv",
]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
