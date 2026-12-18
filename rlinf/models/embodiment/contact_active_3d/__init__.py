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

"""EE-local 3D foveated contact-active sensing and policy modules."""

from .foveation import estimate_surface_relative_shift, foveate_multiview_depth
from .history import HIST_FEAT_DIM, ContactHistoryBuffer, ContactStep
from .policy import ContactActiveConfig, ContactActivePolicy

__all__ = [
    "HIST_FEAT_DIM",
    "ContactActiveConfig",
    "ContactActivePolicy",
    "ContactHistoryBuffer",
    "ContactStep",
    "estimate_surface_relative_shift",
    "foveate_multiview_depth",
]
