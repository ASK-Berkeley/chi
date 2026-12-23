# SPDX-License-Identifier: Apache-2.0
"""The packed training batch: the model package's public :class:`ChiBatch`.

The datapath packs straight into it, so the network takes the datapath's batches as they come (one batch type end to end).
``ChiBatch`` is the datapath's name for the same class.
"""

from __future__ import annotations

from nvalchemi_models.models.chi.training import ChiBatch


ChiBatch = ChiBatch

__all__ = ["ChiBatch", "ChiBatch"]
