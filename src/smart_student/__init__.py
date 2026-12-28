# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""smart-student: 0.0.4-dev Semantic Encoding & Belief-Revision Engine."""

__version__ = "0.0.4-dev"

from .workspace import WorkspaceN7, order_metrics, binary_entropy, expm_hermitian, kron3
from .uncertainty_gate import VariableBitUncertaintyGate
from .index import TwoTailedImportanceIndex, build_learned_index, popcount64
from .encoder import LearnedFrontendEncoder, bloch_to_hermitian_Q
from .relational import RelationalZ2Graph, bind_triple, unbind_object
from .living_memory import LivingMemoryEngine, UnsupervisedTextEncoder, stable_hash32
from .popperian import PopperianHypothesisSpace, PackedNegativeAxiomMask
from .bitnet_bridge import BitLinear158, BitNetCppClient, BitNetSmartStudentBridge
from .tool_interface import SmartStudentToolInterface, SimHash128Encoder, TOOL_SCHEMAS

__all__ = [
    "__version__",
    "WorkspaceN7",
    "VariableBitUncertaintyGate",
    "TwoTailedImportanceIndex",
    "LearnedFrontendEncoder",
    "RelationalZ2Graph",
    "LivingMemoryEngine",
    "UnsupervisedTextEncoder",
    "PopperianHypothesisSpace",
    "PackedNegativeAxiomMask",
    "BitLinear158",
    "BitNetCppClient",
    "BitNetSmartStudentBridge",
    "SmartStudentToolInterface",
    "SimHash128Encoder",
    "TOOL_SCHEMAS",
    "stable_hash32",
    "bind_triple",
    "unbind_object",
    "build_learned_index",
    "popcount64",
    "bloch_to_hermitian_Q",
    "order_metrics",
    "binary_entropy",
    "expm_hermitian",
    "kron3",
]
