"""Operations module exports."""

from cogmem.operations.encode import EncodeOperation
from cogmem.operations.recall import RecallOperation
from cogmem.operations.consolidate import ConsolidateOperation
from cogmem.operations.forget import ForgetOperation
from cogmem.operations.reflect import ReflectOperation

__all__ = [
    "EncodeOperation",
    "RecallOperation",
    "ConsolidateOperation",
    "ForgetItem",
    "ReflectOperation",
]
