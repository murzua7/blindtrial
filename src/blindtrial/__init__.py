"""blindtrial: auditing agent-written scientific code without reading source code."""

from blindtrial.spec import (
    AuditCertificate,
    DomainKind,
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    hash_directory,
    hash_file,
    hash_text,
)

__all__ = [
    "AuditCertificate",
    "DomainKind",
    "ExperimentContract",
    "FailureClass",
    "ReplayVerdict",
    "VerdictStatus",
    "WitnessScript",
    "hash_directory",
    "hash_file",
    "hash_text",
]
