"""blindtrial: auditing agent-written scientific code without reading source code."""

__version__ = "1.0.0"

from blindtrial.audit import (
    DoctorReport,
    InitResult,
    SingleRepoAuditReport,
    audit_repository,
    diagnose_repository,
    scaffold_repository,
)
from blindtrial.config import (
    LintFinding,
    ProjectConfig,
    TargetSpec,
    lint_project_config,
    load_project_config,
)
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
    "DoctorReport",
    "DomainKind",
    "ExperimentContract",
    "FailureClass",
    "InitResult",
    "LintFinding",
    "ProjectConfig",
    "ReplayVerdict",
    "SingleRepoAuditReport",
    "TargetSpec",
    "VerdictStatus",
    "WitnessScript",
    "__version__",
    "audit_repository",
    "diagnose_repository",
    "hash_directory",
    "hash_file",
    "hash_text",
    "lint_project_config",
    "load_project_config",
    "scaffold_repository",
]
