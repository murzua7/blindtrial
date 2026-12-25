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
from blindtrial.sandbox import run_isolated_python_task
from blindtrial.simulator_probes import (
    build_simulator_causal_tail_witness,
    build_simulator_conservation_witness,
    build_simulator_dt_and_restoration_witness,
    build_simulator_exogenous_response_witness,
    build_simulator_probes,
    build_simulator_seeding_equivariance_witness,
)
from blindtrial.spec import (
    AuditCertificate,
    DomainKind,
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    SimulatorTargetSpec,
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
    "SimulatorTargetSpec",
    "SingleRepoAuditReport",
    "TargetSpec",
    "VerdictStatus",
    "WitnessScript",
    "__version__",
    "audit_repository",
    "build_simulator_causal_tail_witness",
    "build_simulator_conservation_witness",
    "build_simulator_dt_and_restoration_witness",
    "build_simulator_exogenous_response_witness",
    "build_simulator_probes",
    "build_simulator_seeding_equivariance_witness",
    "diagnose_repository",
    "hash_directory",
    "hash_file",
    "hash_text",
    "lint_project_config",
    "load_project_config",
    "run_isolated_python_task",
    "scaffold_repository",
]
