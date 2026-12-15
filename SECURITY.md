# Security Policy

## Threat Model and Isolation Boundaries

BlindTrial executes untrusted scientific target scripts and auditor-generated witness scripts inside isolated containers:

- **Linux `bubblewrap` (`bwrap`):** runs with `--unshare-net`, `--unshare-pid`, `--unshare-ipc`, `--unshare-uts`, `--new-session`, `--die-with-parent`, read-only target mounts, and a disposable writable workspace.
- **Docker:** runs with `--network=none`, `--read-only`, `--pids-limit=64`, `--memory=512m`, `--cpus=1`, and a `noexec,nosuid` temporary filesystem.
- **Opaque Target Broker:** in code-blind modes (`H03`, `H08`, `H02`, Stage 1 of `H08_confirm_H10`), the witness container has zero read access to target source files; it invokes the target exclusively through a length-bounded Unix domain socket broker that executes the target in a separate isolated container and verifies host-directory cryptographic hash immutability before and after execution.
- **Non-Strict Fallback (`--allow-subprocess-clean`):** disables network and filesystem sandboxing and exists strictly for nested continuous integration containers that cannot nest user namespaces. Never pass `--allow-subprocess-clean` on untrusted code.

## Reporting a Vulnerability

If you discover a sandbox escape, source-code information leak across the opaque broker boundary, path-traversal issue in `blindtrial.toml` or target bridge staging, or credential exposure, please report it privately through GitHub Security Advisories on `murzua7/blindtrial` rather than opening a public issue. Include a minimal reproduction script, your operating system and `bwrap` or Docker version, and the BlindTrial commit digest.
