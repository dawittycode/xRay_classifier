# Threat model

| Threat | Control |
| --- | --- |
| Malformed or hostile DICOM | strict parser error boundary, size limit, quarantine, safe error |
| Compromised workstation | TLS gateway, RBAC, secure cookies, CSRF, audit trail |
| Insider label change | append-only label history and audit hash chain |
| Data/model poisoning | frozen datasets, split-leakage checks, immutable hashed bundles |
| Dependency compromise | lockfiles, offline image packaging, no runtime downloads |
| Accidental outbound connection | no telemetry code and internal worker/database network |
| Stolen model bundle | local volume permissions, hash verification, client key management |

Deployers remain responsible for host hardening, network policy, backup, certificate rotation and local incident response.
