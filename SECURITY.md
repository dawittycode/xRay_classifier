# Security baseline

Spine Triage AI is designed for a client-controlled private network. The
application stores original DICOM only under the configured local volume and
stores HMAC-derived pseudonymous identifiers in the database. Database records,
derived caches, model bundles and audit payloads must not contain patient
demographics or free-text reports.

Production must terminate TLS at the client gateway with client-provided
certificates, mount secrets rather than committing them, restrict DICOM calling
AE titles and source CIDRs, and block worker/database Internet egress. There is
no telemetry, crash upload, runtime model download, CDN, or remote support path.

Threats considered include malformed DICOM, compromised workstations, insider
label changes, data/model poisoning, dependency compromise, accidental outbound
connections, and stolen model bundles. Deployers should add host hardening,
network ACLs, encrypted volumes, backups and incident response controls.
