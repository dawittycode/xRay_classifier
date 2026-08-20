# Data flow

```text
DICOM C-STORE / admin import
  -> modality and UID validation
  -> local original storage using HMAC-derived path token
  -> metadata route selection
  -> canonical pixel preprocessing + QC
  -> header-free derived cache
  -> route-specific feature bank / inference
  -> PostgreSQL result + PHI-free audit event
  -> local browser/API/PACS adapter
```

Raw patient fields remain in the original DICOM volume only. Database records store pseudonymous study/series/instance identifiers, operational metadata, scores, route and safe explanations. Logs redact known PHI keys and raw UIDs.
