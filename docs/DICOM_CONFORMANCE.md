# DICOM conformance statement

The SCP supports Verification (C-ECHO), Computed Radiography Image Storage, and Digital X-Ray Image Storage for Presentation over common uncompressed transfer syntaxes. It accepts only `DX` and `CR` modality values for ingestion. Compressed syntaxes are accepted only when the installed pydicom decoder can decode them. CT, MR and other modalities are rejected/quarantined.

The C-STORE receiver binds the configured AE title and port, stores received objects in a local quarantine, and registers an ingestion job. Storage commitment is out of scope. Source AE title and CIDR allowlists must be applied at the deployment gateway/firewall and configured in the service.
