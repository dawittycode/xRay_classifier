# Low-level architecture

The standalone Mermaid source is available at [`LOW_LEVEL_ARCHITECTURE.mmd`](LOW_LEVEL_ARCHITECTURE.mmd); the rendered SVG is [`LOW_LEVEL_ARCHITECTURE.svg`](LOW_LEVEL_ARCHITECTURE.svg).

The deployment is a small offline appliance. The `ingress` network contains only externally reachable application entry points; PostgreSQL and the worker are isolated on the internal `sovereign_internal` network. The gateway is the only published HTTP(S) endpoint, while the DICOM SCP is the only published DICOM endpoint.

```mermaid
flowchart LR
    %% External entry points
    subgraph CLIENTS[Local client network]
        BROWSER["Browser<br/>Operations UI"]
        DICOM_CLIENT["DICOM modality / sender<br/>C-ECHO, C-STORE"]
        RADIOLOGIST["Radiologist / ML operator / auditor"]
    end

    subgraph INGRESS[Docker network: ingress]
        GATEWAY["Caddy HTTPS gateway<br/>:8443<br/>TLS, security headers"]
        WEB["Static web container<br/>Caddy :80<br/>React/Vite bundle"]
        API["FastAPI API<br/>:8000<br/>Auth, RBAC, CSRF, REST"]
        SCP["DICOM SCP<br/>:11112<br/>AE + CIDR allowlist"]
    end

    subgraph INTERNAL["Docker network: sovereign_internal<br/>internal: true / no application egress"]
        MIGRATE["One-shot Alembic migration<br/>0001 -> 0002"]
        WORKER["PostgreSQL job worker<br/>claim + heartbeat + retry"]
        POSTGRES[("PostgreSQL 16<br/>users<br/>studies / images<br/>labels / datasets<br/>jobs<br/>model_versions<br/>inference_results<br/>audit_events<br/>system_config")]

        subgraph DATA["Shared persistent deployment volume<br/>(host/storage encryption required for deployment)"]
            ORIGINALS["original/<br/>quarantine + tokenised DICOM"]
            DERIVED["derived/<br/>header-free previews + masks"]
            MODELS["models/<br/>model bundles + hashes"]
        end

        subgraph ML[Offline ML pipeline]
            PREPROCESS["Canonical preprocessing<br/>VOI / MONOCHROME<br/>resize + pad + mask"]
            ROUTER["Metadata route router<br/>CERVICAL / THORACIC / LUMBAR<br/>AP / LATERAL"]
            ENCODER["Local encoder<br/>standard DINOv2 ViT-S/14<br/>manifest + SHA-256 verified"]
            BANKS["Route-specific normal reference banks<br/>bounded patch sampling<br/>prototype reduction"]
            PATCH["Patch nearest-neighbour score"]
            GLOBAL["Global OOD score<br/>Ledoit-Wolf Mahalanobis<br/>centroid fallback"]
            CALIBRATOR["Optional lightweight calibration<br/>threshold + sensitivity target"]
            AGGREGATE["Fail-safe score aggregation<br/>priority / standard / unsupported QC"]
        end
    end

    RADIOLOGIST -->|HTTPS :8443| BROWSER
    BROWSER -->|HTML / JS / assets| GATEWAY
    GATEWAY -->|/| WEB
    GATEWAY -->|/api/*| API
    RADIOLOGIST -->|label, curate, validate, govern| API
    DICOM_CLIENT -->|C-ECHO / C-STORE :11112| SCP

    API -->|sessions, studies, labels, datasets, jobs, models| POSTGRES
    API -->|read/write scoped files| ORIGINALS
    API -->|preview/result reads| DERIVED
    API -->|active bundle reads| MODELS
    API -->|enqueue ingestion/build/validation/inference| POSTGRES

    SCP -->|store raw file + create ingestion job| ORIGINALS
    SCP -->|job metadata, source AE, status| POSTGRES
    MIGRATE -->|schema before services| POSTGRES
    WORKER -->|FOR UPDATE SKIP LOCKED| POSTGRES
    WORKER -->|quarantine completion + derived output| ORIGINALS
    WORKER -->|write preview / QC artefacts| DERIVED
    WORKER -->|write immutable bundle| MODELS

    ORIGINALS -->|ingestion job| PREPROCESS
    PREPROCESS --> ROUTER
    ROUTER --> ENCODER
    ENCODER -->|reference features| BANKS
    BANKS --> PATCH
    ENCODER --> GLOBAL
    PATCH --> CALIBRATOR
    GLOBAL --> CALIBRATOR
    CALIBRATOR --> AGGREGATE
    AGGREGATE -->|persist result + audit event| POSTGRES
    AGGREGATE -->|result API| API

    POSTGRES -->|audit chain + model governance| API
    API -->|human review result| BROWSER
```

## Critical boundaries

- Browser mutations require a local session, role authorization and CSRF token. Passwords are Argon2id hashes; session cookies are HTTP-only and SameSite constrained.
- Patient identifiers are not used in URLs or derived-file names. Original files are addressed through local path tokens; derived previews do not retain identifying DICOM headers.
- Inference never emits a named diagnosis or a claim of clinical normality. Missing model integrity, route, QC or inference steps resolve to `UNSUPPORTED_QC` or review-priority behavior.
- The production ML path uses only the locally registered, hash-pinned standard Apache-2.0 DINOv2 asset. There are no runtime model downloads or telemetry connections.
- Model activation is governed by dataset freeze, held-out validation, integrity checks, audit events and explicit lock/activation actions.
