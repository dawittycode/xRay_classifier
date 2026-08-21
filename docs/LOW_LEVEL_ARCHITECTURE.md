# Spine Triage AI low-level architecture

Copy the Mermaid block below into [Mermaid Live](https://mermaid.live), or open this Markdown file in a Mermaid-enabled editor.

```mermaid
flowchart LR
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

    classDef client fill:#fff,stroke:#cfdbde,color:#183943;
    classDef ingress fill:#f7fbfb,stroke:#8bb9be,color:#183943;
    classDef internal fill:#f4f8f9,stroke:#9ab4bb,color:#183943;
    classDef ml fill:#eff8f6,stroke:#a9cfca,color:#183943;
    classDef model fill:#f4f1fb,stroke:#c8bfe1,color:#183943;
    class BROWSER,DICOM_CLIENT,RADIOLOGIST client;
    class GATEWAY,WEB,API,SCP ingress;
    class MIGRATE,WORKER,POSTGRES,ORIGINALS,DERIVED internal;
    class PREPROCESS,ROUTER,PATCH,GLOBAL,CALIBRATOR,AGGREGATE ml;
    class ENCODER,BANKS,MODELS model;
```
