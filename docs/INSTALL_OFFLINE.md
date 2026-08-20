# Offline installation

1. On a connected build host, build the API and web images, add the client-approved standard DINOv2 asset, and run `scripts/package_offline_release.sh`.
2. Transfer the archive through the client's approved media process.
3. Verify `SHA256SUMS` with `scripts/verify_release.sh`.
4. Replace the packaged Caddy internal-development certificate with the client-provided TLS certificate, trust chain and hostname configuration. The package creates a random initial database/bootstrap-admin secret at `secrets/postgres_password`; transfer it through the approved secret process, use it for the first `admin` login, then create the named local accounts required by the site. Confirm DICOM source AE/CIDR allowlists.
5. Load image archives into the local Docker runtime and start `docker compose up -d` without a pull operation.
6. Open the gateway on HTTPS port `8443` (or the configured `GATEWAY_PORT`), run the synthetic smoke test and confirm `/api/v1/health/ready` through the gateway.

The worker and PostgreSQL are attached to `sovereign_internal` with `internal: true`. From the worker container, the client may verify egress blocking with its host firewall and a controlled connection attempt to an approved test endpoint; the expected result is network failure. No application code performs any external connection.
