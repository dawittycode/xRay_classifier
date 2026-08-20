# Local deployment secrets

This directory intentionally excludes the actual `postgres_password` secret from Git.

For local Docker Compose, create `secrets/postgres_password` with a strong site-specific value before startup. The offline release packager generates a random initial secret in the release directory; replace it through the approved secret-management process before deployment.
