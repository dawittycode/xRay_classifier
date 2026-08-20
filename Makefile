PYTHON ?= python
PIP ?= pip

bootstrap:
	$(PIP) install -e ".[dev]"
	cd frontend && npm ci

lint:
	ruff check backend scripts
	cd frontend && npm run lint

typecheck:
	mypy backend/spine_ai
	cd frontend && npm run build

test:
	pytest -q
	cd frontend && npm test

test-integration:
	pytest -q -m integration

test-e2e:
	cd frontend && npm run test:e2e

synthetic-data:
	$(PYTHON) scripts/create_synthetic_dicoms.py

dev:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

down:
	docker compose down

build:
	docker compose build

package-offline:
	bash scripts/package_offline_release.sh

verify-release:
	bash scripts/verify_release.sh
