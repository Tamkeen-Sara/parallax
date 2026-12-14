.PHONY: install web footage calibrate demo serve test test-postgres eval

install:
	pip install -e '.[serve,dev]'

web:
	cd frontend && npm install && npm run build

footage:
	parallax demo footage

calibrate:
	parallax reid calibrate

demo:
	parallax demo run

serve:
	parallax serve

test:
	python -m pytest -q

# The same suite on PostgreSQL with pgvector in Docker.
test-postgres:
	docker compose --profile postgres up -d --wait postgres
	PARALLAX_TEST_POSTGRES_URL=postgresql://parallax:parallax@localhost:5432/parallax python -m pytest -q

eval:
	parallax eval run --all
