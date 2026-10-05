.PHONY: install web footage calibrate demo serve test eval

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

eval:
	parallax eval run --all
