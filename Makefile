.PHONY: install api web test lint gradcheck benchmark up

install:
	python -m pip install -r requirements-dev.txt
	npm --prefix web ci

api:
	python main.py serve

web:
	npm --prefix web run dev

test:
	python -m pytest
	npm --prefix web test

lint:
	ruff check .
	mypy src experiments main.py benchmarks
	npm --prefix web run lint
	npm --prefix web run typecheck

gradcheck:
	python main.py gradcheck

benchmark:
	python main.py benchmark

up:
	docker compose up --build
