.PHONY: run test docker-run

run:
	PYTHONPATH=src python3 src/main.py

test:
	PYTHONPATH=src pytest -v

docker-run:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
