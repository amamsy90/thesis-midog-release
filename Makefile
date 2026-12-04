.PHONY: test submission-zip

# Use the project's .venv Python when present, otherwise python3, otherwise python.
# Override with: make PYTHON=/path/to/python <target>
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif command -v python3 >/dev/null; then echo python3; else echo python; fi)

test:
	$(PYTHON) -m pytest -q tests

submission-zip:
	$(PYTHON) scripts/make_submission_zip.py
