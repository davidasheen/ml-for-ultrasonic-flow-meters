#!/bin/bash
uv venv --python 3.10 ./.venv
uv pip compile ./pychemauth-reqs.txt \
  --python 3.10 \
  --output-file ./pychemauth-lock.txt
uv pip sync --python ./.venv ./pychemauth-lock.txt
