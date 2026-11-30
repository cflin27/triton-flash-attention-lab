VENV ?= .venv
PY   := $(VENV)/bin/python

.PHONY: help venv install test test-triton check-env smoke bench fmt lint clean remote

# 例：make remote CMD="python3 lessons/01_kernel_basics/example.py"
remote:
	@test -n "$(CMD)" || (echo '用法：make remote CMD="python3 lessons/xxx.py"'; exit 1)
	bash scripts/remote.sh $(CMD)

help:
	@echo "make venv       创建 .venv (python3.11)"
	@echo "make install    安装本项目 + 开发依赖"
	@echo "make test       本机可跑的全部测试（Triton 相关会自动 skip）"
	@echo "make test-triton 只跑 Triton kernel 测试（需 NPU/Linux）"
	@echo "make check-env  打印环境信息 + kernel 自检"
	@echo "make smoke      最小 Triton 向量加（NPU 上第一件事）"
	@echo "make bench      性能对比"
	@echo "make fmt        格式化"
	@echo "make remote     CMD=\"...\" 在远程 NPU 容器里执行"

venv:
	uv venv --python 3.11 $(VENV)

install:
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

test-triton:
	$(PY) -m pytest tests/test_triton_fa.py -v

check-env:
	$(PY) scripts/check_env.py

smoke:
	$(PY) scripts/smoke_add.py

bench:
	$(PY) scripts/bench.py --causal

fmt:
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

lint:
	$(PY) -m ruff check .

clean:
	rm -rf .pytest_cache .ruff_cache .triton_cache **/__pycache__
