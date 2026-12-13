# Repository Guidelines

For Ascend cost model work, start with [the handoff guide](docs/costmodel/README.md) for the branch, model assumptions, host tests, and pending device experiments.

## Project Structure

- `python/triton/` contains the Python language, compiler interface, and runtime. Shared C++ and MLIR code lives in `include/`, `lib/`, and `bin/`.
- `third_party/ascend/` contains the Ascend backend (`backend/`), compiler passes (`include/` and `lib/`), cost models (`costmodel/`), and Ascend-specific tests (`unittest/`). `AscendNPU-IR/` is a submodule.
- Shared tests live in `test/`, `unittest/`, and `python/test/`. Find documentation in `docs/en/` and `docs/zh/` and Ascend examples in `third_party/ascend/tutorials/`.

## Build and Test

- Follow `docs/en/installation_guide.md` for source-build dependencies and CANN setup. From the repository root, run `python -m pip install -e .` for an editable build.
- Run `make` to rebuild incrementally or `make triton-opt` to rebuild the shared pass driver.
- Run `make test-lit` for shared IR regression tests and `make test-cpp` for shared C++ unit tests. Run `cmake --build <build-dir> --target check-triton-ascend-lit-tests` for Ascend IR tests.
- Run `python -m pytest third_party/ascend/unittest/costmodel_ut/test_ub_model.py` for a focused UB-model check. Run device tests in a matching CANN and Ascend NPU environment.

## Style and Regression Coverage

Use spaces and follow `.editorconfig` and `.clang-format`. Indent Python and TableGen with four spaces, and C++, MLIR, CMake, and YAML with two. Use snake_case for Python functions and follow nearby LLVM/MLIR conventions in C++. Pre-commit runs Ruff and clang-format among other checks.

Add a minimized regression for functional fixes. Use `test_*.py` files and `test_*` functions for pytest. For pass changes, use a small `.mlir` input with a `RUN:` line and targeted FileCheck assertions.

## Commits and Pull Requests

Use a component, change type, and imperative summary, following recent history such as `[Libdevice](fix) Handle NaN and inf special values in atan2`. Sign off commits with `git commit -s` for the DCO check.

Use `.github/PULL_REQUEST_TEMPLATE.md`. Explain the motivation, link related issues, and report validation commands and results. For performance changes, include the target hardware and measurement conditions. New contributors should complete the template checklist, which includes `pre-commit run --from-ref origin/main --to-ref HEAD`.
