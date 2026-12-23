# AGENTS.md

Rules for any engineer, human or AI agent, working in this repository. `CONTRIBUTING.md` is the upstream rulebook and
applies in full, with the scope corrections in §2. Every rule below was checked against the tree at `b4d73a8e5`
(merge of upstream Basalt-Ada v0.10.0-ada.2; December 2026) and names real files you can grep. Where this file and a
doc disagree, this file, `README.md` and the build files (`CMakeLists.txt`, `cmake/`, `.github/workflows/release.yml`)
are what the code actually does.

## 1. What this repository is

This repository is a fork of Basalt with two different platforms in view:

- **Inherited base — Basalt-Ada v0.10.0-ada.2 (`sm_89`, RTX 40-series).** The current code and docs are inherited
  from it: a local LLM inference engine with a C++20 / CUDA 13 core (`src/`, `include/`) and a Python stdlib server
  (`serve/`) exposing OpenAI- and Anthropic-compatible APIs and a web UI.
- **Target platform of the fork — NVIDIA Ampere `sm_86`** (owner decision, 23.12.2026). `main` is the working branch
  of the fork. The port has not landed yet, and the status is honest until it does: `cmake/target_arch.cmake` accepts
  only `89|120|121`, so an `sm_86` build does not configure today; `89` is what the inherited base is built and
  verified with meanwhile (§4).

Mixture-of-experts models can keep experts in system RAM or on peer cards; `-DPEER_AMPERE=ON` builds sm_86/sm_80 peer
kernels and `-DPEER_ADA=ON` builds sm_89, both default OFF (`CMakeLists.txt:35-36`). Linux and Windows x64 are the
shipped targets (`release.yml:39-42`, `Dockerfile:39`).

`include/basalt/` mirrors `src/`:

```
src/models/<arch>/                 one model: adapter, session, kernels; its private headers live here too
include/basalt/models/<arch>/      the model's public headers (e.g. museglimmer/kernels.hpp)
include/basalt/model/adapter.hpp   engine<->model seam: ModelAdapter, ModelSession, ModelDesc, Result
src/core/ src/kernels/ src/prefill/ src/spec/ src/vision/ src/ngram/ src/dense/ src/artifact/
                                   shared engine: KV, expert tiers, CUDA/CPU kernels, prefill, spec decoding
src/program/                       CLI and serving loop: generate, serve (Runtime/Request), bench, grammar, tokenizer
src/platform/ include/basalt/platform/   the only place with OS code (Linux and Windows bodies)
include/basalt/ggml/ src/prefill/mmq/ src/vision/stb_image.h   vendored code (MIT, THIRD_PARTY_LICENSES)
serve/api/ serve/engine/ serve/models/ serve/util/ serve/web/ serve/tests/
                                   server: HTTP surfaces, engine process, per-model dialects, UI, tests
tests/<area>/                      C++ unit tests (243 *_test.cpp) and kernel parity checks (116 *_parity.cpp)
tools/                             converter, flag generator, check_* gates, quality suite, migrations
data/flags.toml                    single source of truth for every flag and config key
docs/ cmake/                       architecture/, models/, precision/, configuration/; CMake modules, presets
```

Shared code sees a model only through `ModelAdapter` / `ModelSession` (`include/basalt/model/adapter.hpp:3-5,194,598`),
implemented under `basalt::models::<arch>` and registered by one id in `BASALT_BUILTIN_MODELS`
(`cmake/models.cmake:6`). One serving loop (`src/program/serve/`, `docs/architecture/serving.md`) runs every request;
a model plugs virtual calls into it. The engine tokenizes, draws and owns the math; `serve/` parses, routes and
streams and names no model in its core: per-model behaviour is a dialect in `serve/models/` (`dialect_for`,
`serve/models/__init__.py:103`). OS calls sit behind `src/platform/`. Every flag and config key is declared once in
`data/flags.toml`, from which `tools/flags/gen.py` writes C++ tables, `--help`, the JSON schema and docs rows.

## 2. Fork specifics: upstream text that is stale (do not follow it)

- **The fork targets Ampere `sm_86`; Ada `sm_89` is the inherited base, not the target.** Do not write new code for
  `sm_89` as a target and do not treat any Ada-only statement below as the fork's goal. What the inherited docs say
  (base facts, kept honest until the docs epic rewrites them): `CONTRIBUTING.md:3,7` (merged from Basalt-Ada)
  prescribes `sm_89` as the main-GPU target; `docs/platforms.md:3-7` still says "Blackwell only (sm_120/121)" —
  that is upstream scope; `README.md:3`, `release.yml:39,42,74`, `Dockerfile:39` and `.coderabbit.yaml:23` describe
  the Ada base. The inherited code guards sm_90+ PTX/TMA/cluster/FP4-block-scaled instructions so the base still
  compiles (a test that needs such hardware exits 77, T4); keep `-DPEER_*=ON` optional and off by default —
  `-DPEER_AMPERE=ON` builds sm_86/sm_80 peer kernels, `-DPEER_ADA=ON` builds sm_89 (`CMakeLists.txt:35-36`).
- **`CMAKE_CUDA_ARCHITECTURES` defaults to 120 (x86-64) or 121 (Arm64)** (`cmake/target_arch.cmake:16-22`) and the
  `release` preset (`cmake/presets/Linux.json`) does not set it: always pass the architecture explicitly, or you
  silently build sm_120 cubins. The fork's target is `86`, but until the port lands `cmake/target_arch.cmake` rejects
  it (it accepts only `89|120|121`); today the inherited base is built and verified with `-DCMAKE_CUDA_ARCHITECTURES=89`
  (`README.md:50`, `release.yml:74` describe the Ada base, not the fork target).
- **No PR CI and no `make check`.** `.github/workflows/` has one file, `release.yml` (release archives only); the
  nine upstream PR/community workflows were removed in `134b43880`; no Makefile, no `scripts/`. The gate is the
  command list in §4 — run it yourself; nothing else will. `CONTRIBUTING.md:69`,
  `data/flags.toml:6`, `tools/flags/gen.py:4-5`, `docs/ci/*.md` still describe those removed workflows.
- **History merges with merge commits**, not the rebase-and-merge this file used to ask for (511 merges, e.g.
  `Merge pull request #2655 from ...`, `Merge upstream Basalt v0.10.0 ...`). Rebase the branch on `main` before
  review (`.github/PULL_REQUEST_TEMPLATE.md:76`), then merge with a merge commit.
- **Evidence rules stay** (`CONTRIBUTING.md:28-43`, `.github/PULL_REQUEST_TEMPLATE.md`): kernel, numerics and
  performance changes carry parity/microbench/`basalt-bench`/quality numbers in the PR; Python, tools and docs
  changes carry tests and the §4 gate. No bot enforces either — write what you ran.

## 3. Agent conduct (kept from the upstream AGENTS.md)

- **Design the end state first.** Design the architecture properly and read similar code before writing code. If a
  model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements
  before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier
  numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Search open issues and PRs before proposing one. Do not claim ABBA
  or KLD validation is complete unless the run evidence exists, is verifiable, and is tied to candidate and baseline
  revisions.
- **No amends, no force-pushes.** Always make new commits (`CONTRIBUTING.md:54`); never pass `--no-verify`.
- **Don't push or publish anywhere** (GitHub, Hugging Face, any remote) without the owner's approval.
- **Don't write tools nobody asked for.** Repository check scripts under `tools/` are the only scripts allowed
  (`CONTRIBUTING.md:11`).

## 4. Commands and the gate

Verified on 2026-12-23 on a CPU-only Linux x86-64 host (Python 3.14.9, uv 0.13.13, node 26.15.1, 4 vCPU; no CMake,
Ninja or `nvcc` installed). Lines marked **[needs toolchain]** require CMake 3.24+ (3.30+ for `CMakePresets.json`,
`docs/building.md:20-21`) / Ninja / CUDA 13 `nvcc` / GCC 13+ (or a GPU) and were not run on that host; their arguments
come from `README.md:46-58`, `docs/building.md:118-131` and `release.yml:74`.

```sh
uv sync --group test                            # .venv from uv.lock, plus pytest, pytest-xdist, safetensors
```

Build **[needs toolchain]** (tests: add `-DBUILD_TESTING=ON`; one model: `-DBASALT_MODELS=qwen4exp`). The fork's
target architecture is `86` (Ampere `sm_86`); until the port lands `cmake/target_arch.cmake` does not accept it
(only `89|120|121`) — to verify the inherited Ada base today, use `-DCMAKE_CUDA_ARCHITECTURES=89` (`README.md:50`,
`release.yml:74`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
cmake --build build                             # -> bin/basalt, bin/basalt-bench, bin/basalt-vision, ...
ctest --test-dir build -L cpu -LE avx512 -j 4 --output-on-failure --timeout 300
python3 tools/check_isa_isolation.py build      # AVX-512 only in its designated objects
tools/run_sanitizer.sh <parity-binary> [args]   # memcheck with a guard band; two planted controls first
```

Run **[needs toolchain]**:

```sh
bin/basalt doctor                              # driver, GPU, cuBLAS, Python packages
bin/basalt doctor --config basalt_config.json
bin/basalt config check basalt_config.json     # validates config v2 without starting the server
bin/basalt serve --config basalt_config.json   # execs .venv/bin/python -m serve.server
```

**The gate** — run all of it from the repository root before every commit. There is no `make check`; this block is
its factual analog, every line must exit 0:

```sh
set -e
bash tools/check_cu_includes.sh
bash tools/check_platform_boundary.sh
bash tools/check_stderr_logging.sh
python3 tools/flags/gen.py --check
python3 tools/check_benchmarks.py
.venv/bin/python -m pytest serve/tests -n auto --dist worksteal -q
.venv/bin/python -m unittest discover -s tools/convert -p "test_*.py"
.venv/bin/python -m unittest discover -s tools/migrations -p "test_*.py"
for f in serve/tests/test_web_bench.cjs serve/tests/test_web_chat.cjs serve/tests/test_web_i18n.cjs \
         serve/tests/test_web_logs.cjs serve/tests/test_web_monitor.cjs; do node "$f"; done
```

Then run the checks **known red on HEAD** (2026-12-23, re-verified on `b4d73a8e5`) whenever your change touches their
area: add no new finding; clearing one is welcome.

| Command | State on HEAD | Cause |
| --- | --- | --- |
| `bash tools/check_model_layering.sh` | 4 findings | `src/program/generate/adapter.cpp:74` (`arch->s == "qwen4exp"`), `src/prefill/moe_fp4_ada.cuh:558` (default widths 2560/640); new from upstream v0.10.0-ada.2: `include/basalt/kernels/zha.hpp:47` and generated `src/program/cli/flag_help.inc:23` name Inkling 2 in shared code |
| `python3 tools/check_file_lines.py` | 1 problem | `tools/convert/convert.py` 1037 lines, limit 1000 |
| `.venv/bin/python -m pytest tools --ignore=tools/test_community_sync.py -n auto --dist worksteal -q` | 5 failed, 796 passed, 35 skipped | `tools/test_community_gate.py::Workflows::*` (4) and `tools/test_llm_review.py::Client::test_ui_screenshot_workflow_guards_bot_comments` read YAML deleted in `134b43880` |
| `.venv/bin/python -m pytest tools/test_community_sync.py` | collection error | reads missing `.github/workflows/community-sync.yml` |
| `node serve/tests/test_web_shell.cjs` | fails, rc 1 | UI renamed to "Basalt-Ada", the test expects "Basalt" |

Measured green results on `b4d73a8e5`: `pytest serve/tests ...` 2659 passed, 21 skipped, 5 min 4 s; convert 613 tests
OK (7 skipped); migrations 18 OK; `check_benchmarks.py` prints `docs/community: ok, 542 runs`; the three shell
checks print `ok`, the five node tests `ok` / `passed`.

## 5. Code rules

**Right** is real code in this tree; **Wrong** is a real relic or the counter-example not to write.

### Style and formatting

- **S1. Indent:** 4 spaces in C++/CUDA and Python, 2 in `serve/web/*.js`; no tabs. Right: `include/basalt/log.hpp:28-31`. Wrong: a tab (0 of 1 969 C++/CUDA files).
- **S2. Line length:** aim ≤120 chars (p95 = 118 in C++/CUDA); no formatter config exists (no `.clang-format`, `.editorconfig`, ruff config) — match the file and wrap by hand. Right: `serve/handler_body.py:15-32`. Wrong: a 200-char line (p99 = 131).
- **S3. Headers:** `#pragma once` (608 of 610; two exceptions are vendored). Right: `include/basalt/log.hpp:13`. Wrong: `#ifndef` include guards.
- **S4. Includes:** own header first, then project headers, then `<...>` in its own block. Right: `src/model/batch_check.cpp:2-11`, `src/models/museglimmer/adapter.cpp:3-13`. Wrong: `<string>` before `"basalt/log.hpp"`.
- **S5. File banner:** a C++/CUDA source opens with `// <path> - <what it does>`; doc comments are `///`, never `/** */`. Right: `include/basalt/log.hpp:1-12`, `tests/kernels/gqa_window_parity.cpp:1-24`. Wrong: a `.cu` starting straight with `#include`.
- **S6. Braces and spacing:** K&R, `} else {` on one line, space after a keyword, no space before `(`. Right: `include/basalt/log.hpp:39-49`. Wrong: Allman braces.
- **S7. C++20 without compiler extensions**, exceptions not used as an error channel (L4, E4). Right: `CMakeLists.txt:25-27`. Wrong: a GNU extension, `throw` as a normal return path.
- **S8. Python module docstring** first (one line); `tools/` scripts add `#!/usr/bin/env python3` and usage. Right: `serve/config.py:1`, `tools/check_file_lines.py:1-12`. Wrong: a module starting with an import.
- **S9. Python imports:** stdlib → third-party → `serve`/`tools`, alphabetical per group; after a `sys.path` tweak mark the next imports `# noqa: E402` (557 uses). Right: `serve/frontend.py:10-29`, `serve/server.py:33-39`. Wrong: `serve` sorted into stdlib.
- **S10. CUDA units:** `__device__` stage functions take the block/warp index, `__global__` wrappers stay thin; shared device code is a kernel-free `.cuh`; `#include "*.cu"` only via `tools/cu_includes.allow` (`tools/check_cu_includes.sh`); never `cp.async.bulk.shared::cluster` (TMA: `cp.async.bulk.tensor.*.shared::cta`). Right: `src/kernels/cuda/gdn_window.cu:41-57`. Wrong: `#include "other_kernel.cu"`.
- **S11. Web UI:** classic scripts (`"use strict"`, no bundler or npm), one view per file registered on `globalThis.BTViews`, user-visible strings in `serve/web/i18n-*.js` (9 locales). Right: `serve/web/app.js:1-4`. Wrong: hard-coded English in `app.js`.

### Naming

- **N1. Cases:** types/enums `PascalCase`; functions, variables, fields `snake_case`. Right: `ModelDesc`, `validate_meta`. Wrong: `validateMeta`, `pBuffer`.
- **N2. File-scope constants:** `inline constexpr kCamelCase` (1 569 vs 226 UPPER_CASE). Right: `kGqaMaxWindow` (`include/basalt/kernels/gqa_attn.hpp:26`), `kArch` (`src/models/museglimmer/meta.hpp:12`). Wrong: `Q8K_BYTES_PER_BLOCK` (`src/models/qwen4exp/decode/layer_internal.hpp:27`, a relic).
- **N3. Enums:** `enum class` with scoped names (94 vs 18 plain). Right: `Status::Refused` (`include/basalt/model/adapter.hpp:86`), `Level::warning`. Wrong: `enum Status { OK }`.
- **N4. Members:** private fields end with `_`, never `m_`. Right: `entries_`, `segment_pool_` (`include/basalt/core/conversation_cache.hpp:991-994`). Wrong: `m_meta_` (`include/basalt/models/qwen4exp/decode/dmtp.hpp:225`, a relic).
- **N5. TU-local helpers:** anonymous `namespace { }`, not `static` (867 vs 265). Right: `src/model/batch_check.cpp:15-30`. Wrong: `static size_t pattern_max_match_bytes` (`src/program/grammar/grammar.cpp:303`, a relic).
- **N6. Namespaces:** `basalt::<layer>` and `basalt::models::<arch>`, closed `}  // namespace <name>`; a model never opens a shared namespace (`tools/check_model_layering.sh:54-61`); shared code never includes model headers. Right: `include/basalt/log.hpp:22,52`, `src/models/museglimmer/adapter.cpp:15-16`. Wrong: `namespace basalt::program` inside `src/models/`.
- **N7. Files:** `snake_case`, mirroring the layer: `include/basalt/<layer>/<name>.hpp` ↔ `src/<layer>/<name>.cpp`; a module-private header is `*_internal.hpp` beside the code; model headers sit in `src/models/<arch>/`. Right: `include/basalt/core/expert_cache.hpp` ↔ `src/core/expert_cache.cpp`, `src/program/grammar/schema_internal.hpp`.
- **N8. Python names:** module constants `UPPER_CASE`, private `_name`, classes `PascalCase`, files `snake_case`. Right: `CONFIG_VERSION` (`serve/config.py:26`), `_checked_max_tokens` (`serve/handler_body.py:39`). Wrong: `CONFIGVERSION`.
- **N9. Keys:** user-facing names (CLI flags, `basalt_config.json`, `data/flags.toml`) are `kebab-case` (`max-context`); internal JSON is `snake_case` (`serve/util/logbuf.py:42-43`; `ram_bw_gbs`, `serve/web/app.js:14`). Wrong: `"maxContext"` in a config file.

### Layers and structure

- **L1. Shared code is model-agnostic:** no model name, token id, width or header outside `src/models/<arch>/` and `include/basalt/models/<arch>/`; a model includes only itself and shared code (`tools/check_model_layering.sh`). Right: `include/basalt/model/adapter.hpp:3-5`. Wrong: `arch->s == "qwen4exp"` at `src/program/generate/adapter.cpp:74`.
- **L2. Model contract:** `make_adapter()` under `basalt::models::<arch>` implementing `ModelAdapter`/`ModelSession` (`include/basalt/model/adapter.hpp:194,598`); registration is one id in `BASALT_BUILTIN_MODELS` (`cmake/models.cmake:6`), a `src/models/registry_table.cpp` row, `docs/models/<arch>.md`, `docs/model-file/<arch>.md`, an entry in `docs/models/models.json` and a dialect in `serve/models/` (`docs/architecture/adding-a-model.md`). Right: `src/models/museglimmer/adapter.cpp:25-32`. Wrong: an `if (arch == ...)` branch in shared code.
- **L3. `validate()` / `validate_meta()`** return `""` on success and a sentence naming the broken key or value otherwise; they never throw. Right: `src/models/museglimmer/meta.hpp:19-27`. Wrong: `throw std::runtime_error("bad architecture")`.
- **L4. Engine results:** session and kernel APIs return `model::Result{Status::Ok | NotImplemented | Error | Refused, message}`; `throw` only for parse/validation failures in `src/program/grammar/` and model loaders. Right: `include/basalt/model/adapter.hpp:82-92`. Wrong: a `bool` return with the failure only logged.
- **L5. Platform seam:** OS calls, `_WIN32`, `windows.h`, `mmap`, `VirtualAlloc`, `/proc` only in `src/platform/` and `include/basalt/platform/`, each with a Linux and a Windows body and a test in `tests/platform/` (`tools/check_platform_boundary.sh`, `docs/architecture/platform-code.md:3-7`). Right: `src/platform/file.cpp`. Wrong: `#ifdef _WIN32` in `src/core/`.
- **L6. One serving loop:** `Runtime`/`Request` in `src/program/serve/` run every request of every model; a model plugs in through adapter virtual calls and never forks the loop (`docs/architecture/serving.md:3-25`); qwen4exp's own serving derives from them inside `src/models/qwen4exp/serve/`. Right: `docs/architecture/serving.md:1-25`. Wrong: a second request loop in a model directory.
- **L7. Engine does the work, server serves:** tokenizing and per-request work are C++ (`src/program/tokenizer`, `src/program/serve`); `serve/` parses, routes, streams, names no model in its core and never repairs model output; per-model prompt/parse rules are a dialect in `serve/models/<arch>.py` behind `dialect_for`. Right: `serve/models/__init__.py:103-137`. Wrong: `if arch == "gemma4":` in `serve/server.py`.
- **L8. Generated files are never hand-edited:** declare in `data/flags.toml`, run `python3 tools/flags/gen.py`, commit the outputs (`flag_table.inc`, `flag_defaults.hpp`, `flag_help.inc`, `bench_help.inc`, `basalt_config.schema.json`, docs rows); CMake compares the table's SHA-256 and `gen.py --check` checks the rest. Right: `data/flags.toml:1-7`. Wrong: editing `docs/configuration/basalt_config.schema.json` by hand.
- **L9. Limits:** source ≤ 1000 lines (`tools/check_file_lines.py`; classify a new extension in `SOURCE`/`DATA`), docs ≤ 300 lines (`CONTRIBUTING.md:57`; 6 legacy violations, do not add more), vendored code keeps its upstream name and is listed in `VENDORED` and `THIRD_PARTY_LICENSES`. Wrong: a 1100-line `.cpp`.
- **L10. One fast path, no shims, no dead code:** the winner replaces the old path; removed flags are gone (no alias, no fallback — the unknown-flag error is the message); new settings are flags or config keys in `data/flags.toml`, never a new env var (the `BASALT_*` A/B switches in `docs/configuration/diagnostics.md:206-216` are pre-existing, do not extend); defaults change only after a measured run on the hardware where they are picked (`CONTRIBUTING.md:12-16`). Wrong: `std::getenv("BASALT_NEW_KNOB")`.

### Errors, logs, config

- **E1. Engine stderr** only via `basalt::log::info/warn/error` with a `basalt <area>` tag; never `fprintf(stderr, ...)`, `std::cerr`, `perror` (`tools/check_stderr_logging.sh`; `tools/stderr_logging.allow` only shrinks). Right: `include/basalt/log.hpp:79-82` and any `log::error("basalt ...", ...)`. Wrong: `std::fprintf(stderr, ...)` (legacy only: `src/models/hy4flash/dfly_real.cpp:82`).
- **E2. The level is the meaning:** warning = a fallback or lost function, error = a failure or refusal, else info; format `basalt <area>: [warning: |error: ]<text>`; text is a terse English fact (what was decided, its value, at most the flag that changes it); lines the server parses never change text. Right: `include/basalt/log.hpp:1-12`, `tests/core/log_test.cpp:25-30`. Wrong: a line without its level marker, or `"Something went wrong"`.
- **E3. No `logging` in the server:** lines go to stdout with the `[server] ` prefix and are mirrored into `LogBuffer` (`serve/util/logbuf.py:17,31-43`); keep `flush=True` on stdout lines written before a blocking wait. Right: `serve/service_load.py:90,99`. Wrong: `logging.getLogger(__name__).warning(...)`.
- **E4. Python refusals:** `ValueError("<key>: expected <X>, not <got>")`; engine/process states use the classes in `serve/engine/errors.py`; HTTP-level refusals carry the status (`BadBody(status, msg)`, `serve/handler_body.py:27-32`); never a bare `except:`. Right: `serve/handler_body.py:47,49`, `serve/security.py:42,44`. Wrong: `raise Exception("bad")`, `except: pass`.
- **E5. Untrusted input:** validate against an explicit allowlist, normalize before comparing, compare secrets in constant time, strip control characters and cap length before logging an untrusted identifier. Right: `serve/security.py:48-58`, `serve/handler_body.py:55-58`. Wrong: a regex deny-list of hostile strings.
- **E6. Secrets come from files** (`--api-key-file`: first line, `utf-8-sig`), never an env var, never in logs; a non-loopback bind without a key is refused (`serve/security.py:21-23`); the config is closed-world (unknown key fails). Right: `serve/security.py:35-45`. Wrong: `os.environ["BASALT_API_KEY"]`.
- **E7. Atomic publish:** any file a reader can see is written to a temp file in the same directory, then `os.replace`. Right: `serve/totals.py:88-99`, `serve/engine/vision.py:551`. Wrong: `open(path, "w")` on live state.
- **E8. Config v2:** `basalt_config.json` (`CONFIG_VERSION = 2`, `serve/config.py:26`) = `{version, models[], engine{}, server{}}`; `//` comments allowed outside strings; paths relative to the config file; keys are flag names without dashes; CLI → file → defaults; check with `bin/basalt config check FILE`. Right: `docs/configuration/index.md`, `serve/config.py:26-37`. Wrong: a config key with no `data/flags.toml` entry.

## 6. Tests

- **T1. Python tests:** `unittest.TestCase` classes named for the feature, methods `test_<what is true>`; pytest is only the runner (`pytest.ini`: `testpaths = serve/tests tools`) — no fixtures, no `import pytest` outside `tools/test_release_manifest.py`. Right: `serve/tests/test_config.py:123-145`. Wrong: `@pytest.fixture`.
- **T2. Mocks:** `unittest.mock` only; shared helpers in `serve/tests/support.py` (`free_port`, `merged`, `Tty`); scripted engine `serve/engine/mock.py`. Right: `serve/tests/test_config.py:131`. Wrong: `monkeypatch.setattr(...)`.
- **T3. C++ tests:** one executable per test — `tests/<area>/<name>_test.cpp` (unit), `*_parity.cpp` (kernel parity) — registered with `basalt_cpu_test`/`basalt_gpu_test` so each has a `cpu` or `gpu` label; `ctest -L cpu` runs without a GPU. Right: `cmake/tests_host.cmake:10`, `tests/core/log_test.cpp`. Wrong: `add_test(...)` with no label.
- **T4. Skips exit 77** — never 0, never a failure; suites go through `run_suite()` (`tests/common/suite_main.hpp`) so `--filter` works. Right: `tests/common/suite_main.hpp:32-44`, `tests/kernels/gqa_window_parity.cpp:24`. Wrong: `if (!gpu) return 0;`.
- **T5. Kernel parity test is mandatory:** `std::mt19937` inputs at real model geometry, max absolute and relative error against the kernel it replaces and the double-precision CPU reference, bitwise invariance across width and token position, frozen hashes where the change must be bitwise-neutral; report both errors in the PR. Right: `tests/kernels/gqa_window_parity.cpp:1-24,62-66`, `CONTRIBUTING.md:28`.
- **T6. Deterministic, byte-exact tests:** fixed seeds; `.gitattributes` pins `tests/data/native_experts/** -text` and LF for `data/flags.toml` and `docs/community/runs/**`; `conftest.py:6-9` pins BLAS threads to 1. Right: `tests/kernels/gqa_window_parity.cpp:62-66`. Wrong: an unseeded `random` draw.
- **T7. Placement and coverage:** server → `serve/tests/test_<area>.py`; tools → `tools/test_<x>.py` or unittest beside the tool (`tools/convert/test_*.py`); web UI → `serve/tests/test_web_<x>.cjs`; C++ → `tests/<area>/` or `src/models/<arch>/*_test.cpp`. A bug fix adds a regression test; a new flag or config key adds a case to `serve/tests/test_config.py` or `tools/test_flag_table.py`; a new dialect adds its template to `dialect_services()` in `serve/tests/test_reasoning_effort.py` (`docs/architecture/adding-a-model.md:28-30`).

## 7. Commits and pull requests

- **C1. Subject: `<area>: <what it does>`** — English, imperative, no personal names; area is the layer, model or tool, and two areas may be listed (`platform, docs`). `fix:`/`feat:` Conventional Commits are not used — `area:` replaces them (`CONTRIBUTING.md:51`; 190 of the last 200 subjects). Right: `417b5c4bd museglimmer: preserve scaled NVFP4 and BF16 GGUF projections on Ada`. Wrong: `fix: fixed bug`.
- **C2. One logical change per commit; each commit builds;** the body states before/after and the evidence (measurements, test names) when the subject cannot; a small cross-area change is one commit. Median over the last 200 commits: 2.5 files, 29 lines. Right: `d048ea4bd kernels: the reference draft tree rounds its edge scores as the pairs tree does`.
- **C3. No amends, no force-pushes on shared branches, no `--no-verify`**; add new commits.
- **C4. PRs merge with a merge commit into `main`**, keeping branch titles in history (`Merge pull request #2655 from ...`); rebase the branch on `main` before review (`.github/PULL_REQUEST_TEMPLATE.md:76`); upstream syncs are `Merge upstream Basalt vX.Y.Z` on `main`.
- **C5. Never push or publish anywhere without the owner's approval**; search open PRs and issues for duplicates first; adapted code keeps its original authors as `Co-Authored-By` (`CONTRIBUTING.md:53`); no personal names, serving configurations or hardware names in commits, comments or docs (`CONTRIBUTING.md:52`).
- **C6. A PR description is `.github/PULL_REQUEST_TEMPLATE.md` in full, in order**; an untouched section gets `n/a` and the reason (never deleted, never replaced by your own summary); "Tests run" gets the exact commands and results; the Evidence rows get the parity/microbench/`basalt-bench`/quality numbers or `n/a` and why.
- **C7. Docs travel with the change:** a behaviour or number change updates its `docs/` page and the `docs/precision/` page it quotes in the same change; a new model adds `docs/models/<arch>.md`, `docs/model-file/<arch>.md` and its `docs/models/models.json` entry; changelog entries go in `docs/changelog/`; web UI text uses "Basalt" and no em dashes (`CONTRIBUTING.md:31-32,57`).
- **C8. No notes, scratch files or generated reports in the repository** (`CONTRIBUTING.md:56`): analysis artifacts stay outside git or are deleted before a PR.
- **C9. Branches:** local work uses `feature/`, `fix/`, `hotfix/`, `docs/`, `chore/`, `refactor/` + English kebab-case slug; upstream contributor branches are `<area>/<slug>` (`qwen4exp/dflash2-ple-anchor`). Delete a branch after its merge.

## 8. Antipatterns: do not do this, do that instead

| Don't | Do instead | Checked by |
| --- | --- | --- |
| `std::fprintf(stderr, ...)` / `std::cerr` in the engine | `log::error("basalt <area>", ...)` (`include/basalt/log.hpp`) | `tools/check_stderr_logging.sh` |
| `#include "other.cu"` | shared device code in a kernel-free `.cuh`, or a line in `tools/cu_includes.allow` | `tools/check_cu_includes.sh` |
| `#ifdef _WIN32`, `mmap`, `/proc` in `src/core` | a seam in `src/platform/` with Linux and Windows bodies | `tools/check_platform_boundary.sh` |
| `arch->s == "qwen4exp"` or a model's width in shared code | the rule belongs in `src/models/<arch>/` or a `serve/models/<arch>.py` dialect | `tools/check_model_layering.sh` |
| hand-editing `flag_table.inc`, `--help`, the schema | edit `data/flags.toml`, run `python3 tools/flags/gen.py`, commit the outputs | `gen.py --check`, `cmake/flag_table.cmake` |
| a new `getenv` / env-var knob | a flag or config key declared in `data/flags.toml` | review |
| `static` helper at file scope | anonymous `namespace { }` | review |
| `m_` member prefix, `UPPER_CASE` constexpr | trailing-`_` member, `inline constexpr kCamelCase` | review |
| `throw` or `bool` from a session call | `model::Result{status, message}` | review |
| `logging.info(...)`, `print()` without `flush` | `print("[server] ...", flush=True)` and `LogBuffer` | review |
| `except: pass`, `raise Exception(...)` | catch the specific error; `ValueError("<key>: expected X, not <got>")` | review |
| `@pytest.fixture` | a helper in `serve/tests/support.py` or `setUp` | review (0 fixtures in tree) |
| `open(path, "w")` on live state | temp file in the same dir + `os.replace` | review |
| `if (!gpu) return 0;` in a test | `return 77;` through `run_suite()` | `ctest`, `.coderabbit.yaml:45` |
| omitting `-DCMAKE_CUDA_ARCHITECTURES` | pass it explicitly — the fork target is `86` (until the port lands `cmake/target_arch.cmake` rejects it; `89` verifies the inherited base); the default is 120 | `cmake/target_arch.cmake:16-22` |
| a compatibility alias for a removed flag | delete the old path; the unknown-flag error is the message | `CONTRIBUTING.md:13` |
