# V1 release checklist

Status: release candidate prepared in the public repository (`1.0.0-rc1`).
Do not tag or publish an official release until the owner explicitly approves
it. The open launch gate is tracked in issue #83.

## 1. Release candidate readiness (done in the repository)

- [x] Build from source with no compiler warnings:
  `bash scripts/build.sh`.
- [x] Focused checks pass on the reference laptop: text engine/selection,
  automatic planning, image offload, storage and repository checks. Commands:
  ```bash
  python tests/repo_check.py
  python -m compileall -q tests tools bench
  PATH="$PWD/runtime/ggml:$PATH" python tests/smart_text.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/auto_plan.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/auto_fit.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/auto_batch.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/ollama_local_select.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/ollama_engine.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/storage.py
  PATH="$PWD/runtime/ggml:$PATH" python tests/image_offload.py
  ```
  Record the commands and results in the PR; tests that need the live Ollama
  service or external servers skip cleanly when it is absent.
- [x] Version string `1.0.0-rc1` is consistent across `src/model.cpp`,
  `CHANGELOG.md` and `README.md`.
- [x] README is rewritten for V1: introduction, differentiators, screenshots,
  installation, quick start, architecture, developer API examples, fair
  comparison and honest limits.
- [x] Original logo and brand palette are in `assets/`; the built-in web UI
  uses the mark as its header icon and favicon. Chat, Image and System
  screenshots are captured from a live `nyala serve` session.
- [x] Full CLI/API reference is in [docs/CLI.md](CLI.md); image details are in
  [docs/IMAGE.md](IMAGE.md); design notes are in [docs/DESIGN.md](DESIGN.md).
- [x] Competitive numbers in README come from `bench/compete.py` and
  `bench/image_compete.py` runs recorded in [docs/RESULTS.md](RESULTS.md) and
  state the machine, settings and unmeasured competitors.
- [x] Issue and milestone triage is complete: completed work is closed,
  non-blocking improvements are under Post-V1 milestones, and V1 launch work
  is tracked in the `v1.0 Release` milestone.
- [x] GitHub Actions runs repository checks on `windows-latest`
  (`.github/workflows/ci.yml`): docs/assets links, version consistency,
  tracked-binary guard and Python syntax.
- [x] No model weights, DLLs/EXEs, toolchains, caches, result directories or
  credentials are tracked (`git ls-files`, `python tests/repo_check.py`).
- [x] Release and security audit: no credentials, secrets or sensitive files
  found in the working tree or Git history. GitHub secret scanning and push
  protection, Dependabot alerts and private vulnerability reporting are
  enabled. Nyala's own code is Apache-2.0 (`LICENSE`, `NOTICE`); all
  third-party MIT licences and copyright notices are preserved.
- [x] CI actions pinned to commit SHAs; `SECURITY.md` added for private
  vulnerability reports.

## 2. Pre-launch tasks (owner approval required)

- [ ] **Runtime distribution.** Decide how users receive the pinned runtime
  and toolchain. The source repository does not contain `runtime/` DLLs or
  `toolchain/w64devkit/`; publish a pinned runtime bundle (with licences) or a
  reproducible setup script before inviting external users.
- [ ] **Clean-machine rehearsal.** On a fresh Windows x64 checkout, follow the
  README installation steps, build, pull one small text model and verify
  `serve`, `/health`, `/v1/models`, chat streaming and an image request.
- [ ] **Full local test pass.** Run the complete suite on a quiet machine:
  `tests/verify.py`, `tests/fallback.py`, `tests/product_api.py`,
  `tests/spec_decode.py`, `tests/serve_prefix.py`, `tests/serve_concurrent.py`,
  `tests/image_api.py` (with `nyala serve` running) and `tests/gpt_oss.py`.
  Record the environment and any noise or skips.
- [ ] **Benchmark refresh.** Re-run `python bench/compete.py --reps 3 --batch 0`
  and `python bench/image_compete.py` on the release machine. Update README,
  `docs/RESULTS.md` and `CHANGELOG.md` only if the numbers change; keep the
  "not measured" caveats truthful.
- [ ] **Legal and naming.** Complete the trademark/domain checks listed in
  [NAMING.md](NAMING.md), review [ATTRIBUTION.md](ATTRIBUTION.md) and model
  licences, and confirm the Apache-2.0 licence, `NOTICE` and copyright line.
- [ ] **Repository presentation.** Upload `assets/nyala-logo.png` as the
  GitHub social preview in repository settings, confirm topics/description and
  add a release notes draft from `CHANGELOG.md`.
- [ ] **Final version and tag.** Change `src/model.cpp` and README/CHANGELOG
  from `1.0.0-rc1` to `1.0.0` only after sign-off, commit, tag `v1.0.0` on
  `main`, and push the tag. This step requires explicit owner approval.
- [ ] **Publish.** Create the GitHub release from the tag. This step requires
  explicit owner approval.

## 3. After launch

- [ ] Full build and smoke-test CI with the distributed runtime/toolchain
  (issue #17, Post-V1: Performance).
- [ ] Work through Post-V1 milestones: Performance, Memory and serving, and
  Coverage and quality.
- [ ] Keep the comparison and measured-results docs updated as competitors and
  hardware change.
