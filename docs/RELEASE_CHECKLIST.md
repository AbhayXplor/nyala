# Release checklist

For a v0.2 (or later) release:

1. Build from a clean tree: `bash scripts/build.sh` and
   `bash scripts/build_tools.sh`; no compiler warnings.
2. `python tests/verify.py`: no FAIL or WARN (INFO is the expected status for
   CPU cases); record the result directory in docs/RESULTS.md.
3. `python bench/run_bench.py` on a quiet machine; check the run against the
   ranges in docs/RESULTS.md and note the noise if it is outside them.
4. Smoke-test the server: `/health`, `/v1/models`, non-stream and
   `stream: true` completions, a context-overflow error.
5. Check that no model weights, DLL/EXE files, toolchains, caches, or result
   directories are staged (`git status`, `git ls-files`).
6. Update CHANGELOG.md, README (options, measured results, known limits) and
   docs/RESULTS.md; bump the version string in `src/nyala.h` (`version()`).
7. Tag `vX.Y.Z` on main and push the tag; keep the repository private until
   the public-launch checklist (licences, attribution, name check) is signed
   off by the owner.
