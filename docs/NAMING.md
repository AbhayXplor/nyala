# Project name

**Nyala** (`nyala`) — an inference runtime for large language models on modest hardware.

## Meaning

The nyala (*Tragelaphus angasii*) is a compact, spiral-horned antelope from
southern Africa. It is quiet and agile and moves easily through dense bush that
stops larger animals. The name is short and easy to say, and it matches the
project goal: run capable models in tight memory without losing speed or quality.

Animal names are common in this field (llama.cpp, Ollama). Nyala stays in that
family but is not used by any major inference project.

## Availability check (December 2026)

Checked before repository creation:

| Candidate | Result |
|---|---|
| `kedge` | rejected: kedgeproject/kedge (Kubernetes tool), kedge.dev, crates.io crate `kedge`, kedgehq.com AI product |
| `quern` | rejected: antoniofurone/quern (another ggml LLM engine), quern.dev, PyPI `quern` |
| `windlass` | rejected: ssubbotin/windlass (MoE inference engine), WindlassAI platform, PyPI `windlass` |
| `pumice` | rejected: pumicelabs.com ("AI without the weight"), Pumice.ai, several GitHub tools |
| `skeg` | rejected: skegdb/skeg (vector database, 50+ stars), skeg.dev |
| `kittiwake` | rejected: kittiwake.email mail platform, several small companies |
| `besra` | rejected: rktchip/besra CLI project, Besra Gold |
| `steenbok` | rejected: Steenbok Pte Ltd software consultancy, small forecast model |
| `nyala` | chosen: no package on PyPI or crates.io, no GitHub org, no major software project; only small unrelated repos (largest: a terminal image viewer, 25 stars). GitHub user `nyala` has 3 public repos and is unrelated. |

Not checked: trademark registers and domain availability. Do this before any
commercial launch or public release branding.

## Changes

The code, binary, scripts, headers and environment variables use `nyala`
(`NYALA_GGML_DIR`, `NYALA_GGML_LOG`, `NYALA_LLAMA_LOG`, `NYALA_DEBUG`).
