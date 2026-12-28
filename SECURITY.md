# Security policy

## Reporting a vulnerability

Do not open a public issue for security problems. Use GitHub private
vulnerability reporting:

https://github.com/AbhayXplor/nyala/security/advisories/new

Include the affected commit or version, steps to reproduce and the impact.
Please allow time for a fix before public disclosure.

`nyala serve` has no authentication, so keep it bound to localhost
(`127.0.0.1`). Do not expose it to untrusted networks.

## Scope

Issues in Nyala's own code: secret or credential handling, unsafe parsing of
models or images, path traversal, command or argument injection, and denial of
service. Report bugs in third-party components (ggml, llama.cpp,
stable-diffusion.cpp, Ollama) to their projects as well.
