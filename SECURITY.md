# Security Policy

## Scope

This public repository only contains sanitized source code, prompt templates, and example configuration.

It does not include:

- production credentials
- personal authentication state
- private session logs
- runtime memory snapshots
- internal benchmark outputs

## Safe Configuration

- Do not commit `~/.opencrowd/llm_config.yaml`.
- Do not commit `.env` files with real keys.
- Do not commit runtime state under `.opencrowd/`, `logs/`, `sessions/`, `state/`, `tasks/`, or `workers/`.

## Reporting

If you discover a security issue in the public code, report it privately to the repository maintainer instead of opening a public issue with exploit details.
