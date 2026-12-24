# Manual PyPI releases with Trusted Publishing

Releases must stay an explicit human action rather than following a push, tag, or
GitHub Release. We publish from a `workflow_dispatch` GitHub Actions workflow after
a protected `pypi` environment approval, using PyPI Trusted Publishing and a
short-lived OIDC credential instead of a long-lived API token. The version remains
an explicit value in `pyproject.toml`; the workflow neither infers it from a tag nor
creates tags or releases. This keeps an irreversible upload tied to a deliberate
release decision and a reviewed commit without introducing a package-index secret.
