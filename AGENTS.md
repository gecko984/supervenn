## Agent skills

### Issue tracker

Issues live in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the default triage label vocabulary. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context domain documentation layout. See `docs/agents/domain.md`.

### Changelog and releases

Record every user-visible change under `## [Unreleased]` in `CHANGELOG.md`.
When preparing a release, rename that section to the new version and update `version` in
`pyproject.toml` in the same change; publishing fails without a matching heading. See
`docs/releasing.md`.
