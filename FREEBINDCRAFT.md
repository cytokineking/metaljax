# Frozen FreeBindCraft distribution

This fork owns the MetalJAX backend shipped with FreeBindCraft. Version
`0.11.9+fbc1` starts at upstream MetalJAX commit
`7546eb93aa60c6570efdca95836276d03fe70a94` and includes the reviewed static
nested-loop tracing repair and its regression tests. JAX and jaxlib are tested
and pinned to `0.11.2` by FreeBindCraft. Upstream authorship and licensing are
retained; see LICENSE, THIRD_PARTY_NOTICES and LICENSES/.

Release tag: `v0.11.9-fbc1`. Consumers pin the exact wheel URL and SHA-256,
not this repository's default branch. There are no automatic upstream merges
or upgrades. Each future upgrade needs an explicitly reviewed source commit,
a new immutable release identity, build-input provenance, numerical/compiler
tests and memory validation before the FreeBindCraft installer pin changes.
Published release assets must never be replaced with different bytes.

The release includes the prebuilt arm64 macOS wheel, checksums, the exact source
archive, XLA archive, Bazel executable, reconstructed SDK (headers plus unchanged
private MLX runtime), build recipe and provenance. Users install a prebuilt
wheel; source builds are for maintainers. The recipe replaces upstream's local
build paths but does not apply a patch: the fix is committed in this fork.

Compiled loops can use substantially more memory. Measurements and the stock
upstream troubleshooting opt-out are documented in FreeBindCraft's
APPLE_SILICON.md and installation/metaljax/README.md. Existing per-loop
recovery and memory safeguards are retained. Memory-governor refusals propagate
as errors; this release does not swap dependencies or restart jobs.
