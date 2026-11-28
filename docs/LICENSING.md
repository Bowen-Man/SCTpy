# Licensing and independent provenance

Dependency snapshot date: **2026-11-02**. Project license updated: **2026-11-29**.

## Project license

This repository uses **MIT**, selected by the maintainer on **2026-11-29**.
The dependency license observations below remain separate from the project's license:

| Project | Observed version/commit | License |
|---|---|---|
| AnnData | tag 0.13.4 / `bcdcf2cfb1d47ecba5471f4a3a89ed91439b6797` | BSD-3-Clause |
| rapids-singlecell | 0.18.1 / `acdb4b01aea38d3a4459fd25f1feca9e2f354e67` | MIT |
| CuPy | 14.2.0 / `f4f7f7e461b647743b13b37775c2121885c844c2` | MIT |
| RMM | main `006f950a634908de9688cfe1881947ad4ca62b59` | Apache-2.0 |
| ScaleSC | `a7362f5cc88b3a7d3b246e85bd2a4ad53d9bdc35` | MIT |

Compatibility here means those permissive packages may be optional dependencies; it does
not grant permission to copy their source or remove their notices. **confirmed from official
documentation** for licenses; compatibility is a standard license interpretation, not
legal advice.

## GPL isolation

`satijalab/sctransform`, `glmGamPoi` 1.22.0, the fixed
`Bowen-Man/sctransform-cpu` v0.4.0 oracle, current `Zikun-Yang/SCTransform`, and the
`saketkc/pySCTransform` license file are GPL-covered.
These packages are not runtime or build dependencies of SCTpy. Method references,
historical implementation observations, and numerical oracle outputs are recorded
separately. The MIT declaration does not establish historical source independence;
provenance remains subject to maintainer review. This release makes no strict
clean-room claim. Reference R runtimes and binaries are not shipped in the package.

The official papers are open-access CC BY 4.0 and may be used to derive mathematical
behavior with attribution. Public API manuals and implementation source may establish
observable behavior; this does not permit copying protected expression. Oracle programs
run in an external environment and may produce numeric golden outputs; every
admitted fixture/output must carry a provenance record that identifies its source counts,
license, oracle version, manifest, command contract, and generation date.

## Excluded implementation sources

Even when a repository advertises MIT, it is excluded if its own documentation describes
direct translation of GPL implementation code. In particular, `GenomicAI/truecell` is not
an implementation source. Repositories with no explicit license, such as the observed
`atarashansky/SCTransformPy` snapshot, are also unusable as sources.

## Dependency policy

The CPU install depends only on published Python packages with permissive licenses. CUDA,
CuPy, RMM, and RAPIDS packages must remain optional. The project itself contains no
compiled extension. Dependency and license snapshots are reviewed before each release.
