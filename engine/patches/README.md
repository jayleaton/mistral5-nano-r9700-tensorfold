# TensorFold HIP (`gfx1201`) Patch Series

This directory holds the `git format-patch` series applied on top of the pinned upstream
`ashhart/TensorFold` revision (`[engine.hip] rev` in `recipes/r9700-x2/recipe.toml`).

- **Base upstream pin:** `454e9fb76a06e76f90aaf66ec5c1cf4f38935535`
- **Status:** Patch export pending Track 2 HIP `gfx1201` TP2 + EXL3-INT8 + 500K `kv=nvme` + MTP3 + Pixtral integration (`ENGINE_CONTRACT.md`). Once Track 2 finalizes its series and passes `tools/pr_check.py`, `0001-*.patch..` will be exported here and symlinked into `recipes/r9700-x2/patches/`, updating `[engine.hip] tree`.
