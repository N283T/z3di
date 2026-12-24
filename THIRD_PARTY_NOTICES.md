# Third-Party Notices & Attribution

`z3di` source code is a clean-room implementation licensed under the
**MIT License** (see [`LICENSE`](LICENSE)). No Foldseek model weights, Voronoi
centroids, or `mat3di.out` substitution matrices are bundled in this repository.

## 1. Runtime-Loaded Foldseek 3Di Parameters (Not Bundled; GPL-3.0 Upstream)

- **Upstream project**: [`steineggerlab/foldseek`](https://github.com/steineggerlab/foldseek) (GPL-3.0)
- **Paper**: van Kempen, M., Kim, S. S., Tumescheit, C., Mirdita, M., Lee, J., Gilchrist, C. L. M., Söding, J., & Steinegger, M. (2024). *Fast and accurate protein structure search with Foldseek*. Nature Biotechnology, 42, 243–246.
- **Fetched at runtime by `z3di fetch-weights`** (into `$Z3DI_WEIGHTS_DIR` or `~/.cache/z3di/weights`, or supplied via `--weights-dir`):
  - `data/encoder_weights_3di.kerasify` — 3-layer Dense MLP (`10→10→10→2`) weights
  - `data/mat3di.out` — 21×21 3Di substitution matrix, background frequencies, and `λ`
  - `lib/3di/structureto3di.h` (or a plain 20-line `centroids.txt`) — 20-centroid Voronoi codebook
- **Licensing note**: Those externally fetched parameter files remain subject to upstream `steineggerlab/foldseek` GPL-3.0 terms. `z3di` itself ships only the clean-room MIT parser/runtime (`src/model_params.zig`) and synthetic test fixtures for offline unit tests.

## 2. Clean-Room Algorithmic Inspirations (Zero Upstream Code Copied)

All Zig code in `src/` is a clean-room implementation. No source code was copied
from GPL-licensed repositories (`foldmason`, `foldseek`, `LoL-align`, etc.).

- **FoldMason (`src/msta.zig`, `z3di msta`)**: Gilchrist, C. L. M., Mirdita, M., & Steinegger, M. (2024/2025). *Multiple protein structure alignment at scale with FoldMason*. *bioRxiv* / *Science*.
- **LoL-align (`src/lol.zig`, `z3di search --rerank lol`)**: Reifenrath, L., Söding, J., Steinegger, M., et al. (2025/2026). Clean-room analytical parametric Laplace-vs-background local log-odds kernel (`r <= 20 Å`); no neural weights or code copied.
- **TM-score / TM-align (`src/tm.zig`)**: Zhang & Skolnick (2004, *Proteins*; 2005, *NAR*).
- **BLOSUM62 (`src/matrices.zig`)**: Henikoff & Henikoff (1992), *PNAS* 89(22):10915–10919. Standard NCBI BLOSUM62 matrix values (`λ = 0.267`, `K = 0.041`).
- **Position-Based Sequence Weighting (`src/msta.zig`)**: Henikoff & Henikoff (1994), *J. Mol. Biol.* 243(4):574–578.
- **Striped SIMD Smith-Waterman (`src/align_sw.zig`)**: Farrar (2007), *Bioinformatics* 23(2):156–161.
- **Proper-Rotation Superposition (`zbiokit_commons.geom.kabsch`)**: Horn (1987), *JOSA A* 4(4):629–642.

## 3. Direct Dependencies

- [`N283T/zbiokit-commons`](https://github.com/N283T/zbiokit-commons) (`v0.11.2`, MIT) — structure I/O (`.pdb`, `.cif`, `.bcif`, `.gz`/`.zst`/`.lz4`), geometry/Kabsch, `mmap`, and thread pool primitives (`parallelForRange`).
