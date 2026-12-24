# z3di

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25599965.svg)](https://doi.org/10.5281/zenodo.25599965)

Pure-Zig 0.17.1 **Foldseek 3Di Structural Alphabet, Search, Clustering & FoldMason-Style MSTA Engine**, built on [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons) (`v0.11.2`) for fast zero-copy `.pdb`, `.cif`/`.mmcif`, `.bcif`, and compressed (`.gz`/`.zst`/`.lz4`) structure I/O.

## Features

- **Exact Foldseek 3Di Encoder (`src/encoder.zig`, `src/model_params.zig`)**
  - Mirrors upstream `steineggerlab/foldseek` `lib/3di/structureto3di.cpp` & `.h`: tetrahedral missing-Cβ approximation (`d = 1.5336 Å`), virtual center Rodrigues rotations (`α = 270°`, `β = 0°`, `d = 2.0`, `PI = 3.14159265359`), nearest interior virtual-center partner selection, 10-feature `f64` conformational descriptor, exact `f32` 3-layer Dense MLP (`10→10 ReLU → 10→10 ReLU → 10→2 Linear`), and 20-centroid Voronoi codebook (`ACDEFGHIKLMNPQRSTVWY`).
  - **Clean-MIT separation**: Zero Foldseek model weights or substitution tables are bundled. Fetch them at runtime via `z3di fetch-weights` (or pass `--weights-dir <dir>` / set `Z3DI_WEIGHTS_DIR`).
  - Matches upstream `INVALID_STATE = 2` (`'D'`, coil) by default; optional `--mask-x` emits `'X'` at invalid/masked positions and `--mask-bfactor-threshold` lowercases low-pLDDT/B-factor residues.
- **Hybrid 3Di + AA Alignment & SIMD Smith-Waterman (`src/align_sw.zig`, `src/matrices.zig`)**
  - Runtime-loaded `mat3di.out` 21×21 matrix and embedded NCBI `BLOSUM62` 21×21 matrix with configurable weights (`--w-3di 2.1 --w-aa 1.4`) and affine gaps (`--gap-open 25 --gap-extend 3`).
  - Farrar striped SIMD local Smith-Waterman (`@Vector(8, i16)` → AArch64 NEON / x86_64 SSE2), exact `i32` overflow-safe scalar fallback, Gotoh traceback, and Karlin-Altschul bitscore / E-value.
  - Fuzz-tested against exact scalar `i32` SW across 120 random sequence pairs per `zig build test` run.
- **Zero-Copy `mmap` Database & Spaced k-mer Prefilter (`src/db.zig`)**
  - Single-file `.z3di` v1 binary database packing entry metadata, AA/3Di indices, `f32` Cα coordinates, names, and a CSR inverted index over spaced 3Di k-mers (`11011`, span 5, weight 4, `20^4 = 160,000` buckets).
  - Opened via `mmap` (`zbiokit_commons.io.file.mmapFile`) with zero-copy slice access.
- **Parallel Kabsch/Horn TM-Score & LoL-Align Local Log-Odds Re-Ranking (`src/tm.zig`, `src/lol.zig`, `src/search.zig`)**
  - Multi-threaded candidate prefilter, hybrid 3Di+AA SIMD SW, **parallelized shortlist Gotoh traceback**, proper-rotation Horn/Kabsch (`det(R) = +1`), Zhang-Skolnick iterative TM-score, and optional iterative TM-align DP refinement.
  - **LoL-align-style local log-odds rescoring (`--rerank lol`, `--lol-mode single|multi`)**: evaluates intra-protein Cα–Cα distance preservation within a `20 Å` neighborhood across aligned anchors (with iterative negative-anchor pruning) and emits `lol_score` and `lol_norm = lol_score / (L_Q * L_T)^0.25`. Uses a clean-room parametric Laplace-vs-background kernel (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
  - Outputs TSV (default) or JSONL (`--format jsonl`).
- **Multi-Threaded Structural Clustering (`src/cluster.zig`)**
  - Length-descending greedy representative clustering with bidirectional coverage (`min(q_cov, t_cov) >= --cov`) and TM-score (`tm_max >= --min-tm`) cutoffs.
  - Parallelizes shortlist traceback and TM-align refinement via `zbiokit_commons.thread.parallelForRange` and skips already-assigned targets inside the shortlist, yielding **6.0–6.8× speedup** with **byte-identical** cluster assignments across thread counts (`--threads 1` == `--threads 0`).
- **FoldMason-Style Progressive 3Di+AA MSTA (`src/msta.zig`, `z3di msta`)**
  - Clean-room progressive multiple protein structure alignment: multi-threaded all-vs-all pairwise 3Di+AA distance matrix → guide tree (`--tree mst` Prim single-linkage MST or `--tree upgma`) → Henikoff & Henikoff (1994) position-based sequence weighting → hybrid 3Di+AA profile-profile semi-global affine-gap Gotoh alignment (with gap-fraction-discounted penalties) → symmetric reference-free **average column LDDT-MSTA** (`{0.5, 1.0, 2.0, 4.0} Å`, `R0 = 15 Å`) → optional iterative bipartition refinement (`--refine N`).
  - Emits gapped AA FASTA (`--out-aa`), gapped 3Di FASTA (`--out-3di`), and optional superposed multi-model PDB (`--out-pdb`) or mmCIF (`--out-cif`).

## Build

Requires Zig `0.17.1`.

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

Binary output: `zig-out/bin/z3di`.

## CLI Usage

```bash
# Fetch upstream Foldseek 3Di weights/matrix once into ~/.cache/z3di/weights (or pass --weights-dir)
z3di fetch-weights

# Encode PDB/mmCIF/BinaryCIF (including .gz/.zst/.lz4) or directory to AA + 3Di FASTA
z3di encode /path/to/5l33.cif.gz --out 5l33.3di.fasta

# Optional masking modes
z3di encode model.pdb --mask-x --mask-bfactor-threshold 70.0

# Build a zero-copy mmap .z3di database
z3di index /path/to/structures --out db.z3di --threads 0

# Search query against .z3di DB (TM-score re-ranking, default)
z3di search query.cif.gz --db db.z3di --top 20 --min-tm 0.3 --threads 0 --format tsv

# Search with clean-room LoL-align local log-odds rescoring
z3di search 5l33.cif.gz --db db.z3di --rerank lol --lol-mode single --exhaustive --top 10

# Parallel structural clustering (byte-identical across --threads values)
z3di cluster db.z3di --min-tm 0.5 --cov 0.8 --threads 0 --out clusters.tsv

# FoldMason-style progressive 3Di+AA MSTA with iterative refinement & superposed ensemble
z3di msta 1mbo.cif.gz 1ash.cif.gz 1mbn.cif.gz 4hhb.cif.gz --first-chain \
  --tree mst --refine 2 \
  --out-aa globins.aa.fasta --out-3di globins.3di.fasta \
  --out-pdb globins.pdb --out-cif globins.cif
```

## Oracle Verification (`z3di encode` vs `mini3di`)

`mini3di`'s bundled `encoder_weights_3di.kerasify` is byte-for-byte identical to upstream `steineggerlab/foldseek` `data/encoder_weights_3di.kerasify`.

```bash
uv run --with mini3di --with biopython python3 scripts/verify_3di_oracle.py
```

- **Curated 14-structure set (PDB + `mmCIF.gz`, 17 chains)**: **2,829 / 2,829 (100.0000%)**, `len_mismatches=0`.
- **`zdesign` Proteina 60M `notri` *de novo* backbone** (`L=60`, poly-A): **60 / 60 (100.0000%)**.
- **Diverse 31-structure PDB mirror sweep**: **9,797 / 9,798 (99.9898%)**, `len_mismatches=0` (single difference is `10sb.cif.gz` chain `D` pos 1, `len=3`, a known `mini3di` `argmin` wrap bug; `z3di` matches upstream Foldseek C++ `INVALID_STATE = 2` `'D'`).

## Benchmarks (Apple M5 Ultra, `ReleaseFast`, macOS ARM64)

### Indexing, Search & Clustering

| Workload | Size | Time (ms) | Notes / Speedup |
| --- | --- | ---: | --- |
| `index` (1,022 `.cif.gz`) | 2,866 chains / 772,217 res | **1,013.90** | ~762k res/s |
| `search 5l33` (exhaustive, `--rerank tm`) | vs 2,866 chains | **14.39** | ~199k DB chains/s (parallel shortlist) |
| `search 5l33` (exhaustive, `--rerank lol`) | vs 2,866 chains | **14.95** | +0.56 ms overhead for LoL-align rescoring |
| `search 1mbo` (exhaustive, `--rerank tm`) | vs 2,866 chains | **20.28** | ~141k DB chains/s |
| `search 1mbo` (exhaustive, `--rerank lol`) | vs 2,866 chains | **20.77** | +0.49 ms overhead for LoL-align rescoring |
| `cluster` (`min-tm=0.5, cov=0.8`, `--threads 1`) | 300 chains → 116 clusters | **11,260.69** | Single-threaded baseline |
| `cluster` (`min-tm=0.5, cov=0.8`, `--threads 0`) | 300 chains → 116 clusters | **1,648.48** | **6.83× speedup**, byte-identical TSV |
| `cluster` (`min-tm=0.5, cov=0.8`, `--threads 1`) | 651 chains → 209 clusters | **22,241.75** | Single-threaded baseline |
| `cluster` (`min-tm=0.5, cov=0.8`, `--threads 0`) | 651 chains → 209 clusters | **3,687.21** | **6.03× speedup**, byte-identical TSV |

*(Note: an earlier README entry reported `9,855.46 ms` for single-threaded clustering on a different 246-chain subset; the table above reports controlled `--threads 1` vs `--threads 0` timings on the exact same DBs.)*

### Remote-Homolog Search: `--rerank tm` vs `--rerank lol` (2,866-chain PDB DB)

- **`5l33` (`--exhaustive --top 10`)**:
  - Top-5 identical under both modes: `5l33` (`TM=1.000`, `lol_norm=887.65`), `1oh0_B` (`aa_id=20.0%`, `TM=0.803`, `RMSD=2.49 Å`, `lol_norm=436.79`), `1oh0_A` (`TM=0.795`, `lol_norm=432.46`), `1ar0_B` (`aa_id=8.9%`, `TM=0.746`, `RMSD=2.78 Å`, `lol_norm=390.63`), `1ar0_A` (`aa_id=12.3%`, `TM=0.737`, `lol_norm=377.12`).
  - Under `--rerank tm`, high-RMSD alignments `1q40_C` (`TM=0.625`, `RMSD=10.44 Å`, `lol_norm=20.10`) and `1kn0_B` (`TM=0.327`, `RMSD=14.64 Å`, `lol_norm=-590.11`) appeared at ranks #9–10. Under `--rerank lol`, both were demoted in favor of geometrically tighter hits `1e00_A` (`RMSD=1.57 Å`, `lol_norm=77.97`) and `1qy0` (`RMSD=3.84 Å`, `lol_norm=72.91`).
- **`1mbo` → `1ash` (`--exhaustive --top 150`)**:
  - Recovers remote globin `1ash` (`aa_id=16.1%`, `s3di_id=59.1%`, `TM=0.818`, `RMSD=1.98 Å`, `lol_score=7,210.52`, `lol_norm=588.80`) at rank #31 (behind 30 closer myoglobin/hemoglobin chains) under both `--rerank tm` and `--rerank lol`.

### FoldMason-Style `z3di msta` Validation

| Family | Chains | Cols (Core) | Mean Col LDDT | Pair LDDT | Induced Pair TM | Refine | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Globins (`1mbo, 1ash, 1mbn, 4hhb`, `--first-chain`) | 4 | 161 (133) | **0.7882** | 0.7881 | **0.8311** | `0/4` | **28.43** |
| Globins (`1mbo, 1ash, 1mbn, 4hhb`, all chains) | 7 | 162 (131) | **0.7969** | 0.8012 | **0.8579** | `0/4` | **71.98** |
| Lysozymes (`1lyz, 1hen, 2lzm`, HEWL + T4) | 3 | 197 (96) | **0.7089** | 0.5933 | **0.5199** | `0/4` | **11.49** |
| Kinases (`1atp, 2cpk, 1ir3, 1fin, 1hck, 2src`) | 6 | 553 (217) | **0.7125** | 0.7398 | **0.6734** | `1/4` | **153.70** |

## Caveats & Limitations

- **Clean-room LoL-align kernel**: `src/lol.zig` implements an analytical Laplace-vs-background local log-odds approximation over Cα–Cα distances (`r <= 20 Å`) rather than trained neural weights from upstream `LoL-align`. It penalizes local geometric distortions effectively (e.g. `1kn0_B`, `RMSD=14.6 Å`), but scores are **not** calibrated probabilities or drop-in replacements for upstream LoL-align E-values.
- **MSTA scalability & LDDT sampling**: Progressive alignment uses semi-global affine-gap Gotoh DP (`O(L1·L2)` per merge). Exact all-pairs LDDT-MSTA and pairwise TM-score run for `N <= 48` / `N <= 40`; for larger MSAs, LDDT deterministically subsamples up to 16 partner chains per sequence and superposition uses chain `0` as reference.
- **E-values / `λ` calibration**: `z3di search` uses an analytical Karlin-Altschul `λ` estimate (`1 / sqrt((w_3di/λ_3di)^2 + (w_aa/λ_aa)^2)`) with `K = 0.041` rather than Foldseek's neural `evalue_nn.kerasify` estimator.
- **Short-query `tm_max` asymmetry**: `tm_max = max(tm_query, tm_target)` highlights local domain containment; inspect both `tm_query`/`tm_target` and `q_cov`/`t_cov` for short *de novo* queries.
- **Chain / residue conventions**: First model only by default; protein residues identified by `ATOM` (plus `MSE`/`SEC`/`PYL` `HETATM`) containing a `CA` atom. Disordered atoms default to highest occupancy (`--altloc best`, matching `Bio.PDB`); pass `--altloc last` to match Foldseek's `GemmiWrapper` behavior.
- **Upstream attribution & licensing**: `z3di` source code is 100% clean-room **MIT** ([`LICENSE`](LICENSE)). No Foldseek GPL-3.0 weights or substitution tables are bundled; `z3di fetch-weights` downloads them directly from upstream `steineggerlab/foldseek` at runtime. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full provenance and clean-room algorithmic references.
