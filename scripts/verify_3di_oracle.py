#!/usr/bin/env python3
"""Verify exact Foldseek 3Di encoding parity of `z3di encode` against `mini3di`
(whose weights `encoder_weights_3di.kerasify` are byte-identical to upstream
`steineggerlab/foldseek`) on real PDB and mmCIF(.gz) structures.

Usage:
    uv run --with mini3di --with biopython python3 scripts/verify_3di_oracle.py [path...]
"""

from __future__ import annotations

import gzip
import io
import os
import pathlib
import subprocess
import sys
import tempfile

import Bio.PDB
import mini3di


def default_structures() -> list[pathlib.Path]:
    paths: list[pathlib.Path] = [
        pathlib.Path.home() / ".cache/z3di/foldseek_ref/d1qd6.1.ent",
    ]
    mirror = os.environ.get("PDB_MIRROR_DIR")
    if mirror:
        base = pathlib.Path(mirror) / "structures/divided/mmCIF"
        rels = [
            "l3/5l33.cif.gz",
            "hv/1hvy.cif.gz",
            "il/1ilh.cif.gz",
            "bc/1bc8.cif.gz",
            "cr/1crn.cif.gz",
            "ub/1ubq.cif.gz",
            "ly/1lyz.cif.gz",
            "mb/1mbo.cif.gz",
            "he/1hen.cif.gz",
            "tp/1tpo.cif.gz",
            "gb/2gb1.cif.gz",
            "ak/1akz.cif.gz",
            "lz/2lzm.cif.gz",
        ]
        paths.extend(base / r for r in rels)
    return paths


def load_biopython_model0(path: pathlib.Path):
    name = path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
        inner = name[:-3]
    else:
        text = path.read_text(encoding="utf-8")
        inner = name

    handle = io.StringIO(text)
    if inner.endswith(".cif") or inner.endswith(".mmcif"):
        parser = Bio.PDB.MMCIFParser(QUIET=True)
    else:
        parser = Bio.PDB.PDBParser(QUIET=True)
    struct = parser.get_structure(path.stem, handle)
    return next(struct.get_models())


def parse_z3di_fasta(output: str) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_chain = None
    cur_type = None
    buf: list[str] = []

    def flush():
        if cur_chain is not None and cur_type == "3Di":
            seqs[cur_chain] = "".join(buf)

    for line in output.splitlines():
        if line.startswith(">"):
            flush()
            buf = []
            parts = line[1:].split()
            cur_chain = None
            cur_type = None
            for p in parts[1:]:
                if p.startswith("chain="):
                    cur_chain = p.split("=", 1)[1]
                elif p.startswith("type="):
                    cur_type = p.split("=", 1)[1]
        else:
            buf.append(line.strip())
    flush()
    return seqs


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    z3di_bin = repo_root / "zig-out/bin/z3di"
    if not z3di_bin.exists():
        print(f"Missing binary: {z3di_bin}. Build with `zig build -Doptimize=ReleaseFast`.", file=sys.stderr)
        return 2

    paths = [pathlib.Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else default_structures()
    enc = mini3di.Encoder()

    total_res = 0
    total_match = 0
    len_mismatches = 0
    checked_structures = 0

    print(f"{'Structure':<14} {'Chains':>6} {'Residues':>8} {'Exact':>8} {'Match%':>8}  Notes")
    print("-" * 72)

    for path in paths:
        if not path.exists():
            print(f"{path.name:<14} {'SKIP':>6}  (file not found)")
            continue

        proc = subprocess.run(
            [str(z3di_bin), "encode", str(path), "--altloc", "best"],
            capture_output=True,
            text=True,
            check=True,
        )
        z_seqs = parse_z3di_fasta(proc.stdout)

        model = load_biopython_model0(path)
        s_res = 0
        s_match = 0
        s_chains = 0
        notes = []

        for chain in model.get_chains():
            # Keep only protein CA residues (matching z3di protein filter: exclude water/non-AA HETATM)
            aa_residues = []
            for r in chain.get_residues():
                hetflag = r.get_id()[0].strip()
                if hetflag not in ("", "H_MSE", "H_SEC", "H_PYL"):
                    continue
                if "CA" in r:
                    aa_residues.append(r)
            if not aa_residues:
                continue

            cid = chain.id.strip() or "A"
            if cid not in z_seqs:
                notes.append(f"missing:{cid}")
                continue

            # Encode filtered residues identically to mini3di.Encoder.encode_chain(..., disordered_atom="best")
            import numpy as np

            r_cnt = len(aa_residues)
            ca = np.full((r_cnt, 3), np.nan, dtype=np.float32)
            cb = np.full((r_cnt, 3), np.nan, dtype=np.float32)
            n_arr = np.full((r_cnt, 3), np.nan, dtype=np.float32)
            c_arr = np.full((r_cnt, 3), np.nan, dtype=np.float32)
            for idx, residue in enumerate(aa_residues):
                for atom in residue.get_atoms():
                    an = atom.get_name()
                    if an == "CA":
                        ca[idx, :] = atom.coord
                    elif an == "N":
                        n_arr[idx, :] = atom.coord
                    elif an == "C":
                        c_arr[idx, :] = atom.coord
                    elif an in ("CB", "CB A"):
                        cb[idx, :] = atom.coord
            ref_states = enc.encode_atoms(ca, cb, n_arr, c_arr)
            ref_str = enc.build_sequence(ref_states)
            zig_str = z_seqs[cid]

            s_chains += 1
            if len(ref_str) != len(zig_str):
                len_mismatches += 1
                notes.append(f"len({cid}):{len(zig_str)}!={len(ref_str)}")
                n_cmp = min(len(ref_str), len(zig_str))
            else:
                n_cmp = len(ref_str)

            m = sum(1 for a, b in zip(ref_str[:n_cmp], zig_str[:n_cmp]) if a == b)
            s_res += n_cmp
            s_match += m
            if m != n_cmp:
                diffs = [(i, zig_str[i], ref_str[i]) for i in range(n_cmp) if zig_str[i] != ref_str[i]]
                notes.append(f"{cid}:{len(diffs)}diff({diffs[:3]})")

        if s_res == 0:
            continue
        checked_structures += 1
        total_res += s_res
        total_match += s_match
        pct = 100.0 * s_match / s_res
        print(f"{path.name:<14} {s_chains:>6} {s_res:>8} {s_match:>8} {pct:>7.3f}%  {', '.join(notes)}")

    print("-" * 72)
    overall = (100.0 * total_match / total_res) if total_res else 0.0
    print(f"TOTAL ({checked_structures} structures): {total_match}/{total_res} ({overall:.4f}%), len_mismatches={len_mismatches}")
    return 0 if (checked_structures >= 10 and overall >= 99.9 and len_mismatches == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
