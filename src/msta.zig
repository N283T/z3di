//! Clean-room FoldMason-style progressive 3Di+AA Multiple Protein Structure Alignment (`z3di msta`).
//!
//! Inspired by FoldMason (Gilchrist, Mirdita, Steinegger, *Science* / *bioRxiv* 2024–2025).
//! **Clean-room note**: Zero code is copied from GPL-licensed `steineggerlab/foldmason`.
//!
//! Pipeline:
//!   1. All-vs-all pairwise hybrid 3Di+AA SIMD Smith-Waterman similarities (multi-threaded)
//!      converted to symmetric distances `D_ij = 1 - clamp(S_ij / min(S_ii, S_jj), 0, 1)`.
//!   2. Guide tree construction: Prim single-linkage minimum spanning tree (`mst`, default)
//!      or agglomerative `upgma`.
//!   3. Progressive hybrid 3Di+AA profile-profile semi-global affine-gap Gotoh alignment
//!      with Henikoff & Henikoff (1994) position-based sequence weighting and gap-fraction
//!      discounted gap penalties.
//!   4. Reference-free symmetric average column LDDT-MSTA scoring over `{0.5, 1.0, 2.0, 4.0} Å`
//!      within inclusion radius `R0 = 15.0 Å`.
//!   5. Optional iterative bipartition refinement (`--refine N`): split the MSTA into two
//!      sub-MSAs, strip all-gap columns, re-align profiles, and accept strictly if average
//!      column LDDT increases.
//!   6. Outputs: gapped AA FASTA, gapped 3Di FASTA, and optional superposed multi-model
//!      PDB or mmCIF (Horn/Kabsch proper-rotation superposition onto the highest-TM medoid).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const geom = commons.geom;
const matrices = @import("matrices.zig");
const align_sw = @import("align_sw.zig");
const tm_mod = @import("tm.zig");

pub const no_res: i32 = -1;

pub const GuideTreeMethod = enum {
    mst,
    upgma,
};

pub const MstaOptions = struct {
    mat3di: *const [21][21]i8,
    mat3di_lambda: f64 = 0.351568,
    w_3di: f32 = 2.1,
    w_aa: f32 = 1.4,
    gap_open: f32 = 18.0,
    gap_extend: f32 = 2.5,
    tree: GuideTreeMethod = .mst,
    refine_iters: usize = 2,
    threads: usize = 0,
};

/// Input chain record ready for MSTA (caller owns underlying slices).
pub const MstaInput = struct {
    name: []const u8,
    aa: []const u8, // ASCII upper letters
    aa_idx: []const u8, // 0..20
    s3di: []const u8, // ASCII upper letters
    s3di_idx: []const u8, // 0..20
    ca: []const geom.Vec3,
    n_atom: []const geom.Vec3 = &.{},
    c_atom: []const geom.Vec3 = &.{},
    cb_atom: []const geom.Vec3 = &.{},
    res_seq: []const i32 = &.{},
    bfactor: []const f32 = &.{},
};

pub const MstaStats = struct {
    num_seqs: usize,
    aln_cols: usize,
    mean_col_lddt: f64,
    mean_pair_lddt: f64,
    mean_pair_tm: f64,
    core_cols: usize,
    ref_idx: usize,
    refine_accepted: usize,
};

pub const MstaResult = struct {
    num_seqs: usize,
    aln_cols: usize,
    /// Row-major `num_seqs * aln_cols` residue indices (`0..len-1` or `no_res = -1` for gap).
    grid: []i32,
    /// Per-column symmetric LDDT-MSTA score (`0..1`, length `aln_cols`).
    col_lddt: []f64,
    /// Per-sequence rigid transform superposing chain `i` onto `ref_idx`.
    transforms: []geom.RigidTransform,
    stats: MstaStats,

    pub fn deinit(self: *MstaResult, allocator: Allocator) void {
        allocator.free(self.grid);
        allocator.free(self.col_lddt);
        allocator.free(self.transforms);
        self.* = undefined;
    }

    pub inline fn cell(self: *const MstaResult, seq_i: usize, col: usize) i32 {
        return self.grid[seq_i * self.aln_cols + col];
    }
};

const MergeStep = struct {
    a: usize,
    b: usize,
    dist: f64,
};

const Profile = struct {
    members: []usize, // sequence indices in original `inputs`
    n_cols: usize,
    /// Row-major `members.len * n_cols` residue indices (`>= 0` or `no_res`).
    grid: []i32,
    /// Henikoff weights (sum = 1.0, length `members.len`).
    weights: []f64,
    /// Weighted AA frequencies per column (`n_cols * 21`).
    aa_freq: []f32,
    /// Weighted 3Di frequencies per column (`n_cols * 21`).
    s3di_freq: []f32,
    /// Weighted gap fraction per column (`n_cols`).
    gap_frac: []f32,

    fn deinit(self: *Profile, allocator: Allocator) void {
        allocator.free(self.members);
        allocator.free(self.grid);
        allocator.free(self.weights);
        allocator.free(self.aa_freq);
        allocator.free(self.s3di_freq);
        allocator.free(self.gap_frac);
        self.* = undefined;
    }
};

/// Build a single-sequence profile from input `seq_idx`.
fn makeSingleProfile(allocator: Allocator, inputs: []const MstaInput, seq_idx: usize) !Profile {
    const inp = inputs[seq_idx];
    const len = inp.aa_idx.len;
    const members = try allocator.alloc(usize, 1);
    errdefer allocator.free(members);
    members[0] = seq_idx;

    const grid = try allocator.alloc(i32, len);
    errdefer allocator.free(grid);
    for (0..len) |c| grid[c] = @intCast(c);

    const weights = try allocator.alloc(f64, 1);
    errdefer allocator.free(weights);
    weights[0] = 1.0;

    const aa_freq = try allocator.alloc(f32, len * 21);
    errdefer allocator.free(aa_freq);
    @memset(aa_freq, 0.0);

    const s3di_freq = try allocator.alloc(f32, len * 21);
    errdefer allocator.free(s3di_freq);
    @memset(s3di_freq, 0.0);

    const gap_frac = try allocator.alloc(f32, len);
    errdefer allocator.free(gap_frac);
    @memset(gap_frac, 0.0);

    for (0..len) |c| {
        const a = @min(inp.aa_idx[c], 20);
        const s = @min(inp.s3di_idx[c], 20);
        aa_freq[c * 21 + a] = 1.0;
        s3di_freq[c * 21 + s] = 1.0;
    }

    return .{
        .members = members,
        .n_cols = len,
        .grid = grid,
        .weights = weights,
        .aa_freq = aa_freq,
        .s3di_freq = s3di_freq,
        .gap_frac = gap_frac,
    };
}

/// Compute Henikoff & Henikoff (1994) position-based sequence weights and column
/// AA/3Di frequency profiles from `(members, grid, n_cols)`.
fn buildProfileFromGrid(
    allocator: Allocator,
    inputs: []const MstaInput,
    members: []usize,
    n_cols: usize,
    grid: []i32,
) !Profile {
    const m = members.len;
    const weights = try allocator.alloc(f64, m);
    errdefer allocator.free(weights);

    if (m <= 2 or n_cols == 0) {
        const u = if (m > 0) 1.0 / @as(f64, @floatFromInt(m)) else 1.0;
        @memset(weights, u);
    } else {
        @memset(weights, 0.0);
        var aa_counts: [21]u32 = undefined;
        var s3_counts: [21]u32 = undefined;
        for (0..n_cols) |c| {
            @memset(&aa_counts, 0);
            @memset(&s3_counts, 0);
            var n_non_gap: usize = 0;
            for (0..m) |r| {
                const ri = grid[r * n_cols + c];
                if (ri == no_res) continue;
                const ui: usize = @intCast(ri);
                aa_counts[@min(inputs[members[r]].aa_idx[ui], 20)] += 1;
                s3_counts[@min(inputs[members[r]].s3di_idx[ui], 20)] += 1;
                n_non_gap += 1;
            }
            if (n_non_gap <= 1) continue;
            var k_aa: u32 = 0;
            var k_s3: u32 = 0;
            for (0..21) |a| {
                if (aa_counts[a] > 0) k_aa += 1;
                if (s3_counts[a] > 0) k_s3 += 1;
            }
            for (0..m) |r| {
                const ri = grid[r * n_cols + c];
                if (ri == no_res) continue;
                const ui: usize = @intCast(ri);
                const ca = aa_counts[@min(inputs[members[r]].aa_idx[ui], 20)];
                const cs = s3_counts[@min(inputs[members[r]].s3di_idx[ui], 20)];
                if (k_aa > 0 and ca > 0) {
                    weights[r] += 0.5 / @as(f64, @floatFromInt(k_aa * ca));
                }
                if (k_s3 > 0 and cs > 0) {
                    weights[r] += 0.5 / @as(f64, @floatFromInt(k_s3 * cs));
                }
            }
        }
        var w_sum: f64 = 0.0;
        for (weights) |w| w_sum += w;
        if (w_sum > 0.0) {
            for (weights) |*w| w.* /= w_sum;
        } else {
            @memset(weights, 1.0 / @as(f64, @floatFromInt(m)));
        }
    }

    const aa_freq = try allocator.alloc(f32, n_cols * 21);
    errdefer allocator.free(aa_freq);
    @memset(aa_freq, 0.0);

    const s3di_freq = try allocator.alloc(f32, n_cols * 21);
    errdefer allocator.free(s3di_freq);
    @memset(s3di_freq, 0.0);

    const gap_frac = try allocator.alloc(f32, n_cols);
    errdefer allocator.free(gap_frac);

    for (0..n_cols) |c| {
        var res_w: f64 = 0.0;
        var gap_w: f64 = 0.0;
        const base = c * 21;
        for (0..m) |r| {
            const ri = grid[r * n_cols + c];
            const w = weights[r];
            if (ri == no_res) {
                gap_w += w;
                continue;
            }
            const ui: usize = @intCast(ri);
            const a = @min(inputs[members[r]].aa_idx[ui], 20);
            const s = @min(inputs[members[r]].s3di_idx[ui], 20);
            aa_freq[base + a] += @floatCast(w);
            s3di_freq[base + s] += @floatCast(w);
            res_w += w;
        }
        if (res_w > 0.0) {
            const inv: f32 = @floatCast(1.0 / res_w);
            for (0..21) |k| {
                aa_freq[base + k] *= inv;
                s3di_freq[base + k] *= inv;
            }
        }
        const tot = res_w + gap_w;
        gap_frac[c] = if (tot > 0.0) @floatCast(gap_w / tot) else 1.0;
    }

    return .{
        .members = members,
        .n_cols = n_cols,
        .grid = grid,
        .weights = weights,
        .aa_freq = aa_freq,
        .s3di_freq = s3di_freq,
        .gap_frac = gap_frac,
    };
}

/// Precompute expected 21-dim substitution row `M * f` for a profile column.
inline fn precomputeSubRows(
    mat3di: *const [21][21]i8,
    freq_aa: []const f32,
    freq_3di: []const f32,
    w_aa: f32,
    w_3di: f32,
    out_aa: *[21]f32,
    out_3di: *[21]f32,
) void {
    for (0..21) |a| {
        var sa: f32 = 0.0;
        var s3: f32 = 0.0;
        for (0..21) |b| {
            const fa = freq_aa[b];
            const f3 = freq_3di[b];
            if (fa != 0.0) sa += fa * @as(f32, @floatFromInt(matrices.blosum62[a][b]));
            if (f3 != 0.0) s3 += f3 * @as(f32, @floatFromInt(mat3di[a][b]));
        }
        out_aa[a] = sa * w_aa;
        out_3di[a] = s3 * w_3di;
    }
}

/// Align two weighted 3Di+AA profiles using semi-global affine-gap Gotoh DP
/// (free terminal overhangs, gap-fraction-discounted internal gap penalties)
/// and return the merged `Profile`.
fn alignProfiles(
    allocator: Allocator,
    inputs: []const MstaInput,
    p1: *const Profile,
    p2: *const Profile,
    opts: MstaOptions,
) !Profile {
    const m = p1.n_cols;
    const n = p2.n_cols;

    if (m == 0) {
        const members = try allocator.alloc(usize, p1.members.len + p2.members.len);
        errdefer allocator.free(members);
        @memcpy(members[0..p1.members.len], p1.members);
        @memcpy(members[p1.members.len..], p2.members);
        const grid = try allocator.alloc(i32, members.len * n);
        errdefer allocator.free(grid);
        @memset(grid[0 .. p1.members.len * n], no_res);
        @memcpy(grid[p1.members.len * n ..], p2.grid);
        return buildProfileFromGrid(allocator, inputs, members, n, grid);
    }
    if (n == 0) {
        const members = try allocator.alloc(usize, p1.members.len + p2.members.len);
        errdefer allocator.free(members);
        @memcpy(members[0..p1.members.len], p1.members);
        @memcpy(members[p1.members.len..], p2.members);
        const grid = try allocator.alloc(i32, members.len * m);
        errdefer allocator.free(grid);
        @memcpy(grid[0 .. p1.members.len * m], p1.grid);
        @memset(grid[p1.members.len * m ..], no_res);
        return buildProfileFromGrid(allocator, inputs, members, m, grid);
    }

    // Precompute `p1` expected substitution vectors (`m * 21` for AA and 3Di).
    const p1_exp_aa = try allocator.alloc([21]f32, m);
    defer allocator.free(p1_exp_aa);
    const p1_exp_3di = try allocator.alloc([21]f32, m);
    defer allocator.free(p1_exp_3di);
    for (0..m) |i| {
        precomputeSubRows(
            opts.mat3di,
            p1.aa_freq[i * 21 ..][0..21],
            p1.s3di_freq[i * 21 ..][0..21],
            opts.w_aa,
            opts.w_3di,
            &p1_exp_aa[i],
            &p1_exp_3di[i],
        );
    }

    // Column-local discounted gap penalties (lower penalty inside already gapped loop columns).
    const go_p1 = try allocator.alloc(f32, m);
    defer allocator.free(go_p1);
    const ge_p1 = try allocator.alloc(f32, m);
    defer allocator.free(ge_p1);
    for (0..m) |i| {
        const disc = @max(@as(f32, 0.25), 1.0 - 0.75 * p1.gap_frac[i]);
        go_p1[i] = opts.gap_open * disc;
        ge_p1[i] = opts.gap_extend * disc;
    }

    const go_p2 = try allocator.alloc(f32, n);
    defer allocator.free(go_p2);
    const ge_p2 = try allocator.alloc(f32, n);
    defer allocator.free(ge_p2);
    for (0..n) |j| {
        const disc = @max(@as(f32, 0.25), 1.0 - 0.75 * p2.gap_frac[j]);
        go_p2[j] = opts.gap_open * disc;
        ge_p2[j] = opts.gap_extend * disc;
    }

    const stride = m + 1;
    const h_prev = try allocator.alloc(f32, stride);
    defer allocator.free(h_prev);
    const h_curr = try allocator.alloc(f32, stride);
    defer allocator.free(h_curr);
    const e_row = try allocator.alloc(f32, stride);
    defer allocator.free(e_row);

    // Packed traceback byte:
    //   bits 0..1: H source (1=diag, 2=E/gap in p1(adv j), 3=F/gap in p2(adv i))
    //   bit 2: E extended (1) vs opened from H (0)
    //   bit 3: F extended (1) vs opened from H (0)
    const bt = try allocator.alloc(u8, (n + 1) * stride);
    defer allocator.free(bt);

    const neg_inf: f32 = -1e30;
    // Semi-global: free leading gaps in both profiles.
    @memset(h_prev, 0.0);
    @memset(e_row, neg_inf);
    bt[0] = 0;
    for (1..m + 1) |i| bt[i] = 3 | 0b1000;

    var best_end_score: f32 = neg_inf;
    var best_i: usize = m;
    var best_j: usize = n;

    for (1..n + 1) |j| {
        const f2a = p2.aa_freq[(j - 1) * 21 ..][0..21];
        const f23 = p2.s3di_freq[(j - 1) * 21 ..][0..21];
        const go2 = go_p2[j - 1];
        const ge2 = ge_p2[j - 1];
        const row = j * stride;

        h_curr[0] = 0.0;
        bt[row] = 2 | 0b0100;
        var f_val: f32 = neg_inf;

        for (1..m + 1) |i| {
            // Expected hybrid 3Di+AA score for aligning column (i-1) of p1 with (j-1) of p2.
            const ea = &p1_exp_aa[i - 1];
            const e3 = &p1_exp_3di[i - 1];
            var sub: f32 = 0.0;
            for (0..21) |k| {
                sub += ea[k] * f2a[k] + e3[k] * f23[k];
            }

            // E state: gap in p1 (advance j, keep i).
            const h_open_e = h_prev[i] - go_p1[i - 1];
            const e_ext = e_row[i] - ge_p1[i - 1];
            var e_val: f32 = undefined;
            var tb: u8 = 0;
            if (e_ext >= h_open_e) {
                e_val = e_ext;
                tb |= 0b0100;
            } else {
                e_val = h_open_e;
            }
            e_row[i] = e_val;

            // F state: gap in p2 (advance i, keep j).
            const h_open_f = h_curr[i - 1] - go2;
            const f_ext = f_val - ge2;
            if (f_ext >= h_open_f) {
                f_val = f_ext;
                tb |= 0b1000;
            } else {
                f_val = h_open_f;
            }

            const diag = h_prev[i - 1] + sub;
            var h: f32 = diag;
            var src: u8 = 1;
            if (e_val > h) {
                h = e_val;
                src = 2;
            }
            if (f_val > h) {
                h = f_val;
                src = 3;
            }
            h_curr[i] = h;
            bt[row + i] = tb | src;
        }

        // Semi-global free trailing gap in p1 (check last row i == m).
        if (h_curr[m] > best_end_score) {
            best_end_score = h_curr[m];
            best_i = m;
            best_j = j;
        }
        @memcpy(h_prev, h_curr);
    }

    // Semi-global free trailing gap in p2 (check last column j == n).
    for (1..m + 1) |i| {
        if (h_prev[i] > best_end_score) {
            best_end_score = h_prev[i];
            best_i = i;
            best_j = n;
        }
    }

    // Collect merged column pairs (c1, c2) in reverse order (`no_res` = gap column).
    const ColPair = struct { c1: i32, c2: i32 };
    var rev: std.ArrayList(ColPair) = .empty;
    defer rev.deinit(allocator);

    // Trailing unaligned overhang.
    var ti = m;
    while (ti > best_i) {
        ti -= 1;
        try rev.append(allocator, .{ .c1 = @intCast(ti), .c2 = no_res });
    }
    var tj = n;
    while (tj > best_j) {
        tj -= 1;
        try rev.append(allocator, .{ .c1 = no_res, .c2 = @intCast(tj) });
    }

    const State = enum { h, e, f };
    var st: State = .h;
    var i = best_i;
    var j = best_j;
    while (i > 0 and j > 0) {
        const b = bt[j * stride + i];
        switch (st) {
            .h => {
                const src = b & 0b0011;
                if (src == 1) {
                    try rev.append(allocator, .{ .c1 = @intCast(i - 1), .c2 = @intCast(j - 1) });
                    i -= 1;
                    j -= 1;
                } else if (src == 2) {
                    st = .e;
                } else if (src == 3) {
                    st = .f;
                } else break;
            },
            .e => {
                try rev.append(allocator, .{ .c1 = no_res, .c2 = @intCast(j - 1) });
                const from_ext = (b & 0b0100) != 0;
                j -= 1;
                if (!from_ext) st = .h;
            },
            .f => {
                try rev.append(allocator, .{ .c1 = @intCast(i - 1), .c2 = no_res });
                const from_ext = (b & 0b1000) != 0;
                i -= 1;
                if (!from_ext) st = .h;
            },
        }
    }

    // Leading unaligned overhang.
    while (i > 0) {
        i -= 1;
        try rev.append(allocator, .{ .c1 = @intCast(i), .c2 = no_res });
    }
    while (j > 0) {
        j -= 1;
        try rev.append(allocator, .{ .c1 = no_res, .c2 = @intCast(j) });
    }

    std.mem.reverse(ColPair, rev.items);
    const new_cols = rev.items.len;
    const total_members = p1.members.len + p2.members.len;

    const members = try allocator.alloc(usize, total_members);
    errdefer allocator.free(members);
    @memcpy(members[0..p1.members.len], p1.members);
    @memcpy(members[p1.members.len..], p2.members);

    const grid = try allocator.alloc(i32, total_members * new_cols);
    errdefer allocator.free(grid);
    for (0..new_cols) |nc| {
        const cp = rev.items[nc];
        for (0..p1.members.len) |r| {
            grid[r * new_cols + nc] = if (cp.c1 >= 0) p1.grid[r * m + @as(usize, @intCast(cp.c1))] else no_res;
        }
        for (0..p2.members.len) |r| {
            grid[(p1.members.len + r) * new_cols + nc] = if (cp.c2 >= 0) p2.grid[r * n + @as(usize, @intCast(cp.c2))] else no_res;
        }
    }

    return buildProfileFromGrid(allocator, inputs, members, new_cols, grid);
}

/// Compute symmetric all-vs-all pairwise 3Di+AA distance matrix (multi-threaded).
fn computeDistanceMatrix(
    allocator: Allocator,
    inputs: []const MstaInput,
    opts: MstaOptions,
) ![]f64 {
    const n = inputs.len;
    const dist = try allocator.alloc(f64, n * n);
    errdefer allocator.free(dist);
    @memset(dist, 0.0);

    const scoring = align_sw.ScoringParams.init(opts.mat3di, opts.mat3di_lambda, opts.w_3di, opts.w_aa, 25, 3);
    const self_scores = try allocator.alloc(f64, n);
    defer allocator.free(self_scores);
    for (0..n) |i| {
        var s: f64 = 0.0;
        const inp = inputs[i];
        for (0..inp.aa_idx.len) |k| {
            s += @floatFromInt(scoring.pairScore(inp.aa_idx[k], inp.s3di_idx[k], inp.aa_idx[k], inp.s3di_idx[k]));
        }
        self_scores[i] = @max(s, 1.0);
    }

    const Ctx = struct {
        inputs: []const MstaInput,
        scoring: align_sw.ScoringParams,
        self_scores: []const f64,
        dist: []f64,
        n: usize,
        max_sub: i32,
    };

    var max_sub: i32 = 0;
    for (0..21) |a| {
        for (0..21) |b| {
            const s: i32 = scoring.saa[a][b] + scoring.s3di[a][b];
            if (s > max_sub) max_sub = s;
        }
    }

    const ctx = Ctx{
        .inputs = inputs,
        .scoring = scoring,
        .self_scores = self_scores,
        .dist = dist,
        .n = n,
        .max_sub = max_sub,
    };

    const row_fn = struct {
        fn run(c: *const Ctx, start: usize, end: usize) void {
            const gpa = std.heap.page_allocator;
            for (start..end) |i| {
                const qi = c.inputs[i];
                const q_safe = (@as(u64, qi.aa_idx.len) * @as(u64, @intCast(@max(c.max_sub, 1)))) < 28000;
                var prof = align_sw.QueryProfile.init(gpa, qi.aa_idx, qi.s3di_idx, c.scoring) catch continue;
                defer prof.deinit(gpa);
                var scratch = align_sw.SwScratch.init(gpa, prof.seg_len) catch continue;
                defer scratch.deinit(gpa);

                for (i + 1..c.n) |j| {
                    const tj = c.inputs[j];
                    const raw: i32 = if (q_safe and tj.aa_idx.len < 500)
                        align_sw.scoreSimd(&prof, &scratch, tj.aa_idx, tj.s3di_idx)
                    else
                        align_sw.scoreScalar(qi.aa_idx, qi.s3di_idx, tj.aa_idx, tj.s3di_idx, c.scoring, gpa) catch 0;
                    const norm = @min(c.self_scores[i], c.self_scores[j]);
                    const sim = std.math.clamp(@as(f64, @floatFromInt(raw)) / norm, 0.0, 1.0);
                    const d = 1.0 - sim;
                    c.dist[i * c.n + j] = d;
                    c.dist[j * c.n + i] = d;
                }
            }
        }
    }.run;

    try commons.thread.parallelForRange(allocator, n, .{
        .n_threads = opts.threads,
        .min_items_per_thread = 1,
    }, &ctx, row_fn);

    return dist;
}

/// Build `N - 1` merge steps using either single-linkage Prim MST (FoldMason style)
/// or UPGMA average linkage over the symmetric distance matrix `dist`.
fn buildGuideTree(
    allocator: Allocator,
    n: usize,
    dist: []const f64,
    method: GuideTreeMethod,
) ![]MergeStep {
    if (n <= 1) return try allocator.alloc(MergeStep, 0);
    const steps = try allocator.alloc(MergeStep, n - 1);
    errdefer allocator.free(steps);

    switch (method) {
        .mst => {
            // Prim MST ordered by increasing edge weight (single-linkage Kruskal-equivalent merge order).
            // Collect all MST edges, then sort ascending by distance and union cluster roots.
            const in_mst = try allocator.alloc(bool, n);
            defer allocator.free(in_mst);
            @memset(in_mst, false);
            const best_d = try allocator.alloc(f64, n);
            defer allocator.free(best_d);
            const parent = try allocator.alloc(usize, n);
            defer allocator.free(parent);
            @memset(best_d, std.math.inf(f64));
            @memset(parent, 0);

            const Edge = struct { u: usize, v: usize, d: f64 };
            var edges = try allocator.alloc(Edge, n - 1);
            defer allocator.free(edges);
            var n_edges: usize = 0;

            in_mst[0] = true;
            for (1..n) |j| {
                best_d[j] = dist[j];
                parent[j] = 0;
            }
            for (1..n) |_| {
                var pick: usize = 0;
                var min_d: f64 = std.math.inf(f64);
                for (0..n) |j| {
                    if (!in_mst[j] and best_d[j] < min_d) {
                        min_d = best_d[j];
                        pick = j;
                    }
                }
                in_mst[pick] = true;
                edges[n_edges] = .{ .u = parent[pick], .v = pick, .d = min_d };
                n_edges += 1;
                for (0..n) |j| {
                    if (!in_mst[j]) {
                        const dj = dist[pick * n + j];
                        if (dj < best_d[j]) {
                            best_d[j] = dj;
                            parent[j] = pick;
                        }
                    }
                }
            }

            std.mem.sort(Edge, edges[0..n_edges], {}, struct {
                fn lessThan(_: void, a: Edge, b: Edge) bool {
                    if (a.d != b.d) return a.d < b.d;
                    if (a.u != b.u) return a.u < b.u;
                    return a.v < b.v;
                }
            }.lessThan);

            const rep = try allocator.alloc(usize, n);
            defer allocator.free(rep);
            for (0..n) |i| rep[i] = i;

            for (edges[0..n_edges], 0..) |e, s| {
                var ru = rep[e.u];
                while (rep[ru] != ru) ru = rep[ru];
                var rv = rep[e.v];
                while (rep[rv] != rv) rv = rep[rv];
                steps[s] = .{ .a = ru, .b = rv, .dist = e.d };
                // Attach rv under ru.
                rep[rv] = ru;
            }
        },
        .upgma => {
            const active = try allocator.alloc(bool, n);
            defer allocator.free(active);
            @memset(active, true);
            const sizes = try allocator.alloc(f64, n);
            defer allocator.free(sizes);
            @memset(sizes, 1.0);
            const dmat = try allocator.alloc(f64, n * n);
            defer allocator.free(dmat);
            @memcpy(dmat, dist);

            for (0..n - 1) |s| {
                var bi: usize = 0;
                var bj: usize = 1;
                var min_d: f64 = std.math.inf(f64);
                for (0..n) |i| {
                    if (!active[i]) continue;
                    for (i + 1..n) |j| {
                        if (!active[j]) continue;
                        const d = dmat[i * n + j];
                        if (d < min_d) {
                            min_d = d;
                            bi = i;
                            bj = j;
                        }
                    }
                }
                steps[s] = .{ .a = bi, .b = bj, .dist = min_d };
                const sa = sizes[bi];
                const sb = sizes[bj];
                const sab = sa + sb;
                for (0..n) |k| {
                    if (!active[k] or k == bi or k == bj) continue;
                    const nd = (sa * dmat[bi * n + k] + sb * dmat[bj * n + k]) / sab;
                    dmat[bi * n + k] = nd;
                    dmat[k * n + bi] = nd;
                }
                sizes[bi] = sab;
                active[bj] = false;
            }
        },
    }
    return steps;
}

/// Compute symmetric reference-free FoldMason-style LDDT-MSTA per column over
/// distance thresholds `{0.5, 1.0, 2.0, 4.0} Å` and inclusion radius `R0 = 15.0 Å`.
///
/// Exact over all pairs when `num_seqs <= 48`; for larger MSAs uses deterministic
/// subsampling of up to 48 sequence pairs per column? Actually up to `24` sampled
/// partner pairs per sequence to keep runtime bounded while documenting the approximation.
pub fn computeMstaLddt(
    allocator: Allocator,
    inputs: []const MstaInput,
    num_seqs: usize,
    n_cols: usize,
    grid: []const i32,
) !struct { col_lddt: []f64, mean_col_lddt: f64, mean_pair_lddt: f64, core_cols: usize } {
    const col_lddt = try allocator.alloc(f64, n_cols);
    errdefer allocator.free(col_lddt);
    @memset(col_lddt, 0.0);

    if (num_seqs < 2 or n_cols < 2) {
        return .{ .col_lddt = col_lddt, .mean_col_lddt = 0.0, .mean_pair_lddt = 0.0, .core_cols = 0 };
    }

    const r0_sq: f64 = 15.0 * 15.0;
    const col_hits = try allocator.alloc(f64, n_cols);
    defer allocator.free(col_hits);
    const col_tot = try allocator.alloc(f64, n_cols);
    defer allocator.free(col_tot);
    @memset(col_hits, 0.0);
    @memset(col_tot, 0.0);

    // Pre-collect non-gap column indices for each sequence to skip empty cells fast.
    var pair_lddt_sum: f64 = 0.0;
    var pair_count: usize = 0;

    // Pair sampling if N > 48 to avoid O(N^2 L^2) blowup on huge MSAs.
    const max_partners: usize = if (num_seqs <= 48) num_seqs else 16;
    var prng = std.Random.DefaultPrng.init(0xF01D_1DD7);
    const rand = prng.random();

    const shared_cols = try allocator.alloc(usize, n_cols);
    defer allocator.free(shared_cols);

    for (0..num_seqs) |s| {
        const ca_s = inputs[s].ca;
        const n_partners = @min(num_seqs - 1 - s, max_partners);
        if (n_partners == 0) continue;

        for (0..n_partners) |p_idx| {
            const t = if (num_seqs <= 48)
                s + 1 + p_idx
            else
                s + 1 + rand.uintLessThan(usize, num_seqs - 1 - s);
            const ca_t = inputs[t].ca;

            var n_shared: usize = 0;
            for (0..n_cols) |c| {
                if (grid[s * n_cols + c] != no_res and grid[t * n_cols + c] != no_res) {
                    shared_cols[n_shared] = c;
                    n_shared += 1;
                }
            }
            if (n_shared < 2) continue;

            var p_hits: f64 = 0.0;
            var p_tot: f64 = 0.0;

            for (0..n_shared) |a| {
                const ca_col = shared_cols[a];
                const is: usize = @intCast(grid[s * n_cols + ca_col]);
                const it: usize = @intCast(grid[t * n_cols + ca_col]);
                const ps = ca_s[is];
                const pt = ca_t[it];

                for (a + 1..n_shared) |b| {
                    const cb_col = shared_cols[b];
                    const js: usize = @intCast(grid[s * n_cols + cb_col]);
                    const jt: usize = @intCast(grid[t * n_cols + cb_col]);
                    const ds_sq = ps.distSq(ca_s[js]);
                    const dt_sq = pt.distSq(ca_t[jt]);
                    const in_s = ds_sq <= r0_sq;
                    const in_t = dt_sq <= r0_sq;
                    if (!in_s and !in_t) continue;

                    const diff = @abs(@sqrt(ds_sq) - @sqrt(dt_sq));
                    var ok: f64 = 0.0;
                    if (diff < 0.5) ok += 0.25;
                    if (diff < 1.0) ok += 0.25;
                    if (diff < 2.0) ok += 0.25;
                    if (diff < 4.0) ok += 0.25;

                    // Symmetric contribution: count for each direction where d_ref <= 15 Å.
                    const w: f64 = (if (in_s) @as(f64, 1.0) else 0.0) + (if (in_t) @as(f64, 1.0) else 0.0);
                    const wh = w * ok;
                    col_hits[ca_col] += wh;
                    col_tot[ca_col] += w;
                    col_hits[cb_col] += wh;
                    col_tot[cb_col] += w;
                    p_hits += wh;
                    p_tot += w;
                }
            }
            if (p_tot > 0.0) {
                pair_lddt_sum += p_hits / p_tot;
                pair_count += 1;
            }
        }
    }

    var col_sum: f64 = 0.0;
    var active_cols: usize = 0;
    var core_cols: usize = 0;
    for (0..n_cols) |c| {
        if (col_tot[c] > 0.0) {
            const v = col_hits[c] / col_tot[c];
            col_lddt[c] = v;
            col_sum += v;
            active_cols += 1;
        }
        var non_gap: usize = 0;
        for (0..num_seqs) |s| {
            if (grid[s * n_cols + c] != no_res) non_gap += 1;
        }
        if (non_gap == num_seqs) core_cols += 1;
    }

    return .{
        .col_lddt = col_lddt,
        .mean_col_lddt = if (active_cols > 0) col_sum / @as(f64, @floatFromInt(active_cols)) else 0.0,
        .mean_pair_lddt = if (pair_count > 0) pair_lddt_sum / @as(f64, @floatFromInt(pair_count)) else 0.0,
        .core_cols = core_cols,
    };
}

/// Extract a sub-MSA containing `subset` row indices (relative to `0..num_seqs`)
/// with all-gap columns stripped.
fn extractSubProfile(
    allocator: Allocator,
    inputs: []const MstaInput,
    num_seqs: usize,
    n_cols: usize,
    grid: []const i32,
    subset: []const usize,
) !Profile {
    const keep_cols = try allocator.alloc(bool, n_cols);
    defer allocator.free(keep_cols);
    var kept: usize = 0;
    for (0..n_cols) |c| {
        var any = false;
        for (subset) |s| {
            if (grid[s * n_cols + c] != no_res) {
                any = true;
                break;
            }
        }
        keep_cols[c] = any;
        if (any) kept += 1;
    }

    const members = try allocator.dupe(usize, subset);
    errdefer allocator.free(members);
    const sub_grid = try allocator.alloc(i32, subset.len * kept);
    errdefer allocator.free(sub_grid);

    var nc: usize = 0;
    for (0..n_cols) |c| {
        if (!keep_cols[c]) continue;
        for (subset, 0..) |s, r| {
            sub_grid[r * kept + nc] = grid[s * n_cols + c];
        }
        nc += 1;
    }
    std.debug.assert(num_seqs >= subset.len);
    return buildProfileFromGrid(allocator, inputs, members, kept, sub_grid);
}

/// Reorder a profile's rows back to canonical `0..num_seqs-1` sequence order.
fn reorderGridToCanonical(
    allocator: Allocator,
    num_seqs: usize,
    prof: *const Profile,
) ![]i32 {
    const out = try allocator.alloc(i32, num_seqs * prof.n_cols);
    @memset(out, no_res);
    for (prof.members, 0..) |seq_idx, r| {
        @memcpy(
            out[seq_idx * prof.n_cols ..][0..prof.n_cols],
            prof.grid[r * prof.n_cols ..][0..prof.n_cols],
        );
    }
    return out;
}

/// Compute average induced pairwise TM-score across the MSTA and identify the
/// best reference sequence (`ref_idx`) + proper-rotation Kabsch transforms mapping
/// every sequence onto `ref_idx`.
fn computeInducedTmAndTransforms(
    allocator: Allocator,
    inputs: []const MstaInput,
    num_seqs: usize,
    n_cols: usize,
    grid: []const i32,
) !struct { mean_pair_tm: f64, ref_idx: usize, transforms: []geom.RigidTransform } {
    const transforms = try allocator.alloc(geom.RigidTransform, num_seqs);
    errdefer allocator.free(transforms);

    const id_tf = geom.RigidTransform{
        .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
        .translation = geom.Vec3.zero,
        .rmsd = 0.0,
    };
    @memset(transforms, id_tf);
    if (num_seqs < 2) return .{ .mean_pair_tm = if (num_seqs == 1) 1.0 else 0.0, .ref_idx = 0, .transforms = transforms };

    var p_q = try allocator.alloc(geom.Vec3, n_cols);
    defer allocator.free(p_q);
    var p_t = try allocator.alloc(geom.Vec3, n_cols);
    defer allocator.free(p_t);

    const tm_sums = try allocator.alloc(f64, num_seqs);
    defer allocator.free(tm_sums);
    @memset(tm_sums, 0.0);

    var pair_sum: f64 = 0.0;
    var pair_cnt: usize = 0;

    // Exact pairwise TM for N <= 40; for larger N pick seq 0 as reference for superposition.
    if (num_seqs <= 40) {
        for (0..num_seqs) |i| {
            for (i + 1..num_seqs) |j| {
                var k: usize = 0;
                for (0..n_cols) |c| {
                    const ri = grid[i * n_cols + c];
                    const rj = grid[j * n_cols + c];
                    if (ri == no_res or rj == no_res) continue;
                    p_q[k] = inputs[i].ca[@intCast(ri)];
                    p_t[k] = inputs[j].ca[@intCast(rj)];
                    k += 1;
                }
                if (k < 3) continue;
                const res = try tm_mod.computeTmScoreForPairs(
                    allocator,
                    p_q[0..k],
                    p_t[0..k],
                    inputs[i].ca.len,
                    inputs[j].ca.len,
                );
                const sym = 0.5 * (res.tm_query + res.tm_target);
                pair_sum += sym;
                pair_cnt += 1;
                tm_sums[i] += sym;
                tm_sums[j] += sym;
            }
        }
    }

    var ref_idx: usize = 0;
    var best_sum: f64 = -1.0;
    for (0..num_seqs) |i| {
        if (tm_sums[i] > best_sum) {
            best_sum = tm_sums[i];
            ref_idx = i;
        }
    }

    // Superpose every chain onto `ref_idx`.
    for (0..num_seqs) |i| {
        if (i == ref_idx) {
            transforms[i] = id_tf;
            continue;
        }
        var k: usize = 0;
        for (0..n_cols) |c| {
            const ri = grid[i * n_cols + c];
            const rr = grid[ref_idx * n_cols + c];
            if (ri == no_res or rr == no_res) continue;
            p_q[k] = inputs[i].ca[@intCast(ri)];
            p_t[k] = inputs[ref_idx].ca[@intCast(rr)];
            k += 1;
        }
        if (k < 3) {
            transforms[i] = id_tf;
            continue;
        }
        const res = try tm_mod.computeTmScoreForPairs(
            allocator,
            p_q[0..k],
            p_t[0..k],
            inputs[i].ca.len,
            inputs[ref_idx].ca.len,
        );
        transforms[i] = res.transform;
        if (num_seqs > 40) {
            pair_sum += 0.5 * (res.tm_query + res.tm_target);
            pair_cnt += 1;
        }
    }

    return .{
        .mean_pair_tm = if (pair_cnt > 0) pair_sum / @as(f64, @floatFromInt(pair_cnt)) else 0.0,
        .ref_idx = ref_idx,
        .transforms = transforms,
    };
}

/// Run progressive FoldMason-style 3Di+AA MSTA with optional iterative LDDT refinement.
pub fn runMsta(
    allocator: Allocator,
    inputs: []const MstaInput,
    opts: MstaOptions,
) !MstaResult {
    const n = inputs.len;
    if (n == 0) {
        return .{
            .num_seqs = 0,
            .aln_cols = 0,
            .grid = try allocator.alloc(i32, 0),
            .col_lddt = try allocator.alloc(f64, 0),
            .transforms = try allocator.alloc(geom.RigidTransform, 0),
            .stats = .{
                .num_seqs = 0,
                .aln_cols = 0,
                .mean_col_lddt = 0.0,
                .mean_pair_lddt = 0.0,
                .mean_pair_tm = 0.0,
                .core_cols = 0,
                .ref_idx = 0,
                .refine_accepted = 0,
            },
        };
    }
    if (n == 1) {
        const len = inputs[0].aa_idx.len;
        const grid = try allocator.alloc(i32, len);
        errdefer allocator.free(grid);
        for (0..len) |c| grid[c] = @intCast(c);
        const col_lddt = try allocator.alloc(f64, len);
        errdefer allocator.free(col_lddt);
        @memset(col_lddt, 1.0);
        const transforms = try allocator.alloc(geom.RigidTransform, 1);
        errdefer allocator.free(transforms);
        transforms[0] = .{
            .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
            .translation = geom.Vec3.zero,
            .rmsd = 0.0,
        };
        return .{
            .num_seqs = 1,
            .aln_cols = len,
            .grid = grid,
            .col_lddt = col_lddt,
            .transforms = transforms,
            .stats = .{
                .num_seqs = 1,
                .aln_cols = len,
                .mean_col_lddt = 1.0,
                .mean_pair_lddt = 1.0,
                .mean_pair_tm = 1.0,
                .core_cols = len,
                .ref_idx = 0,
                .refine_accepted = 0,
            },
        };
    }

    // 1. All-vs-all pairwise 3Di+AA distance matrix.
    const dist = try computeDistanceMatrix(allocator, inputs, opts);
    defer allocator.free(dist);

    // 2. Guide tree (Prim MST or UPGMA).
    const steps = try buildGuideTree(allocator, n, dist, opts.tree);
    defer allocator.free(steps);

    // 3. Progressive profile-profile alignment.
    var profiles = try allocator.alloc(?Profile, n);
    defer {
        for (profiles) |*opt_p| {
            if (opt_p.*) |*p| p.deinit(allocator);
        }
        allocator.free(profiles);
    }
    for (0..n) |i| {
        profiles[i] = try makeSingleProfile(allocator, inputs, i);
    }

    var root_idx: usize = 0;
    for (steps) |step| {
        var pa = profiles[step.a].?;
        profiles[step.a] = null;
        defer pa.deinit(allocator);

        var pb = profiles[step.b].?;
        profiles[step.b] = null;
        defer pb.deinit(allocator);

        const merged = try alignProfiles(allocator, inputs, &pa, &pb, opts);
        profiles[step.a] = merged;
        root_idx = step.a;
    }

    var root_prof = profiles[root_idx].?;
    profiles[root_idx] = null;
    defer root_prof.deinit(allocator);

    var cur_cols = root_prof.n_cols;
    var cur_grid = try reorderGridToCanonical(allocator, n, &root_prof);
    errdefer allocator.free(cur_grid);

    var lddt_info = try computeMstaLddt(allocator, inputs, n, cur_cols, cur_grid);
    var refine_accepted: usize = 0;

    // 4. Optional iterative LDDT-maximizing bipartition refinement.
    if (opts.refine_iters > 0 and n >= 3) {
        var sub_a: std.ArrayList(usize) = .empty;
        defer sub_a.deinit(allocator);
        var sub_b: std.ArrayList(usize) = .empty;
        defer sub_b.deinit(allocator);

        var prng = std.Random.DefaultPrng.init(0x3D1_4E17);
        const rand = prng.random();

        for (0..opts.refine_iters) |iter| {
            sub_a.clearRetainingCapacity();
            sub_b.clearRetainingCapacity();

            // Alternate leave-one-out splits with random balanced bipartitions.
            if (iter < n and n <= 16) {
                const single = iter % n;
                for (0..n) |s| {
                    if (s == single) {
                        try sub_a.append(allocator, s);
                    } else {
                        try sub_b.append(allocator, s);
                    }
                }
            } else {
                for (0..n) |s| {
                    if (rand.boolean()) {
                        try sub_a.append(allocator, s);
                    } else {
                        try sub_b.append(allocator, s);
                    }
                }
                if (sub_a.items.len == 0) {
                    const last = sub_b.pop().?;
                    try sub_a.append(allocator, last);
                } else if (sub_b.items.len == 0) {
                    const last = sub_a.pop().?;
                    try sub_b.append(allocator, last);
                }
            }

            var pa = try extractSubProfile(allocator, inputs, n, cur_cols, cur_grid, sub_a.items);
            defer pa.deinit(allocator);
            var pb = try extractSubProfile(allocator, inputs, n, cur_cols, cur_grid, sub_b.items);
            defer pb.deinit(allocator);

            var merged = try alignProfiles(allocator, inputs, &pa, &pb, opts);
            defer merged.deinit(allocator);

            const cand_grid = try reorderGridToCanonical(allocator, n, &merged);
            const cand_lddt = try computeMstaLddt(allocator, inputs, n, merged.n_cols, cand_grid);

            if (cand_lddt.mean_col_lddt > lddt_info.mean_col_lddt + 1e-6) {
                allocator.free(lddt_info.col_lddt);
                allocator.free(cur_grid);
                cur_grid = cand_grid;
                cur_cols = merged.n_cols;
                lddt_info = cand_lddt;
                refine_accepted += 1;
            } else {
                allocator.free(cand_lddt.col_lddt);
                allocator.free(cand_grid);
            }
        }
    }

    // 5. Induced pairwise TM-score & optimal superposition onto medoid reference.
    const tm_info = try computeInducedTmAndTransforms(allocator, inputs, n, cur_cols, cur_grid);

    return .{
        .num_seqs = n,
        .aln_cols = cur_cols,
        .grid = cur_grid,
        .col_lddt = lddt_info.col_lddt,
        .transforms = tm_info.transforms,
        .stats = .{
            .num_seqs = n,
            .aln_cols = cur_cols,
            .mean_col_lddt = lddt_info.mean_col_lddt,
            .mean_pair_lddt = lddt_info.mean_pair_lddt,
            .mean_pair_tm = tm_info.mean_pair_tm,
            .core_cols = lddt_info.core_cols,
            .ref_idx = tm_info.ref_idx,
            .refine_accepted = refine_accepted,
        },
    };
}

/// Format gapped AA or 3Di FASTA alignment.
pub fn writeFasta(
    writer: anytype,
    inputs: []const MstaInput,
    res: *const MstaResult,
    use_3di: bool,
) !void {
    for (0..res.num_seqs) |s| {
        const inp = inputs[s];
        const seq = if (use_3di) inp.s3di else inp.aa;
        try writer.print(">{s}\n", .{inp.name});
        for (0..res.aln_cols) |c| {
            const ri = res.cell(s, c);
            const ch: u8 = if (ri == no_res) '-' else seq[@intCast(ri)];
            try writer.writeByte(ch);
        }
        try writer.writeByte('\n');
    }
}

fn aaToThreeLetter(c: u8) []const u8 {
    return switch (std.ascii.toUpper(c)) {
        'A' => "ALA",
        'C' => "CYS",
        'D' => "ASP",
        'E' => "GLU",
        'F' => "PHE",
        'G' => "GLY",
        'H' => "HIS",
        'I' => "ILE",
        'K' => "LYS",
        'L' => "LEU",
        'M' => "MET",
        'N' => "ASN",
        'P' => "PRO",
        'Q' => "GLN",
        'R' => "ARG",
        'S' => "SER",
        'T' => "THR",
        'V' => "VAL",
        'W' => "TRP",
        'Y' => "TYR",
        else => "UNK",
    };
}

inline fn isValidVec3(v: geom.Vec3) bool {
    return !std.math.isNan(v.x) and !std.math.isNan(v.y) and !std.math.isNan(v.z);
}

/// Emit superposed multi-model PDB containing all aligned chains (MODEL 1..N).
pub fn writeSuperposedPdb(
    writer: anytype,
    inputs: []const MstaInput,
    res: *const MstaResult,
) !void {
    try writer.print("REMARK   z3di msta superposed ensemble (n={d}, cols={d}, mean_col_lddt={d:.4}, mean_pair_tm={d:.4})\n", .{
        res.stats.num_seqs, res.stats.aln_cols, res.stats.mean_col_lddt, res.stats.mean_pair_tm,
    });
    for (0..res.num_seqs) |s| {
        const inp = inputs[s];
        const tf = res.transforms[s];
        try writer.print("MODEL     {d:>4}\n", .{s + 1});
        try writer.print("REMARK   NAME {s}\n", .{inp.name});
        var serial: usize = 1;
        for (0..inp.ca.len) |ri| {
            const rname = aaToThreeLetter(inp.aa[ri]);
            const rseq: i32 = if (ri < inp.res_seq.len) inp.res_seq[ri] else @as(i32, @intCast(ri + 1));
            const bfac: f32 = if (ri < inp.bfactor.len) inp.bfactor[ri] else 0.0;

            const atoms = [_]struct { name: []const u8, elem: []const u8, pos: ?geom.Vec3 }{
                .{ .name = " N  ", .elem = " N", .pos = if (ri < inp.n_atom.len and isValidVec3(inp.n_atom[ri])) inp.n_atom[ri] else null },
                .{ .name = " CA ", .elem = " C", .pos = inp.ca[ri] },
                .{ .name = " C  ", .elem = " C", .pos = if (ri < inp.c_atom.len and isValidVec3(inp.c_atom[ri])) inp.c_atom[ri] else null },
                .{ .name = " CB ", .elem = " C", .pos = if (ri < inp.cb_atom.len and isValidVec3(inp.cb_atom[ri])) inp.cb_atom[ri] else null },
            };
            for (atoms) |at| {
                const p_raw = at.pos orelse continue;
                const p = tf.apply(p_raw);
                try writer.print(
                    "ATOM  {d:>5} {s} {s} A{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00{d:>6.2}          {s}\n",
                    .{ serial, at.name, rname, rseq, p.x, p.y, p.z, bfac, at.elem },
                );
                serial += 1;
            }
        }
        try writer.writeAll("TER\nENDMDL\n");
    }
    try writer.writeAll("END\n");
}

/// Emit superposed multi-model mmCIF containing all aligned chains.
pub fn writeSuperposedCif(
    writer: anytype,
    inputs: []const MstaInput,
    res: *const MstaResult,
) !void {
    try writer.writeAll(
        \\data_z3di_msta
        \\#
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    var atom_id: usize = 1;
    for (0..res.num_seqs) |s| {
        const inp = inputs[s];
        const tf = res.transforms[s];
        const model = s + 1;
        for (0..inp.ca.len) |ri| {
            const rname = aaToThreeLetter(inp.aa[ri]);
            const rseq: i32 = if (ri < inp.res_seq.len) inp.res_seq[ri] else @as(i32, @intCast(ri + 1));
            const bfac: f32 = if (ri < inp.bfactor.len) inp.bfactor[ri] else 0.0;
            const atoms = [_]struct { name: []const u8, elem: []const u8, pos: ?geom.Vec3 }{
                .{ .name = "N", .elem = "N", .pos = if (ri < inp.n_atom.len and isValidVec3(inp.n_atom[ri])) inp.n_atom[ri] else null },
                .{ .name = "CA", .elem = "C", .pos = inp.ca[ri] },
                .{ .name = "C", .elem = "C", .pos = if (ri < inp.c_atom.len and isValidVec3(inp.c_atom[ri])) inp.c_atom[ri] else null },
                .{ .name = "CB", .elem = "C", .pos = if (ri < inp.cb_atom.len and isValidVec3(inp.cb_atom[ri])) inp.cb_atom[ri] else null },
            };
            for (atoms) |at| {
                const p_raw = at.pos orelse continue;
                const p = tf.apply(p_raw);
                try writer.print(
                    "ATOM {d} {s} {s} {s} A {d} {d:.3} {d:.3} {d:.3} 1.00 {d:.2} A {d} {d}\n",
                    .{ atom_id, at.elem, at.name, rname, ri + 1, p.x, p.y, p.z, bfac, rseq, model },
                );
                atom_id += 1;
            }
        }
    }
}

test "MSTA aligns rigidly rotated helices with LDDT 1.0 and TM 1.0" {
    const alloc = std.testing.allocator;
    const len = 24;
    const aa_str = "AEAAAKEAAAKEAAAKEAAAKEAA";
    const s3_str = "VVVVVVVVVVVVVVVVVVVVVVVV";
    var aa_idx: [len]u8 = undefined;
    var s3_idx: [len]u8 = undefined;
    for (0..len) |i| {
        aa_idx[i] = matrices.encodeChar(aa_str[i]);
        s3_idx[i] = matrices.encodeChar(s3_str[i]);
    }

    var c0: [len]geom.Vec3 = undefined;
    var c1: [len]geom.Vec3 = undefined;
    var c2: [len]geom.Vec3 = undefined;
    for (0..len) |i| {
        const fi: f64 = @floatFromInt(i);
        c0[i] = .{ .x = 2.3 * @cos(fi * 1.745), .y = 2.3 * @sin(fi * 1.745), .z = fi * 1.5 };
        // Rigidly rotated/translated copies.
        c1[i] = .{ .x = -c0[i].y + 10.0, .y = c0[i].x - 3.0, .z = c0[i].z + 7.0 };
        c2[i] = .{ .x = c0[i].z - 2.0, .y = c0[i].y + 5.0, .z = -c0[i].x + 1.0 };
    }

    const inputs = [_]MstaInput{
        .{ .name = "h0", .aa = aa_str, .aa_idx = &aa_idx, .s3di = s3_str, .s3di_idx = &s3_idx, .ca = &c0 },
        .{ .name = "h1", .aa = aa_str, .aa_idx = &aa_idx, .s3di = s3_str, .s3di_idx = &s3_idx, .ca = &c1 },
        .{ .name = "h2", .aa = aa_str, .aa_idx = &aa_idx, .s3di = s3_str, .s3di_idx = &s3_idx, .ca = &c2 },
    };

    const synth = @import("model_params.zig").syntheticTestParams();
    var res = try runMsta(alloc, &inputs, .{ .mat3di = &synth.sub.mat, .mat3di_lambda = synth.sub.lambda, .refine_iters = 2, .tree = .mst });
    defer res.deinit(alloc);
    try std.testing.expectEqual(@as(usize, len), res.aln_cols);
    try std.testing.expectEqual(@as(usize, len), res.stats.core_cols);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.stats.mean_col_lddt, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.stats.mean_pair_tm, 1e-6);

    // Check UPGMA tree path as well.
    var res_u = try runMsta(alloc, &inputs, .{ .mat3di = &synth.sub.mat, .mat3di_lambda = synth.sub.lambda, .refine_iters = 0, .tree = .upgma });
    defer res_u.deinit(alloc);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res_u.stats.mean_col_lddt, 1e-6);
}
