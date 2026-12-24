//! Hybrid 3Di + AA affine-gap Smith-Waterman alignment with portable SIMD
//! (Farrar striped `@Vector(8, i16)` -> ARM64 NEON / x86_64 SSE2), exact Gotoh
//! traceback, Karlin-Altschul bitscore/E-value, and spaced 3Di k-mer hashing.

const std = @import("std");
const Allocator = std.mem.Allocator;
const matrices = @import("matrices.zig");

/// Spaced 3Di k-mer pattern: `11011` (span 5, weight 4 -> 20^4 = 160,000 buckets).
pub const kmer_span: usize = 5;
pub const kmer_weight: usize = 4;
pub const kmer_bucket_count: usize = 20 * 20 * 20 * 20; // 160,000

/// Encode spaced k-mer `11011` starting at `pos` from 3Di state indices (`0..19`, `20=X`).
/// Returns `null` if any sampled position is masked (`>= 20`).
pub inline fn encodeSpacedKmer(s3di: []const u8, pos: usize) ?u32 {
    if (pos + kmer_span > s3di.len) return null;
    const a = s3di[pos];
    const b = s3di[pos + 1];
    const c = s3di[pos + 3];
    const d = s3di[pos + 4];
    if (a >= 20 or b >= 20 or c >= 20 or d >= 20) return null;
    return (@as(u32, a) * 8000) + (@as(u32, b) * 400) + (@as(u32, c) * 20) + @as(u32, d);
}

pub const ScoringParams = struct {
    /// Weight for Foldseek `mat3di.out` score.
    w_3di: f32 = 2.1,
    /// Weight for NCBI `BLOSUM62` score.
    w_aa: f32 = 1.4,
    /// Affine gap-open penalty (paid for opening a gap of length 1).
    gap_open: i16 = 25,
    /// Affine gap-extend penalty (paid per additional residue in a gap).
    gap_extend: i16 = 3,
    /// Precomputed 21x21 scaled integer matrix for 3Di.
    s3di: [21][21]i16 = undefined,
    /// Precomputed 21x21 scaled integer matrix for AA.
    saa: [21][21]i16 = undefined,
    /// Estimated Karlin-Altschul lambda for this weighted matrix.
    lambda: f64 = 0.125,
    k: f64 = 0.041,

    pub fn init(
        mat3di: *const [21][21]i8,
        mat3di_lambda: f64,
        w_3di: f32,
        w_aa: f32,
        gap_open: i16,
        gap_extend: i16,
    ) ScoringParams {
        var p = ScoringParams{
            .w_3di = w_3di,
            .w_aa = w_aa,
            .gap_open = gap_open,
            .gap_extend = gap_extend,
            .lambda = matrices.approxHybridLambda(mat3di_lambda, w_3di, w_aa),
            .k = matrices.hybrid_k,
        };
        for (0..21) |i| {
            for (0..21) |j| {
                p.s3di[i][j] = @intFromFloat(@round(@as(f32, @floatFromInt(mat3di[i][j])) * w_3di));
                p.saa[i][j] = @intFromFloat(@round(@as(f32, @floatFromInt(matrices.blosum62[i][j])) * w_aa));
            }
        }
        return p;
    }

    pub inline fn pairScore(self: *const ScoringParams, q_aa: u8, q_3di: u8, t_aa: u8, t_3di: u8) i16 {
        return self.saa[q_aa][t_aa] + self.s3di[q_3di][t_3di];
    }
};

pub const V8i16 = @Vector(8, i16);
const lanes: usize = 8;

/// Shift lanes toward higher lane index (`[a,b,c,d,e,f,g,h] -> [fill,a,b,c,d,e,f,g]`).
inline fn shiftLeft1(v: V8i16, fill: i16) V8i16 {
    const mask: @Vector(8, i32) = .{ -1, 0, 1, 2, 3, 4, 5, 6 };
    const fill_vec: V8i16 = @splat(fill);
    return @shuffle(i16, v, fill_vec, mask);
}

/// Reusable striped query profile for Farrar NEON/SSE2 Smith-Waterman.
pub const QueryProfile = struct {
    q_len: usize,
    seg_len: usize,
    prof_aa: []V8i16, // 21 * seg_len
    prof_3di: []V8i16, // 21 * seg_len
    params: ScoringParams,

    pub fn init(allocator: Allocator, q_aa: []const u8, q_3di: []const u8, params: ScoringParams) Allocator.Error!QueryProfile {
        const q_len = q_aa.len;
        std.debug.assert(q_3di.len == q_len);
        const seg_len = (q_len + lanes - 1) / lanes;
        const prof_aa = try allocator.alloc(V8i16, 21 * seg_len);
        errdefer allocator.free(prof_aa);
        const prof_3di = try allocator.alloc(V8i16, 21 * seg_len);
        errdefer allocator.free(prof_3di);

        for (0..21) |t| {
            var arr_aa: [lanes]i16 = undefined;
            var arr_3di: [lanes]i16 = undefined;
            for (0..seg_len) |s| {
                inline for (0..lanes) |l| {
                    const q_pos = l * seg_len + s;
                    if (q_pos < q_len) {
                        arr_aa[l] = params.saa[q_aa[q_pos]][t];
                        arr_3di[l] = params.s3di[q_3di[q_pos]][t];
                    } else {
                        arr_aa[l] = 0;
                        arr_3di[l] = 0;
                    }
                }
                prof_aa[t * seg_len + s] = arr_aa;
                prof_3di[t * seg_len + s] = arr_3di;
            }
        }

        return .{
            .q_len = q_len,
            .seg_len = seg_len,
            .prof_aa = prof_aa,
            .prof_3di = prof_3di,
            .params = params,
        };
    }

    pub fn deinit(self: *QueryProfile, allocator: Allocator) void {
        allocator.free(self.prof_aa);
        allocator.free(self.prof_3di);
        self.* = undefined;
    }
};

pub const SwScratch = struct {
    h_load: []V8i16,
    h_store: []V8i16,
    e: []V8i16,

    pub fn init(allocator: Allocator, seg_len: usize) Allocator.Error!SwScratch {
        const h_load = try allocator.alloc(V8i16, seg_len);
        errdefer allocator.free(h_load);
        const h_store = try allocator.alloc(V8i16, seg_len);
        errdefer allocator.free(h_store);
        const e = try allocator.alloc(V8i16, seg_len);
        errdefer allocator.free(e);
        return .{ .h_load = h_load, .h_store = h_store, .e = e };
    }

    pub fn deinit(self: *SwScratch, allocator: Allocator) void {
        allocator.free(self.h_load);
        allocator.free(self.h_store);
        allocator.free(self.e);
        self.* = undefined;
    }
};

/// Fast striped Farrar SIMD local Smith-Waterman score (no traceback).
/// Uses `@Vector(8, i16)` which lowers directly to AArch64 NEON `sadd`/`ssub`/`smax`.
/// Exact for affine gaps `gap_open >= gap_extend >= 0` (gap length `k` costs `go + (k-1)*ge`).
pub fn scoreSimd(
    prof: *const QueryProfile,
    scratch: *SwScratch,
    t_aa: []const u8,
    t_3di: []const u8,
) i32 {
    const seg_len = prof.seg_len;
    const t_len = t_aa.len;
    if (seg_len == 0 or t_len == 0) return 0;

    const zero: V8i16 = @splat(0);
    const v_go: V8i16 = @splat(prof.params.gap_open);
    const v_ge: V8i16 = @splat(prof.params.gap_extend);

    var h_load = scratch.h_load;
    var h_store = scratch.h_store;
    const e_buf = scratch.e;

    @memset(h_store, zero);
    @memset(e_buf, zero);

    var v_max: V8i16 = zero;

    for (0..t_len) |j| {
        const tmp = h_load;
        h_load = h_store;
        h_store = tmp;

        const ta = t_aa[j];
        const ts = t_3di[j];
        const pa_base = prof.prof_aa[ta * seg_len ..][0..seg_len];
        const ps_base = prof.prof_3di[ts * seg_len ..][0..seg_len];

        var v_f: V8i16 = zero;
        // Diagonal H(i-1, j-1) starts shifted left by 1 lane from last segment of previous column.
        var v_h: V8i16 = shiftLeft1(h_load[seg_len - 1], 0);

        for (0..seg_len) |i| {
            // Match/mismatch candidate: H(i-1, j-1) + S(i, j), clamped >= 0.
            var cur = v_h + pa_base[i] + ps_base[i];
            cur = @max(cur, zero);

            // Horizontal gap E(i, j).
            var v_e = e_buf[i];
            cur = @max(cur, v_e);
            // Vertical gap F(i, j).
            cur = @max(cur, v_f);

            v_max = @max(v_max, cur);
            h_store[i] = cur;

            // Update E for next column: E(i, j+1) = max(H(i,j) - go, E(i,j) - ge).
            const cur_m_go = cur - v_go;
            v_e = @max(cur_m_go, v_e - v_ge);
            e_buf[i] = v_e;

            // Update F for next row: F(i+1, j) = max(H(i,j) - go, F(i,j) - ge).
            v_f = @max(cur_m_go, v_f - v_ge);

            // Load H(i, j-1) for next iteration's diagonal H(i, j-1) -> matches row i+1.
            v_h = h_load[i];
        }

        // Lazy-F propagation loop across wrapped lanes.
        var passes: usize = 0;
        while (passes < lanes) : (passes += 1) {
            v_f = shiftLeft1(v_f, 0);
            var i: usize = 0;
            var any_change = false;
            while (i < seg_len) : (i += 1) {
                const hs = h_store[i];
                const cmp = (v_f > zero) & (v_f > (hs - v_go));
                if (!@reduce(.Or, cmp)) break;
                const new_h = @max(hs, v_f);
                h_store[i] = new_h;
                v_max = @max(v_max, new_h);
                // Keep E in sync whenever H increased.
                e_buf[i] = @max(e_buf[i], new_h - v_go);
                v_f = v_f - v_ge;
                any_change = true;
            }
            if (!any_change or i < seg_len) break;
        }
    }

    return @reduce(.Max, v_max);
}

/// Exact scalar `i32` affine-gap Smith-Waterman score (reference + overflow-safe fallback).
pub fn scoreScalar(
    q_aa: []const u8,
    q_3di: []const u8,
    t_aa: []const u8,
    t_3di: []const u8,
    params: ScoringParams,
    allocator: Allocator,
) Allocator.Error!i32 {
    const m = q_aa.len;
    const n = t_aa.len;
    if (m == 0 or n == 0) return 0;

    const h_prev = try allocator.alloc(i32, m + 1);
    defer allocator.free(h_prev);
    const e_row = try allocator.alloc(i32, m + 1);
    defer allocator.free(e_row);
    @memset(h_prev, 0);
    @memset(e_row, 0);

    const go: i32 = params.gap_open;
    const ge: i32 = params.gap_extend;
    const neg_inf: i32 = -1_000_000_000;
    var best: i32 = 0;

    for (0..n) |j| {
        const ta = t_aa[j];
        const ts = t_3di[j];
        var h_diag: i32 = 0;
        var f_val: i32 = neg_inf;
        for (1..m + 1) |i| {
            const sub: i32 = params.pairScore(q_aa[i - 1], q_3di[i - 1], ta, ts);
            const h_up = h_prev[i];
            const e_val = e_row[i];

            var h = h_diag + sub;
            if (e_val > h) h = e_val;
            if (f_val > h) h = f_val;
            if (h < 0) h = 0;
            if (h > best) best = h;

            h_diag = h_up;
            h_prev[i] = h;

            const h_go = h - go;
            e_row[i] = @max(h_go, e_val - ge);
            f_val = @max(h_go, f_val - ge);
        }
    }
    return best;
}

pub const AlignPair = struct {
    q_idx: u32,
    t_idx: u32,
};

pub const AlignmentResult = struct {
    score: i32,
    bitscore: f64,
    evalue: f64,
    q_start: usize,
    q_end: usize,
    t_start: usize,
    t_end: usize,
    aln_len: usize,
    aa_matches: usize,
    s3di_matches: usize,
    /// Aligned residue pairs in forward `(q_idx, t_idx)` order (non-gapped match/mismatch columns).
    pairs: []AlignPair,

    pub fn deinit(self: *AlignmentResult, allocator: Allocator) void {
        allocator.free(self.pairs);
        self.* = undefined;
    }
};

/// Exact affine-gap Smith-Waterman with Gotoh traceback returning aligned residue pairs.
pub fn alignTraceback(
    allocator: Allocator,
    q_aa: []const u8,
    q_3di: []const u8,
    t_aa: []const u8,
    t_3di: []const u8,
    params: ScoringParams,
    db_residues: u64,
) Allocator.Error!AlignmentResult {
    const m = q_aa.len;
    const n = t_aa.len;
    if (m == 0 or n == 0) {
        return .{
            .score = 0,
            .bitscore = 0,
            .evalue = 1e9,
            .q_start = 0,
            .q_end = 0,
            .t_start = 0,
            .t_end = 0,
            .aln_len = 0,
            .aa_matches = 0,
            .s3di_matches = 0,
            .pairs = try allocator.alloc(AlignPair, 0),
        };
    }

    const stride = m + 1;
    const h_prev = try allocator.alloc(i32, stride);
    defer allocator.free(h_prev);
    const h_curr = try allocator.alloc(i32, stride);
    defer allocator.free(h_curr);
    const e_row = try allocator.alloc(i32, stride);
    defer allocator.free(e_row);

    // Packed traceback byte per cell:
    //   bits 0..1: H source (0=stop, 1=diag, 2=E/left(gap in q), 3=F/up(gap in t))
    //   bit 2: E came from E_prev (extend) else from H_prev - go (open)
    //   bit 3: F came from F_prev (extend) else from H_prev - go (open)
    const bt = try allocator.alloc(u8, (n + 1) * stride);
    defer allocator.free(bt);
    @memset(bt[0..stride], 0);
    @memset(h_prev, 0);
    const neg_inf: i32 = -1_000_000_000;
    @memset(e_row, neg_inf);

    const go: i32 = params.gap_open;
    const ge: i32 = params.gap_extend;

    var best_score: i32 = 0;
    var best_i: usize = 0;
    var best_j: usize = 0;

    for (1..n + 1) |j| {
        const ta = t_aa[j - 1];
        const ts = t_3di[j - 1];
        const row = j * stride;
        bt[row] = 0;
        h_curr[0] = 0;
        var f_val: i32 = neg_inf;
        for (1..m + 1) |i| {
            const sub: i32 = params.pairScore(q_aa[i - 1], q_3di[i - 1], ta, ts);
            const h_open_e = h_prev[i] - go;
            const e_ext = e_row[i] - ge;
            var e_val: i32 = undefined;
            var tb: u8 = 0;
            if (e_ext >= h_open_e) {
                e_val = e_ext;
                tb |= 0b0100;
            } else {
                e_val = h_open_e;
            }
            e_row[i] = e_val;

            const h_open_f = h_curr[i - 1] - go;
            const f_ext = f_val - ge;
            if (f_ext >= h_open_f) {
                f_val = f_ext;
                tb |= 0b1000;
            } else {
                f_val = h_open_f;
            }

            const diag = h_prev[i - 1] + sub;
            var h: i32 = 0;
            var src: u8 = 0;
            if (diag > 0 and diag >= e_val and diag >= f_val) {
                h = diag;
                src = 1;
            } else if (e_val > 0 and e_val >= f_val) {
                h = e_val;
                src = 2;
            } else if (f_val > 0) {
                h = f_val;
                src = 3;
            }

            h_curr[i] = h;
            bt[row + i] = tb | src;
            if (h > best_score) {
                best_score = h;
                best_i = i;
                best_j = j;
            }
        }
        @memcpy(h_prev, h_curr);
    }

    var pairs: std.ArrayList(AlignPair) = .empty;
    errdefer pairs.deinit(allocator);

    var i = best_i;
    var j = best_j;
    var q_start = best_i;
    var t_start = best_j;
    var aln_len: usize = 0;
    var aa_matches: usize = 0;
    var s3di_matches: usize = 0;
    const State = enum { h, e, f };
    var st: State = .h;

    while (i > 0 and j > 0) {
        const b = bt[j * stride + i];
        switch (st) {
            .h => {
                const src = b & 0b0011;
                if (src == 0) break;
                if (src == 1) {
                    q_start = i - 1;
                    t_start = j - 1;
                    aln_len += 1;
                    if (q_aa[i - 1] == t_aa[j - 1] and q_aa[i - 1] < 20) aa_matches += 1;
                    if (q_3di[i - 1] == t_3di[j - 1] and q_3di[i - 1] < 20) s3di_matches += 1;
                    try pairs.append(allocator, .{ .q_idx = @intCast(i - 1), .t_idx = @intCast(j - 1) });
                    i -= 1;
                    j -= 1;
                } else if (src == 2) {
                    st = .e;
                } else {
                    st = .f;
                }
            },
            .e => {
                t_start = j - 1;
                aln_len += 1;
                const from_ext = (b & 0b0100) != 0;
                j -= 1;
                if (!from_ext) st = .h;
            },
            .f => {
                q_start = i - 1;
                aln_len += 1;
                const from_ext = (b & 0b1000) != 0;
                i -= 1;
                if (!from_ext) st = .h;
            },
        }
    }

    std.mem.reverse(AlignPair, pairs.items);

    const bs = matrices.bitscore(best_score, params.lambda, params.k);
    const ev = matrices.evalue(best_score, m, db_residues, params.lambda, params.k);

    return .{
        .score = best_score,
        .bitscore = bs,
        .evalue = ev,
        .q_start = q_start,
        .q_end = best_i,
        .t_start = t_start,
        .t_end = best_j,
        .aln_len = aln_len,
        .aa_matches = aa_matches,
        .s3di_matches = s3di_matches,
        .pairs = try pairs.toOwnedSlice(allocator),
    };
}

test "SIMD Smith-Waterman matches scalar reference across random sequences" {
    const alloc = std.testing.allocator;
    const synth = @import("model_params.zig").syntheticTestParams();
    const params = ScoringParams.init(&synth.sub.mat, synth.sub.lambda, 2.1, 1.4, 25, 3);
    var prng = std.Random.DefaultPrng.init(0x3D1_5EED);
    const rand = prng.random();

    for (0..120) |_| {
        const q_len = rand.intRangeAtMost(usize, 1, 140);
        const t_len = rand.intRangeAtMost(usize, 1, 140);
        const q_aa = try alloc.alloc(u8, q_len);
        defer alloc.free(q_aa);
        const q_3di = try alloc.alloc(u8, q_len);
        defer alloc.free(q_3di);
        const t_aa = try alloc.alloc(u8, t_len);
        defer alloc.free(t_aa);
        const t_3di = try alloc.alloc(u8, t_len);
        defer alloc.free(t_3di);

        for (0..q_len) |i| {
            q_aa[i] = rand.uintLessThan(u8, 21);
            q_3di[i] = rand.uintLessThan(u8, 21);
        }
        for (0..t_len) |i| {
            t_aa[i] = rand.uintLessThan(u8, 21);
            t_3di[i] = rand.uintLessThan(u8, 21);
        }

        var prof = try QueryProfile.init(alloc, q_aa, q_3di, params);
        defer prof.deinit(alloc);
        var scratch = try SwScratch.init(alloc, prof.seg_len);
        defer scratch.deinit(alloc);

        const s_simd = scoreSimd(&prof, &scratch, t_aa, t_3di);
        const s_ref = try scoreScalar(q_aa, q_3di, t_aa, t_3di, params, alloc);
        try std.testing.expectEqual(s_ref, s_simd);
    }
}

test "alignTraceback agrees with scalar score and finds exact self-alignment" {
    const alloc = std.testing.allocator;
    const synth = @import("model_params.zig").syntheticTestParams();
    const params = ScoringParams.init(&synth.sub.mat, synth.sub.lambda, 2.1, 1.4, 25, 3);
    const seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN";
    var aa: [seq.len]u8 = undefined;
    var s3: [seq.len]u8 = undefined;
    for (seq, 0..) |c, i| {
        aa[i] = matrices.encodeChar(c);
        s3[i] = matrices.encodeChar(c);
    }
    var aln = try alignTraceback(alloc, &aa, &s3, &aa, &s3, params, seq.len);
    defer aln.deinit(alloc);
    const s_ref = try scoreScalar(&aa, &s3, &aa, &s3, params, alloc);
    try std.testing.expectEqual(s_ref, aln.score);
    try std.testing.expectEqual(@as(usize, seq.len), aln.pairs.len);
    try std.testing.expectEqual(@as(usize, seq.len), aln.aa_matches);
    try std.testing.expectEqual(@as(usize, seq.len), aln.s3di_matches);
}
