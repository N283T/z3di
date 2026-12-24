//! Clean-room intra-protein Cα–Cα local log-odds (`LoL`) structural scoring.
//!
//! Inspired by LoL-align (Reifenrath, Söding, Steinegger et al., 2025/2026),
//! which evaluates aligned residue pairs `(j, l)` against a set of anchor pairs
//! `A = {(i, k)}` within a local spatial neighborhood (`d <= 20 Å`) by summing
//! pairwise log-odds contributions based on intramolecular distance preservation
//! `Δd = |d_ij - d_kl|` and sequence separation `|i - j|`.
//!
//! **Clean-room caveat**: This module uses a parametric, analytically derived
//! Laplace-vs-background log-odds kernel (no weights or code are copied from
//! upstream `LoL-align`). It provides a strong local-geometry ranking signal
//! complementary to global Kabsch/TM-score, particularly for remote homologs
//! and flexible/multi-domain proteins.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const geom = commons.geom;
const align_sw = @import("align_sw.zig");

/// Spatial neighborhood cutoff in Angstroms (mirrors LoL-align's 20 Å radius).
pub const default_radius: f64 = 20.0;
pub const default_radius_sq: f64 = default_radius * default_radius;

/// Background intramolecular distance difference scale (Å) for random fold pairs.
const bg_scale_b0: f64 = 4.5;
/// Per-anchor-pair log-odds clamp to prevent outlier dominance.
const pair_score_clamp: f64 = 4.0;

pub const LolMode = enum {
    /// Single-domain normalized score: `lol_score / (L_Q * L_T)^0.25`.
    single,
    /// Multi-domain unnormalized total local log-odds score.
    multi,
};

pub const LolResult = struct {
    /// Total unnormalized local log-odds score `Σ_{(j,l)∈A} S_jl`.
    score: f64,
    /// Single-domain length-normalized score `score / (L_Q * L_T)^0.25`.
    score_norm: f64,
    /// Number of anchor pairs used in the final evaluation.
    n_anchors: usize,
    /// Number of anchor pairs with positive local support (`S_jl > 0`).
    n_positive: usize,
};

/// Clean-room parametric local log-odds score for a pair of intramolecular Cα–Cα
/// distances `(d_ij, d_kl)` at sequence separation `sep = max(|i-j|, |k-l|)`.
///
/// Models homologous error as Laplace(`0, σ1`) where:
///   - local secondary-structure distances (`sep <= 4`): tight `σ1 = 0.65 Å`
///   - medium/long-range contacts (`sep > 4`): `σ1 = 0.95 + 0.03 * d_min`
/// against a broad background Laplace(`0, b0 = 4.5 Å`), plus a modest sequence-
/// separation conservation weighting so long-range conserved contacts carry full
/// evidence and very close sequence neighbors do not dominate.
pub inline fn pairLogOdds(d_ij: f64, d_kl: f64, sep_q: usize, sep_t: usize) f64 {
    const d_min = @min(d_ij, d_kl);
    const dd = @abs(d_ij - d_kl);
    const sep_max = @max(sep_q, sep_t);
    const sep_diff: f64 = @floatFromInt(if (sep_q > sep_t) sep_q - sep_t else sep_t - sep_q);

    // Tighter distance tolerance for local backbone geometry, slightly broader for tertiary pairs.
    const sigma1 = if (sep_max <= 4)
        0.65 + 0.02 * sep_diff
    else
        0.95 + 0.03 * d_min + 0.015 * @min(sep_diff, 12.0);

    // Log-likelihood ratio log(p_hom / p_bg) for Laplace error models.
    const llr = @log(bg_scale_b0 / sigma1) - (dd / sigma1) + (dd / bg_scale_b0);
    const clamped = std.math.clamp(llr, -pair_score_clamp, pair_score_clamp);

    // Slight down-weight for immediate covalent neighbors (|i-j| == 1, always ~3.8 Å).
    const w: f64 = if (sep_max <= 1) 0.25 else if (sep_max <= 3) 0.65 else 1.0;
    return w * clamped;
}

/// Normalize raw total LoL score for single-domain comparisons: `score / (L_Q * L_T)^0.25`.
pub inline fn normalizeScore(raw_score: f64, q_len: usize, t_len: usize) f64 {
    if (q_len == 0 or t_len == 0) return 0.0;
    const denom = std.math.pow(f64, @as(f64, @floatFromInt(q_len)) * @as(f64, @floatFromInt(t_len)), 0.25);
    if (denom <= 0.0) return 0.0;
    return raw_score / denom;
}

/// Evaluate local log-odds score for a set of aligned residue pairs `(q_idx, t_idx)`
/// referencing full chain Cα coordinates `q_ca`, `t_ca`.
///
/// Runs up to `refine_iters` anchor-pruning passes (keeping anchors with `S_jl > 0`)
/// to reduce noise from misaligned loop tails while retaining the best score.
pub fn computeLolScore(
    allocator: Allocator,
    q_ca: []const geom.Vec3,
    t_ca: []const geom.Vec3,
    pairs: []const align_sw.AlignPair,
    refine_iters: usize,
) Allocator.Error!LolResult {
    const q_len = q_ca.len;
    const t_len = t_ca.len;
    const n_in = pairs.len;
    if (n_in < 3 or q_len == 0 or t_len == 0) {
        return .{ .score = 0.0, .score_norm = 0.0, .n_anchors = n_in, .n_positive = 0 };
    }

    // Active anchor indices into `pairs`.
    var active = try allocator.alloc(usize, n_in);
    defer allocator.free(active);
    for (0..n_in) |i| active[i] = i;
    var n_act: usize = n_in;

    const per_scores = try allocator.alloc(f64, n_in);
    defer allocator.free(per_scores);

    var best_score: f64 = -std.math.inf(f64);
    var best_anchors: usize = n_in;
    var best_pos: usize = 0;

    // Precompute neighbor lists or scan directly; for typical chains (n <= 600),
    // direct upper-triangle scan is cache-friendly and allocates zero extra memory.
    const total_passes = refine_iters + 1;
    for (0..total_passes) |pass| {
        @memset(per_scores[0..n_act], 0.0);

        for (0..n_act) |a| {
            const pa = pairs[active[a]];
            const qi = pa.q_idx;
            const tk = pa.t_idx;
            const q_pi = q_ca[qi];
            const t_pk = t_ca[tk];

            for (a + 1..n_act) |b| {
                const pb = pairs[active[b]];
                const qj = pb.q_idx;
                const tl = pb.t_idx;
                const d_q_sq = q_pi.distSq(q_ca[qj]);
                const d_t_sq = t_pk.distSq(t_ca[tl]);
                if (d_q_sq > default_radius_sq and d_t_sq > default_radius_sq) continue;

                const d_q = @sqrt(d_q_sq);
                const d_t = @sqrt(d_t_sq);
                const sep_q = if (qi > qj) qi - qj else qj - qi;
                const sep_t = if (tk > tl) tk - tl else tl - tk;

                const s = pairLogOdds(d_q, d_t, sep_q, sep_t);
                per_scores[a] += s;
                per_scores[b] += s;
            }
        }

        // Total LoL score = Σ_a S_a (symmetric counting matches Σ_{(j,l)} Σ_{(i,k)≠(j,l)}).
        var total: f64 = 0.0;
        var n_pos: usize = 0;
        for (0..n_act) |a| {
            total += per_scores[a];
            if (per_scores[a] > 0.0) n_pos += 1;
        }

        if (total > best_score) {
            best_score = total;
            best_anchors = n_act;
            best_pos = n_pos;
        }

        if (pass == refine_iters or n_pos < 4 or n_pos == n_act) break;

        // Prune negatively supported anchors for next iteration.
        var w: usize = 0;
        for (0..n_act) |a| {
            if (per_scores[a] > 0.0) {
                active[w] = active[a];
                w += 1;
            }
        }
        if (w < 4) break;
        n_act = w;
    }

    if (best_score == -std.math.inf(f64)) best_score = 0.0;
    return .{
        .score = best_score,
        .score_norm = normalizeScore(best_score, q_len, t_len),
        .n_anchors = best_anchors,
        .n_positive = best_pos,
    };
}

/// Convenience overload accepting raw `q_ca` / `t_ca` coords where `(q_pts[k], t_pts[k])`
/// are already paired (e.g. from TM-align traceback).
pub fn computeLolScoreForCoords(
    allocator: Allocator,
    q_pts: []const geom.Vec3,
    t_pts: []const geom.Vec3,
    q_idx: []const u32,
    t_idx: []const u32,
    q_len: usize,
    t_len: usize,
    refine_iters: usize,
) Allocator.Error!LolResult {
    const n = q_pts.len;
    std.debug.assert(t_pts.len == n and q_idx.len == n and t_idx.len == n);
    if (n < 3 or q_len == 0 or t_len == 0) {
        return .{ .score = 0.0, .score_norm = 0.0, .n_anchors = n, .n_positive = 0 };
    }

    var active = try allocator.alloc(usize, n);
    defer allocator.free(active);
    for (0..n) |i| active[i] = i;
    var n_act: usize = n;

    const per_scores = try allocator.alloc(f64, n);
    defer allocator.free(per_scores);

    var best_score: f64 = -std.math.inf(f64);
    var best_anchors: usize = n;
    var best_pos: usize = 0;

    for (0..refine_iters + 1) |pass| {
        @memset(per_scores[0..n_act], 0.0);
        for (0..n_act) |a| {
            const ia = active[a];
            const qi = q_idx[ia];
            const tk = t_idx[ia];
            const qp = q_pts[ia];
            const tp = t_pts[ia];
            for (a + 1..n_act) |b| {
                const ib = active[b];
                const d_q_sq = qp.distSq(q_pts[ib]);
                const d_t_sq = tp.distSq(t_pts[ib]);
                if (d_q_sq > default_radius_sq and d_t_sq > default_radius_sq) continue;
                const d_q = @sqrt(d_q_sq);
                const d_t = @sqrt(d_t_sq);
                const qj = q_idx[ib];
                const tl = t_idx[ib];
                const sep_q = if (qi > qj) qi - qj else qj - qi;
                const sep_t = if (tk > tl) tk - tl else tl - tk;
                const s = pairLogOdds(d_q, d_t, sep_q, sep_t);
                per_scores[a] += s;
                per_scores[b] += s;
            }
        }

        var total: f64 = 0.0;
        var n_pos: usize = 0;
        for (0..n_act) |a| {
            total += per_scores[a];
            if (per_scores[a] > 0.0) n_pos += 1;
        }
        if (total > best_score) {
            best_score = total;
            best_anchors = n_act;
            best_pos = n_pos;
        }
        if (pass == refine_iters or n_pos < 4 or n_pos == n_act) break;
        var w: usize = 0;
        for (0..n_act) |a| {
            if (per_scores[a] > 0.0) {
                active[w] = active[a];
                w += 1;
            }
        }
        if (w < 4) break;
        n_act = w;
    }

    if (best_score == -std.math.inf(f64)) best_score = 0.0;
    return .{
        .score = best_score,
        .score_norm = normalizeScore(best_score, q_len, t_len),
        .n_anchors = best_anchors,
        .n_positive = best_pos,
    };
}

test "LoL score favors identical fold geometry over scrambled fold" {
    const alloc = std.testing.allocator;
    const n = 36;
    var q: [n]geom.Vec3 = undefined;
    var t_rot: [n]geom.Vec3 = undefined;
    var t_bad: [n]geom.Vec3 = undefined;
    var pairs: [n]align_sw.AlignPair = undefined;
    var prng = std.Random.DefaultPrng.init(0x101_A116);
    const rand = prng.random();

    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        // Compact helical hairpin with non-trivial tertiary contacts.
        const x_off: f64 = if (i >= 18) 8.5 else 0.0;
        q[i] = .{
            .x = 2.3 * @cos(fi * 1.745) + x_off,
            .y = 2.3 * @sin(fi * 1.745),
            .z = if (i < 18) fi * 1.5 else (35.0 - fi) * 1.5,
        };
        // Rigid transform preserves all intramolecular Cα–Cα distances identically.
        t_rot[i] = .{
            .x = -q[i].y + 12.0,
            .y = q[i].x - 7.0,
            .z = q[i].z + 5.0,
        };
        // Scrambled decoy coordinates.
        t_bad[i] = .{
            .x = rand.float(f64) * 18.0,
            .y = rand.float(f64) * 18.0,
            .z = rand.float(f64) * 18.0,
        };
        pairs[i] = .{ .q_idx = @intCast(i), .t_idx = @intCast(i) };
    }

    const r_good = try computeLolScore(alloc, &q, &t_rot, &pairs, 1);
    const r_bad = try computeLolScore(alloc, &q, &t_bad, &pairs, 1);
    try std.testing.expect(r_good.score > 100.0);
    try std.testing.expect(r_good.score_norm > r_bad.score_norm + 5.0);
    try std.testing.expectEqual(@as(usize, n), r_good.n_positive);
}

test "LoL score is rigid-body invariant" {
    const alloc = std.testing.allocator;
    const n = 24;
    var q: [n]geom.Vec3 = undefined;
    var t1: [n]geom.Vec3 = undefined;
    var t2: [n]geom.Vec3 = undefined;
    var pairs: [n]align_sw.AlignPair = undefined;

    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        q[i] = .{ .x = 2.0 * @cos(fi * 0.6), .y = 2.0 * @sin(fi * 0.6), .z = fi * 1.4 };
        t1[i] = .{ .x = q[i].x + 0.3 * @sin(fi), .y = q[i].y, .z = q[i].z };
        // Apply orthogonal rotation (swap + negate) and translation.
        t2[i] = .{ .x = t1[i].z + 100.0, .y = -t1[i].x - 50.0, .z = -t1[i].y + 25.0 };
        pairs[i] = .{ .q_idx = @intCast(i), .t_idx = @intCast(i) };
    }

    const r1 = try computeLolScore(alloc, &q, &t1, &pairs, 0);
    const r2 = try computeLolScore(alloc, &q, &t2, &pairs, 0);
    try std.testing.expectApproxEqAbs(r1.score, r2.score, 1e-9);
    try std.testing.expectApproxEqAbs(r1.score_norm, r2.score_norm, 1e-9);
}
