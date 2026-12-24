//! Exact Kabsch/Horn superposition and Zhang-Skolnick iterative TM-score.
//!
//! Uses `zbiokit_commons.geom.kabsch` (Horn's 4x4 symmetric quaternion solver,
//! guaranteed proper rotation `det(R) = +1`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const geom = commons.geom;

pub const TmResult = struct {
    /// TM-score normalized by query length.
    tm_query: f64,
    /// TM-score normalized by target length.
    tm_target: f64,
    /// max(tm_query, tm_target).
    tm_max: f64,
    /// RMSD over the aligned residue pairs (after final superposition).
    rmsd: f64,
    /// Number of aligned residue pairs used.
    aln_len: usize,
    /// Number of pairs within 5.0 A after superposition.
    n_within_5a: usize,
    /// Proper rigid transform mapping query CA -> target CA.
    transform: geom.RigidTransform,
};

/// Zhang-Skolnick length-dependent distance scale `d0`.
pub inline fn d0ForLength(len: usize) f64 {
    if (len <= 21) return 0.5;
    const lf: f64 = @floatFromInt(len - 15);
    const d0 = 1.24 * std.math.cbrt(lf) - 1.8;
    return if (d0 < 0.5) 0.5 else d0;
}

/// Compute TM-score sum for a fixed correspondence and rigid transform.
fn scoreCorrespondence(
    q_pts: []const geom.Vec3,
    t_pts: []const geom.Vec3,
    tf: geom.RigidTransform,
    d0_sq: f64,
) f64 {
    var sum: f64 = 0.0;
    for (q_pts, t_pts) |qp, tp| {
        const d2 = tf.apply(qp).distSq(tp);
        sum += 1.0 / (1.0 + d2 / d0_sq);
    }
    return sum;
}

/// Iterative Zhang-Skolnick TM-score search over a fixed sequence correspondence
/// `(q_pts[k], t_pts[k])`, testing multiple contiguous fragments of length
/// L, L/2, L/4, ... (at least 4 residues) and refining each via iterative Kabsch
/// re-weighting (`d < d_cut`).
pub fn computeTmScoreForPairs(
    allocator: Allocator,
    q_pts: []const geom.Vec3,
    t_pts: []const geom.Vec3,
    q_len: usize,
    t_len: usize,
) Allocator.Error!TmResult {
    const n = q_pts.len;
    std.debug.assert(t_pts.len == n);
    if (n == 0 or q_len == 0 or t_len == 0) {
        return .{
            .tm_query = 0,
            .tm_target = 0,
            .tm_max = 0,
            .rmsd = 0,
            .aln_len = 0,
            .n_within_5a = 0,
            .transform = .{
                .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
                .translation = geom.Vec3.zero,
                .rmsd = 0,
            },
        };
    }

    const norm_len = @min(q_len, t_len);
    const d0_norm = d0ForLength(norm_len);
    const d0_q = d0ForLength(q_len);
    const d0_t = d0ForLength(t_len);
    const d0_q_sq = d0_q * d0_q;
    const d0_t_sq = d0_t * d0_t;
    const d0_search = std.math.clamp(d0_norm, 4.5, 8.0);

    // Full-correspondence Kabsch RMSD (reported as alignment RMSD).
    const full_tf = geom.kabsch(q_pts, t_pts) catch geom.RigidTransform{
        .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
        .translation = geom.Vec3.zero,
        .rmsd = 0,
    };

    var best_sum_q = scoreCorrespondence(q_pts, t_pts, full_tf, d0_q_sq);
    var best_sum_t = scoreCorrespondence(q_pts, t_pts, full_tf, d0_t_sq);
    var best_tf = full_tf;

    var sub_q = try allocator.alloc(geom.Vec3, n);
    defer allocator.free(sub_q);
    var sub_t = try allocator.alloc(geom.Vec3, n);
    defer allocator.free(sub_t);

    // Multi-fragment iterative refinement (Zhang & Skolnick 2004).
    const init_lens = [_]usize{ n, n / 2, n / 4, 8, 4 };
    for (init_lens) |l_init| {
        if (l_init < 4 or l_init > n) continue;
        // Skip duplicate fragment lengths.
        const step = @max(@as(usize, 1), l_init / 4);
        var start: usize = 0;
        while (start + l_init <= n) : (start += step) {
            var cur_tf = geom.kabsch(q_pts[start .. start + l_init], t_pts[start .. start + l_init]) catch continue;
            var d_cut: f64 = d0_search - 1.0;

            for (0..6) |_| {
                var m: usize = 0;
                const d_cut_sq = d_cut * d_cut;
                for (q_pts, t_pts) |qp, tp| {
                    if (cur_tf.apply(qp).distSq(tp) < d_cut_sq) {
                        sub_q[m] = qp;
                        sub_t[m] = tp;
                        m += 1;
                    }
                }
                if (m < 3) {
                    d_cut += 1.5;
                    continue;
                }
                const next_tf = geom.kabsch(sub_q[0..m], sub_t[0..m]) catch break;
                const sq = scoreCorrespondence(q_pts, t_pts, next_tf, d0_q_sq);
                const st = scoreCorrespondence(q_pts, t_pts, next_tf, d0_t_sq);
                if (sq > best_sum_q) {
                    best_sum_q = sq;
                    best_tf = next_tf;
                }
                if (st > best_sum_t) {
                    best_sum_t = st;
                }
                cur_tf = next_tf;
                if (d_cut < d0_search + 0.5) d_cut = d0_search + 0.5;
            }
        }
        if (l_init == n) continue;
    }

    var n5: usize = 0;
    for (q_pts, t_pts) |qp, tp| {
        if (best_tf.apply(qp).distSq(tp) <= 25.0) n5 += 1;
    }

    const tm_q = best_sum_q / @as(f64, @floatFromInt(q_len));
    const tm_t = best_sum_t / @as(f64, @floatFromInt(t_len));
    return .{
        .tm_query = tm_q,
        .tm_target = tm_t,
        .tm_max = @max(tm_q, tm_t),
        .rmsd = full_tf.rmsd,
        .aln_len = n,
        .n_within_5a = n5,
        .transform = best_tf,
    };
}

pub const RefinedTmResult = struct {
    tm: TmResult,
    pairs: []@import("align_sw.zig").AlignPair,

    pub fn deinit(self: *RefinedTmResult, allocator: Allocator) void {
        allocator.free(self.pairs);
        self.* = undefined;
    }
};

/// Optional short TM-align structural refinement: given an initial rigid transform
/// from a seed alignment (e.g. 3Di+AA SW), iteratively run Needleman-Wunsch on the
/// TM distance matrix `1 / (1 + d^2 / d0^2)` and re-superpose via Kabsch.
pub fn refineTmAlign(
    allocator: Allocator,
    q_ca: []const geom.Vec3,
    t_ca: []const geom.Vec3,
    init_tf: geom.RigidTransform,
    max_iters: usize,
) Allocator.Error!TmResult {
    const out = try refineTmAlignInternal(allocator, q_ca, t_ca, init_tf, max_iters, false);
    if (out.pairs.len > 0) allocator.free(out.pairs);
    return out.tm;
}

/// Same as `refineTmAlign`, also returning the best aligned residue index pairs.
pub fn refineTmAlignWithPairs(
    allocator: Allocator,
    q_ca: []const geom.Vec3,
    t_ca: []const geom.Vec3,
    init_tf: geom.RigidTransform,
    max_iters: usize,
) Allocator.Error!RefinedTmResult {
    return refineTmAlignInternal(allocator, q_ca, t_ca, init_tf, max_iters, true);
}

fn refineTmAlignInternal(
    allocator: Allocator,
    q_ca: []const geom.Vec3,
    t_ca: []const geom.Vec3,
    init_tf: geom.RigidTransform,
    max_iters: usize,
    keep_pairs: bool,
) Allocator.Error!RefinedTmResult {
    const AlignPair = @import("align_sw.zig").AlignPair;
    const m = q_ca.len;
    const n = t_ca.len;
    if (m == 0 or n == 0) {
        return .{
            .tm = try computeTmScoreForPairs(allocator, &.{}, &.{}, m, n),
            .pairs = try allocator.alloc(AlignPair, 0),
        };
    }

    const d0_q = d0ForLength(m);
    const d0_t = d0ForLength(n);
    const d0_q_sq = d0_q * d0_q;
    const d0_t_sq = d0_t * d0_t;
    const d0_ref = d0ForLength(@min(m, n));
    const d0_ref_sq = d0_ref * d0_ref;

    const stride = n + 1;
    const dp = try allocator.alloc(f32, (m + 1) * stride);
    defer allocator.free(dp);
    const bt = try allocator.alloc(u8, (m + 1) * stride);
    defer allocator.free(bt);

    var pair_q = try allocator.alloc(geom.Vec3, @min(m, n));
    defer allocator.free(pair_q);
    var pair_t = try allocator.alloc(geom.Vec3, @min(m, n));
    defer allocator.free(pair_t);
    var cur_pairs = try allocator.alloc(AlignPair, if (keep_pairs) @min(m, n) else 0);
    defer allocator.free(cur_pairs);
    var best_pairs = try allocator.alloc(AlignPair, if (keep_pairs) @min(m, n) else 0);
    errdefer allocator.free(best_pairs);
    var best_k: usize = 0;

    var q_rot = try allocator.alloc(geom.Vec3, m);
    defer allocator.free(q_rot);
    var tmp_q = try allocator.alloc(geom.Vec3, @min(m, n));
    defer allocator.free(tmp_q);
    var tmp_t = try allocator.alloc(geom.Vec3, @min(m, n));
    defer allocator.free(tmp_t);

    var cur_tf = init_tf;
    var best_res: TmResult = .{
        .tm_query = 0,
        .tm_target = 0,
        .tm_max = 0,
        .rmsd = 0,
        .aln_len = 0,
        .n_within_5a = 0,
        .transform = init_tf,
    };

    const gap: f32 = -0.6;
    for (0..max_iters) |_| {
        for (q_ca, 0..) |qp, i| q_rot[i] = cur_tf.apply(qp);

        @memset(dp[0..stride], 0);
        for (0..m + 1) |i| {
            dp[i * stride] = 0;
            bt[i * stride] = 0;
        }
        @memset(bt[0..stride], 0);

        for (1..m + 1) |i| {
            const qi = q_rot[i - 1];
            const row = i * stride;
            const prev_row = (i - 1) * stride;
            for (1..n + 1) |j| {
                const d2 = qi.distSq(t_ca[j - 1]);
                const sim: f32 = @floatCast(1.0 / (1.0 + d2 / d0_ref_sq));
                const diag = dp[prev_row + j - 1] + sim;
                const up = dp[prev_row + j] + gap;
                const left = dp[row + j - 1] + gap;
                if (diag >= up and diag >= left) {
                    dp[row + j] = diag;
                    bt[row + j] = 1;
                } else if (up >= left) {
                    dp[row + j] = up;
                    bt[row + j] = 2;
                } else {
                    dp[row + j] = left;
                    bt[row + j] = 3;
                }
            }
        }

        // Traceback aligned pairs.
        var k: usize = 0;
        var i: usize = m;
        var j: usize = n;
        while (i > 0 and j > 0) {
            const dir = bt[i * stride + j];
            if (dir == 1) {
                pair_q[k] = q_ca[i - 1];
                pair_t[k] = t_ca[j - 1];
                if (keep_pairs) cur_pairs[k] = .{ .q_idx = @intCast(i - 1), .t_idx = @intCast(j - 1) };
                k += 1;
                i -= 1;
                j -= 1;
            } else if (dir == 2) {
                i -= 1;
            } else if (dir == 3) {
                j -= 1;
            } else break;
        }
        if (k < 3) break;

        // Score using pairs within 2 * d0_ref for refinement stability, else all k pairs.
        var kept: usize = 0;
        const cut_sq = (d0_ref * 2.0) * (d0_ref * 2.0);
        for (0..k) |idx| {
            if (cur_tf.apply(pair_q[idx]).distSq(pair_t[idx]) <= cut_sq) {
                kept += 1;
            }
        }

        const next_tf = if (kept >= 4) blk: {
            var c: usize = 0;
            for (0..k) |idx| {
                if (cur_tf.apply(pair_q[idx]).distSq(pair_t[idx]) <= cut_sq) {
                    tmp_q[c] = pair_q[idx];
                    tmp_t[c] = pair_t[idx];
                    c += 1;
                }
            }
            break :blk geom.kabsch(tmp_q[0..c], tmp_t[0..c]) catch break;
        } else geom.kabsch(pair_q[0..k], pair_t[0..k]) catch break;

        const sq = scoreCorrespondence(pair_q[0..k], pair_t[0..k], next_tf, d0_q_sq);
        const st = scoreCorrespondence(pair_q[0..k], pair_t[0..k], next_tf, d0_t_sq);
        const tm_q = sq / @as(f64, @floatFromInt(m));
        const tm_t = st / @as(f64, @floatFromInt(n));
        const tm_max = @max(tm_q, tm_t);

        var n5: usize = 0;
        var rmsd_sq: f64 = 0.0;
        for (0..k) |idx| {
            const d2 = next_tf.apply(pair_q[idx]).distSq(pair_t[idx]);
            rmsd_sq += d2;
            if (d2 <= 25.0) n5 += 1;
        }

        if (tm_max >= best_res.tm_max) {
            best_res = .{
                .tm_query = tm_q,
                .tm_target = tm_t,
                .tm_max = tm_max,
                .rmsd = @sqrt(rmsd_sq / @as(f64, @floatFromInt(k))),
                .aln_len = k,
                .n_within_5a = n5,
                .transform = next_tf,
            };
            if (keep_pairs) {
                @memcpy(best_pairs[0..k], cur_pairs[0..k]);
                best_k = k;
            }
        }
        cur_tf = next_tf;
    }

    if (keep_pairs) {
        std.mem.reverse(AlignPair, best_pairs[0..best_k]);
        const shrunk = try allocator.alloc(AlignPair, best_k);
        @memcpy(shrunk, best_pairs[0..best_k]);
        allocator.free(best_pairs);
        return .{ .tm = best_res, .pairs = shrunk };
    }
    allocator.free(best_pairs);
    return .{ .tm = best_res, .pairs = &.{} };
}

test "self TM-score is 1.0 and rigid rotation recovers TM-score 1.0" {
    const alloc = std.testing.allocator;
    var q: [40]geom.Vec3 = undefined;
    var t: [40]geom.Vec3 = undefined;
    for (0..40) |i| {
        const fi: f64 = @floatFromInt(i);
        q[i] = .{
            .x = 1.5 * @cos(fi * 0.4),
            .y = 1.5 * @sin(fi * 0.4),
            .z = fi * 1.5,
        };
        // Rotate 90 deg around Z and translate by (10, -5, 3).
        t[i] = .{
            .x = -q[i].y + 10.0,
            .y = q[i].x - 5.0,
            .z = q[i].z + 3.0,
        };
    }
    const res = try computeTmScoreForPairs(alloc, &q, &t, q.len, t.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.tm_query, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), res.tm_target, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), res.rmsd, 1e-6);
    try std.testing.expectEqual(@as(usize, 40), res.n_within_5a);
}
