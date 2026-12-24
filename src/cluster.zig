//! Greedy / Linclust-style length-descending structural clustering over a `.z3di` DB.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const geom = commons.geom;
const db_mod = @import("db.zig");
const search_mod = @import("search.zig");
const align_sw = @import("align_sw.zig");

pub const ClusterOptions = struct {
    min_tm: f64 = 0.5,
    min_cov: f64 = 0.8,
    threads: usize = 0,
    scoring: align_sw.ScoringParams,
};

pub const ClusterMember = struct {
    rep_idx: usize,
    member_idx: usize,
    rep_name: []const u8,
    member_name: []const u8,
    tm_score: f64,
    rmsd: f64,
    cov: f64,
};

pub const ClusterResult = struct {
    num_clusters: usize,
    assignments: []ClusterMember,

    pub fn deinit(self: *ClusterResult, allocator: Allocator) void {
        allocator.free(self.assignments);
        self.* = undefined;
    }
};

/// Perform greedy length-descending structural clustering (representative-first):
/// for each unassigned entry (longest first), query the DB via spaced 3Di k-mers +
/// SIMD SW + exact TM-score and assign all unassigned neighbors meeting
/// `tm_max >= min_tm` and `min(q_cov, t_cov) >= min_cov` (bidirectional coverage).
pub fn clusterDatabase(
    allocator: Allocator,
    db: *const db_mod.Database,
    opts: ClusterOptions,
) !ClusterResult {
    const n = db.entryCount();
    if (n == 0) {
        return .{ .num_clusters = 0, .assignments = try allocator.alloc(ClusterMember, 0) };
    }

    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (0..n) |i| order[i] = i;

    std.mem.sort(usize, order, db, struct {
        fn lessThan(d: *const db_mod.Database, a: usize, b: usize) bool {
            const la = d.entries[a].len;
            const lb = d.entries[b].len;
            if (la != lb) return la > lb;
            return a < b;
        }
    }.lessThan);

    const assigned = try allocator.alloc(bool, n);
    defer allocator.free(assigned);
    @memset(assigned, false);

    var assignments: std.ArrayList(ClusterMember) = .empty;
    errdefer assignments.deinit(allocator);
    var num_clusters: usize = 0;

    for (order) |rep_idx| {
        if (assigned[rep_idx]) continue;
        assigned[rep_idx] = true;
        num_clusters += 1;

        try assignments.append(allocator, .{
            .rep_idx = rep_idx,
            .member_idx = rep_idx,
            .rep_name = db.entryName(rep_idx),
            .member_name = db.entryName(rep_idx),
            .tm_score = 1.0,
            .rmsd = 0.0,
            .cov = 1.0,
        });

        const q_aa = db.entryAa(rep_idx);
        const q_3di = db.entry3di(rep_idx);
        const q_ca_f32 = db.entryCa(rep_idx);
        const q_ca = try allocator.alloc(geom.Vec3, q_ca_f32.len);
        defer allocator.free(q_ca);
        for (q_ca_f32, 0..) |c, i| q_ca[i] = .{ .x = c[0], .y = c[1], .z = c[2] };

        var res = try search_mod.searchQuery(allocator, db, q_aa, q_3di, q_ca, .{
            .top_k = n,
            .min_tm = opts.min_tm,
            .threads = opts.threads,
            .max_candidates = @min(n, 128),
            .exhaustive = false,
            .refine_tm = true,
            .compute_lol = false,
            .skip_mask = assigned,
            .scoring = opts.scoring,
        });
        defer res.deinit(allocator);

        for (res.hits) |hit| {
            if (assigned[hit.target_idx]) continue;
            const cov = @min(hit.q_cov, hit.t_cov);
            if (hit.tm_max >= opts.min_tm and cov >= opts.min_cov) {
                assigned[hit.target_idx] = true;
                try assignments.append(allocator, .{
                    .rep_idx = rep_idx,
                    .member_idx = hit.target_idx,
                    .rep_name = db.entryName(rep_idx),
                    .member_name = hit.target_name,
                    .tm_score = hit.tm_max,
                    .rmsd = hit.rmsd,
                    .cov = cov,
                });
            }
        }
    }

    return .{
        .num_clusters = num_clusters,
        .assignments = try assignments.toOwnedSlice(allocator),
    };
}
