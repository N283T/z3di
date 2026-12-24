//! Multi-threaded 3Di search pipeline:
//!   1. Spaced 3Di k-mer (`11011`) prefilter (with optional `--exhaustive` bypass).
//!   2. Hybrid 3Di + AA Farrar SIMD Smith-Waterman scoring (`@Vector(8, i16)` -> NEON/SSE2).
//!   3. Parallelized Gotoh traceback + Karlin-Altschul bitscore & E-value.
//!   4. Exact Kabsch/Horn + Zhang-Skolnick TM-score, optional iterative TM-align refinement,
//!      and optional clean-room LoL-align local log-odds rescoring (`--rerank lol`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const geom = commons.geom;
const align_sw = @import("align_sw.zig");
const db_mod = @import("db.zig");
const tm_mod = @import("tm.zig");
const lol_mod = @import("lol.zig");

pub const RerankMode = enum {
    tm,
    lol,
};

pub const SearchOptions = struct {
    top_k: usize = 20,
    min_tm: f64 = 0.0,
    threads: usize = 0, // 0 = auto
    max_candidates: usize = 512,
    min_kmer_hits: u32 = 1,
    exhaustive: bool = false,
    refine_tm: bool = true,
    rerank: RerankMode = .tm,
    lol_mode: lol_mod.LolMode = .single,
    compute_lol: bool = true,
    /// Optional read-only mask of target indices to skip during shortlist traceback/TM refinement
    /// (used by `z3di cluster` to avoid recomputing already-assigned targets).
    skip_mask: ?[]const bool = null,
    scoring: align_sw.ScoringParams,
};

pub const SearchHit = struct {
    target_idx: usize,
    target_name: []const u8,
    q_len: usize,
    t_len: usize,
    sw_score: i32,
    bitscore: f64,
    evalue: f64,
    aa_id: f64,
    s3di_id: f64,
    aln_len: usize,
    q_cov: f64,
    t_cov: f64,
    tm_query: f64,
    tm_target: f64,
    tm_max: f64,
    rmsd: f64,
    lol_score: f64,
    lol_norm: f64,
    kmer_hits: u32,
};

pub const SearchStats = struct {
    db_entries: usize,
    db_residues: u64,
    prefilter_candidates: usize,
    sw_evaluated: usize,
    tm_evaluated: usize,
};

pub const SearchOutput = struct {
    hits: []SearchHit,
    stats: SearchStats,

    pub fn deinit(self: *SearchOutput, allocator: Allocator) void {
        allocator.free(self.hits);
        self.* = undefined;
    }
};

const Candidate = struct {
    entry_idx: u32,
    kmer_hits: u32,
    sw_score: i32 = 0,
};

/// Collect candidate target indices via spaced 3Di k-mer index lookup.
pub fn prefilter(
    allocator: Allocator,
    db: *const db_mod.Database,
    q_3di: []const u8,
    opts: SearchOptions,
) Allocator.Error![]Candidate {
    const n = db.entryCount();
    if (opts.exhaustive or n <= 64 or q_3di.len < align_sw.kmer_span) {
        const out = try allocator.alloc(Candidate, n);
        for (0..n) |i| out[i] = .{ .entry_idx = @intCast(i), .kmer_hits = 0 };
        return out;
    }

    const hit_counts = try allocator.alloc(u32, n);
    defer allocator.free(hit_counts);
    @memset(hit_counts, 0);

    const kmer_end = q_3di.len - align_sw.kmer_span + 1;
    // Skip super-high-frequency uninformative k-mers (e.g. long homopolymer helix/coil stretches).
    const max_bucket_freq: usize = @max(@as(usize, 500), n / 2);

    for (0..kmer_end) |pos| {
        const k = align_sw.encodeSpacedKmer(q_3di, pos) orelse continue;
        const postings = db.bucketPostings(k);
        if (postings.len == 0 or postings.len > max_bucket_freq) continue;
        for (postings) |p| {
            hit_counts[p.entry_idx] += 1;
        }
    }

    var cands: std.ArrayList(Candidate) = .empty;
    errdefer cands.deinit(allocator);
    for (hit_counts, 0..) |cnt, idx| {
        if (cnt >= opts.min_kmer_hits) {
            try cands.append(allocator, .{ .entry_idx = @intCast(idx), .kmer_hits = cnt });
        }
    }

    // If too few hits, return top entries exhaustively so remote/de-novo hits aren't dropped.
    if (cands.items.len == 0 and n <= 2048) {
        cands.clearRetainingCapacity();
        for (0..n) |i| {
            try cands.append(allocator, .{ .entry_idx = @intCast(i), .kmer_hits = 0 });
        }
        return cands.toOwnedSlice(allocator);
    }

    std.mem.sort(Candidate, cands.items, {}, struct {
        fn lessThan(_: void, a: Candidate, b: Candidate) bool {
            if (a.kmer_hits != b.kmer_hits) return a.kmer_hits > b.kmer_hits;
            return a.entry_idx < b.entry_idx;
        }
    }.lessThan);

    if (opts.max_candidates > 0 and cands.items.len > opts.max_candidates) {
        cands.shrinkRetainingCapacity(opts.max_candidates);
    }
    return cands.toOwnedSlice(allocator);
}

const SwWorkerCtx = struct {
    db: *const db_mod.Database,
    prof: *const align_sw.QueryProfile,
    cands: []Candidate,
    q_aa: []const u8,
    q_3di: []const u8,
    max_safe_i16: bool,
};

fn runSwSlice(ctx: *const SwWorkerCtx, start: usize, end: usize) void {
    const gpa = std.heap.page_allocator;
    var scratch = align_sw.SwScratch.init(gpa, ctx.prof.seg_len) catch return;
    defer scratch.deinit(gpa);

    for (start..end) |ci| {
        const idx = ctx.cands[ci].entry_idx;
        const t_aa = ctx.db.entryAa(idx);
        const t_3di = ctx.db.entry3di(idx);
        if (ctx.max_safe_i16 and t_aa.len < 500) {
            ctx.cands[ci].sw_score = align_sw.scoreSimd(ctx.prof, &scratch, t_aa, t_3di);
        } else {
            ctx.cands[ci].sw_score = align_sw.scoreScalar(ctx.q_aa, ctx.q_3di, t_aa, t_3di, ctx.prof.params, gpa) catch 0;
        }
    }
}

const ShortlistSlot = struct {
    hit: ?SearchHit = null,
    tm_evaluated: bool = false,
};

const ShortlistWorkerCtx = struct {
    db: *const db_mod.Database,
    cands: []const Candidate,
    slots: []ShortlistSlot,
    q_aa: []const u8,
    q_3di: []const u8,
    q_ca: []const geom.Vec3,
    opts: SearchOptions,
};

fn runShortlistSlice(ctx: *const ShortlistWorkerCtx, start: usize, end: usize) void {
    const gpa = std.heap.page_allocator;
    const q_len = ctx.q_aa.len;
    const opts = ctx.opts;
    const want_lol = opts.compute_lol or opts.rerank == .lol;

    for (start..end) |ci| {
        const cand = ctx.cands[ci];
        const t_idx = cand.entry_idx;
        if (opts.skip_mask) |mask| {
            if (t_idx < mask.len and mask[t_idx]) continue;
        }

        const t_aa = ctx.db.entryAa(t_idx);
        const t_3di = ctx.db.entry3di(t_idx);
        const t_ca_f32 = ctx.db.entryCa(t_idx);
        const t_len = t_aa.len;
        if (t_len == 0) continue;

        var aln = align_sw.alignTraceback(
            gpa,
            ctx.q_aa,
            ctx.q_3di,
            t_aa,
            t_3di,
            opts.scoring,
            ctx.db.header.total_residues,
        ) catch continue;
        defer aln.deinit(gpa);

        var tm_res: tm_mod.TmResult = .{
            .tm_query = 0,
            .tm_target = 0,
            .tm_max = 0,
            .rmsd = 0,
            .aln_len = aln.pairs.len,
            .n_within_5a = 0,
            .transform = .{
                .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
                .translation = geom.Vec3.zero,
                .rmsd = 0,
            },
        };
        var lol_res: lol_mod.LolResult = .{ .score = 0.0, .score_norm = 0.0, .n_anchors = 0, .n_positive = 0 };
        var did_tm = false;

        if (aln.pairs.len >= 3) {
            const p_q = gpa.alloc(geom.Vec3, aln.pairs.len) catch continue;
            defer gpa.free(p_q);
            const p_t = gpa.alloc(geom.Vec3, aln.pairs.len) catch continue;
            defer gpa.free(p_t);

            for (aln.pairs, 0..) |pr, k| {
                p_q[k] = ctx.q_ca[pr.q_idx];
                const tc = t_ca_f32[pr.t_idx];
                p_t[k] = .{ .x = tc[0], .y = tc[1], .z = tc[2] };
            }
            tm_res = tm_mod.computeTmScoreForPairs(gpa, p_q, p_t, q_len, t_len) catch continue;
            did_tm = true;

            var t_ca_all: ?[]geom.Vec3 = null;
            defer if (t_ca_all) |buf| gpa.free(buf);

            // Optional TM-align iterative DP refinement when chains are reasonably sized
            // and the seed alignment already shows plausible structural similarity.
            const refine_floor = @max(@as(f64, 0.30), opts.min_tm - 0.18);
            if (opts.refine_tm and q_len <= 800 and t_len <= 800 and tm_res.tm_max >= refine_floor) {
                const buf = gpa.alloc(geom.Vec3, t_len) catch null;
                if (buf) |b| {
                    t_ca_all = b;
                    for (t_ca_f32, 0..) |tc, i| {
                        b[i] = .{ .x = tc[0], .y = tc[1], .z = tc[2] };
                    }
                    if (want_lol) {
                        var ref_out = tm_mod.refineTmAlignWithPairs(gpa, ctx.q_ca, b, tm_res.transform, 4) catch null;
                        if (ref_out) |*ro| {
                            defer ro.deinit(gpa);
                            if (ro.tm.tm_max > tm_res.tm_max) {
                                tm_res = ro.tm;
                            }
                            if (ro.pairs.len >= 3) {
                                if (lol_mod.computeLolScore(gpa, ctx.q_ca, b, ro.pairs, 1)) |lr| {
                                    lol_res = lr;
                                } else |_| {}
                            }
                        }
                    } else {
                        if (tm_mod.refineTmAlign(gpa, ctx.q_ca, b, tm_res.transform, 4)) |refined| {
                            if (refined.tm_max > tm_res.tm_max) {
                                tm_res = refined;
                            }
                        } else |_| {}
                    }
                }
            }

            if (want_lol) {
                if (t_ca_all == null) {
                    const buf = gpa.alloc(geom.Vec3, t_len) catch null;
                    if (buf) |b| {
                        t_ca_all = b;
                        for (t_ca_f32, 0..) |tc, i| {
                            b[i] = .{ .x = tc[0], .y = tc[1], .z = tc[2] };
                        }
                    }
                }
                if (t_ca_all) |b| {
                    if (lol_mod.computeLolScore(gpa, ctx.q_ca, b, aln.pairs, 1)) |lr| {
                        if (lr.score_norm > lol_res.score_norm or lol_res.n_anchors == 0) {
                            lol_res = lr;
                        }
                    } else |_| {}
                }
            }
        }

        ctx.slots[ci].tm_evaluated = did_tm;
        if (tm_res.tm_max < opts.min_tm) continue;

        const pair_f: f64 = @floatFromInt(@max(aln.pairs.len, 1));
        const q_cov: f64 = @as(f64, @floatFromInt(aln.q_end - aln.q_start)) / @as(f64, @floatFromInt(q_len));
        const t_cov: f64 = @as(f64, @floatFromInt(aln.t_end - aln.t_start)) / @as(f64, @floatFromInt(t_len));

        ctx.slots[ci].hit = .{
            .target_idx = t_idx,
            .target_name = ctx.db.entryName(t_idx),
            .q_len = q_len,
            .t_len = t_len,
            .sw_score = aln.score,
            .bitscore = aln.bitscore,
            .evalue = aln.evalue,
            .aa_id = @as(f64, @floatFromInt(aln.aa_matches)) / pair_f,
            .s3di_id = @as(f64, @floatFromInt(aln.s3di_matches)) / pair_f,
            .aln_len = tm_res.aln_len,
            .q_cov = q_cov,
            .t_cov = t_cov,
            .tm_query = tm_res.tm_query,
            .tm_target = tm_res.tm_target,
            .tm_max = tm_res.tm_max,
            .rmsd = tm_res.rmsd,
            .lol_score = lol_res.score,
            .lol_norm = lol_res.score_norm,
            .kmer_hits = cand.kmer_hits,
        };
    }
}

pub fn searchQuery(
    allocator: Allocator,
    db: *const db_mod.Database,
    q_aa: []const u8,
    q_3di: []const u8,
    q_ca: []const geom.Vec3,
    opts: SearchOptions,
) !SearchOutput {
    const q_len = q_aa.len;
    std.debug.assert(q_3di.len == q_len and q_ca.len == q_len);

    const cands = try prefilter(allocator, db, q_3di, opts);
    defer allocator.free(cands);
    const n_cands = cands.len;

    if (n_cands == 0 or q_len == 0) {
        return .{
            .hits = try allocator.alloc(SearchHit, 0),
            .stats = .{
                .db_entries = db.entryCount(),
                .db_residues = db.header.total_residues,
                .prefilter_candidates = 0,
                .sw_evaluated = 0,
                .tm_evaluated = 0,
            },
        };
    }

    var prof = try align_sw.QueryProfile.init(allocator, q_aa, q_3di, opts.scoring);
    defer prof.deinit(allocator);

    // Check overflow safety for i16 SIMD lane scores.
    var max_sub: i32 = 0;
    for (0..21) |i| {
        for (0..21) |j| {
            const s: i32 = opts.scoring.saa[i][j] + opts.scoring.s3di[i][j];
            if (s > max_sub) max_sub = s;
        }
    }
    const max_safe_i16 = (@as(u64, q_len) * @as(u64, @intCast(@max(max_sub, 1)))) < 28000;

    const sw_ctx = SwWorkerCtx{
        .db = db,
        .prof = &prof,
        .cands = cands,
        .q_aa = q_aa,
        .q_3di = q_3di,
        .max_safe_i16 = max_safe_i16,
    };

    try commons.thread.parallelForRange(allocator, n_cands, .{
        .n_threads = opts.threads,
        .min_items_per_thread = 16,
    }, &sw_ctx, runSwSlice);

    // Sort candidates by SIMD SW score descending.
    std.mem.sort(Candidate, cands, {}, struct {
        fn lessThan(_: void, a: Candidate, b: Candidate) bool {
            if (a.sw_score != b.sw_score) return a.sw_score > b.sw_score;
            return a.entry_idx < b.entry_idx;
        }
    }.lessThan);

    // Parallel Gotoh traceback + exact Kabsch/TM-score + optional TM-align & LoL-align re-ranking.
    const shortlist = @min(n_cands, @max(opts.top_k * 4, 64));
    const slots = try allocator.alloc(ShortlistSlot, shortlist);
    defer allocator.free(slots);
    @memset(slots, .{});

    const sl_ctx = ShortlistWorkerCtx{
        .db = db,
        .cands = cands[0..shortlist],
        .slots = slots,
        .q_aa = q_aa,
        .q_3di = q_3di,
        .q_ca = q_ca,
        .opts = opts,
    };

    try commons.thread.parallelForRange(allocator, shortlist, .{
        .n_threads = opts.threads,
        .min_items_per_thread = 2,
    }, &sl_ctx, runShortlistSlice);

    var hits: std.ArrayList(SearchHit) = .empty;
    errdefer hits.deinit(allocator);
    var tm_eval: usize = 0;
    for (slots) |slot| {
        if (slot.tm_evaluated) tm_eval += 1;
        if (slot.hit) |h| {
            try hits.append(allocator, h);
        }
    }

    // Re-rank by TM-score or LoL-score descending, with deterministic tie-breakers.
    const SortCtx = struct {
        rerank: RerankMode,
        lol_mode: lol_mod.LolMode,
        fn lessThan(sc: @This(), a: SearchHit, b: SearchHit) bool {
            switch (sc.rerank) {
                .tm => {
                    if (@abs(a.tm_max - b.tm_max) > 1e-6) return a.tm_max > b.tm_max;
                    if (a.sw_score != b.sw_score) return a.sw_score > b.sw_score;
                    return a.target_idx < b.target_idx;
                },
                .lol => {
                    const la = if (sc.lol_mode == .multi) a.lol_score else a.lol_norm;
                    const lb = if (sc.lol_mode == .multi) b.lol_score else b.lol_norm;
                    if (@abs(la - lb) > 1e-6) return la > lb;
                    if (@abs(a.tm_max - b.tm_max) > 1e-6) return a.tm_max > b.tm_max;
                    if (a.sw_score != b.sw_score) return a.sw_score > b.sw_score;
                    return a.target_idx < b.target_idx;
                },
            }
        }
    };
    std.mem.sort(SearchHit, hits.items, SortCtx{ .rerank = opts.rerank, .lol_mode = opts.lol_mode }, SortCtx.lessThan);

    if (opts.top_k > 0 and hits.items.len > opts.top_k) {
        hits.shrinkRetainingCapacity(opts.top_k);
    }

    return .{
        .hits = try hits.toOwnedSlice(allocator),
        .stats = .{
            .db_entries = db.entryCount(),
            .db_residues = db.header.total_residues,
            .prefilter_candidates = n_cands,
            .sw_evaluated = n_cands,
            .tm_evaluated = tm_eval,
        },
    };
}
