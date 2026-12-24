//! Exact Foldseek 3Di structural alphabet encoder.
//!
//! Mirrors upstream `steineggerlab/foldseek` `lib/3di/structureto3di.cpp` & `.h`:
//!   1. Replace missing CB positions via tetrahedral approximation (`d = 1.5336 A`).
//!   2. Compute virtual interaction center via two Rodrigues rotations
//!      (`alpha = 270 deg`, `beta = 0 deg`, `d = 2.0`, `PI = 3.14159265359`).
//!   3. For each interior residue `i` in `1..len-2`, select the closest valid
//!      interior partner `j != i` in virtual-center Euclidean distance.
//!   4. Compute the 10-element conformational descriptor in `f64` from CA vectors
//!      around `(i-1, i, i+1)` and `(j-1, j, j+1)`.
//!   5. Cast descriptor to `f32`, evaluate the 3-layer Dense MLP
//!      (`10->10 ReLU -> 10->10 ReLU -> 10->2 Linear`) with exact weights from
//!      `data/encoder_weights_3di.kerasify`, cast 2D embedding back to `f64`.
//!   6. Assign nearest centroid among the 20 Voronoi codebook vectors
//!      (`ACDEFGHIKLMNPQRSTVWY`). Invalid/masked/terminal residues receive
//!      `INVALID_STATE = 2` (`'D'`, coil) to match Foldseek and `mini3di` exactly,
//!      or `'X'` when `Options.mask_x = true`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const model_params = @import("model_params.zig");
const matrices = @import("matrices.zig");

pub const centroid_count: usize = model_params.centroid_count;
pub const feature_count: usize = model_params.feature_count;
pub const embedding_dim: usize = model_params.embedding_dim;
pub const EncoderWeights = model_params.EncoderWeights;

/// Upstream Foldseek `Alphabet3Di::INVALID_STATE` (`2` -> `'D'`, coil state).
pub const invalid_state: u8 = 2;
pub const distance_alpha_beta: f64 = 1.5336;
/// Exact constant from upstream `structureto3di.h` (intentionally not `std.math.pi`).
pub const foldseek_pi: f64 = 3.14159265359;
pub const virtual_center_alpha_deg: f64 = 270.0;
pub const virtual_center_beta_deg: f64 = 0.0;
pub const virtual_center_d: f64 = 2.0;

pub const Vec3 = struct {
    x: f64,
    y: f64,
    z: f64,

    pub const nan: Vec3 = .{
        .x = std.math.nan(f64),
        .y = std.math.nan(f64),
        .z = std.math.nan(f64),
    };

    pub inline fn isMissing(self: Vec3) bool {
        return std.math.isNan(self.x);
    }

    inline fn add(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
    }

    inline fn sub(a: Vec3, b: Vec3) Vec3 {
        return .{ .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }

    inline fn scale(a: Vec3, f: f64) Vec3 {
        return .{ .x = a.x * f, .y = a.y * f, .z = a.z * f };
    }

    inline fn dot(a: Vec3, b: Vec3) f64 {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    inline fn cross(a: Vec3, b: Vec3) Vec3 {
        return .{
            .x = a.y * b.z - a.z * b.y,
            .y = a.z * b.x - a.x * b.z,
            .z = a.x * b.y - a.y * b.x,
        };
    }

    inline fn norm(a: Vec3) Vec3 {
        const len = @sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
        return .{ .x = a.x / len, .y = a.y / len, .z = a.z / len };
    }

    inline fn dist(a: Vec3, b: Vec3) f64 {
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dz = a.z - b.z;
        return @sqrt(dx * dx + dy * dy + dz * dz);
    }
};

pub const Options = struct {
    /// Emit `'X'` (index 20) instead of Foldseek's `INVALID_STATE = 2` (`'D'`).
    mask_x: bool = false,
    /// Lowercase tokens where CA B-factor / pLDDT is below this threshold (0 disables).
    mask_bfactor_threshold: f32 = 0.0,
};

pub const EncodedChain = struct {
    /// State indices `0..19` (or `20` for `'X'` when `mask_x = true`).
    states: []u8,
    /// ASCII 3Di sequence (`ACDEFGHIKLMNPQRSTVWY`, or `'X'`, lowercased if below B-factor mask).
    chars: []u8,
    /// Validity mask after partner lookup & 6-residue neighborhood check.
    valid_mask: []bool,

    pub fn deinit(self: *EncodedChain, allocator: Allocator) void {
        allocator.free(self.states);
        allocator.free(self.chars);
        allocator.free(self.valid_mask);
        self.* = undefined;
    }
};

fn approxCBetaPosition(ca: Vec3, n: Vec3, c: Vec3) Vec3 {
    const v1 = Vec3.norm(Vec3.sub(c, ca));
    const v2 = Vec3.norm(Vec3.sub(n, ca));

    const b1 = Vec3.add(v2, Vec3.scale(v1, 1.0 / 3.0));
    const b2 = Vec3.cross(v1, b1);

    const unit1 = Vec3.norm(b1);
    const unit2 = Vec3.norm(b2);

    const v4 = Vec3.add(
        Vec3.scale(v1, -1.0 / 3.0),
        Vec3.scale(
            Vec3.sub(
                Vec3.scale(unit1, -0.5),
                Vec3.scale(unit2, @sqrt(3.0) / 2.0),
            ),
            @sqrt(8.0) / 3.0,
        ),
    );
    return Vec3.add(ca, Vec3.scale(v4, distance_alpha_beta));
}

inline fn degToRad(deg: f64) f64 {
    return (deg / 180.0) * foldseek_pi;
}

fn calcVirtualCenter(ca: Vec3, cb: Vec3, n: Vec3, alpha_deg: f64, beta_deg: f64, d: f64) Vec3 {
    const alpha = degToRad(alpha_deg);
    const beta = degToRad(beta_deg);

    var v = Vec3.sub(cb, ca);

    // Rotation 1: in CA-N-CB plane around CA.
    const a = Vec3.sub(cb, ca);
    const b = Vec3.sub(n, ca);
    var k = Vec3.norm(Vec3.cross(a, b));
    const ca1 = @cos(alpha);
    const sa1 = @sin(alpha);
    v = Vec3.add(
        Vec3.add(Vec3.scale(v, ca1), Vec3.scale(Vec3.cross(k, v), sa1)),
        Vec3.scale(Vec3.scale(k, Vec3.dot(k, v)), 1.0 - ca1),
    );

    // Rotation 2: dihedral around CA-CB axis.
    k = Vec3.norm(Vec3.sub(cb, ca));
    const ca2 = @cos(beta);
    const sa2 = @sin(beta);
    v = Vec3.add(
        Vec3.add(Vec3.scale(v, ca2), Vec3.scale(Vec3.cross(k, v), sa2)),
        Vec3.scale(Vec3.scale(k, Vec3.dot(k, v)), 1.0 - ca2),
    );

    return Vec3.add(ca, Vec3.scale(v, d));
}

fn calcFeatures(ca: []const Vec3, i: usize, j: usize) [feature_count]f64 {
    const vec1 = Vec3.norm(Vec3.sub(ca[i], ca[i - 1]));
    const vec2 = Vec3.norm(Vec3.sub(ca[i + 1], ca[i]));
    const vec3 = Vec3.norm(Vec3.sub(ca[j], ca[j - 1]));
    const vec4 = Vec3.norm(Vec3.sub(ca[j + 1], ca[j]));
    const vec5 = Vec3.norm(Vec3.sub(ca[j], ca[i]));

    const diff: f64 = @floatFromInt(@as(isize, @intCast(j)) - @as(isize, @intCast(i)));
    const abs_diff = @abs(diff);

    return .{
        Vec3.dot(vec1, vec2),
        Vec3.dot(vec3, vec4),
        Vec3.dot(vec1, vec5),
        Vec3.dot(vec3, vec5),
        Vec3.dot(vec1, vec4),
        Vec3.dot(vec2, vec3),
        Vec3.dot(vec1, vec3),
        Vec3.dist(ca[i], ca[j]),
        std.math.copysign(@min(abs_diff, 4.0), diff),
        std.math.copysign(@log(abs_diff + 1.0), diff),
    };
}

/// Exact 3-layer kerasify Dense MLP (`10->10 ReLU -> 10->10 ReLU -> 10->2 Linear`)
/// preserving upstream `KerasLayerDense::Apply` accumulation order (`for i in 0..in, for j in 0..out`).
pub fn mlpForward(feat: [feature_count]f64, weights: *const EncoderWeights) [embedding_dim]f64 {
    var x0: [10]f32 = undefined;
    inline for (0..10) |i| x0[i] = @floatCast(feat[i]);

    var h1: [10]f32 = @splat(0.0);
    for (0..10) |i| {
        const xi = x0[i];
        for (0..10) |j| h1[j] += xi * weights.l0_w[i][j];
    }
    for (0..10) |j| {
        const v = h1[j] + weights.l0_b[j];
        h1[j] = if (v > 0.0) v else 0.0;
    }

    var h2: [10]f32 = @splat(0.0);
    for (0..10) |i| {
        const xi = h1[i];
        for (0..10) |j| h2[j] += xi * weights.l1_w[i][j];
    }
    for (0..10) |j| {
        const v = h2[j] + weights.l1_b[j];
        h2[j] = if (v > 0.0) v else 0.0;
    }

    var out: [2]f32 = @splat(0.0);
    for (0..10) |i| {
        const xi = h2[i];
        for (0..2) |j| out[j] += xi * weights.l2_w[i][j];
    }
    return .{
        @floatCast(out[0] + weights.l2_b[0]),
        @floatCast(out[1] + weights.l2_b[1]),
    };
}

fn discretize(emb: [embedding_dim]f64, centroids: *const [centroid_count][embedding_dim]f64) u8 {
    var best: u8 = invalid_state;
    var min_dist: f64 = std.math.inf(f64);
    for (centroids, 0..) |c, j| {
        const dx = emb[0] - c[0];
        const dy = emb[1] - c[1];
        const d2 = dx * dx + dy * dy;
        if (d2 < min_dist) {
            min_dist = d2;
            best = @intCast(j);
        }
    }
    return best;
}

/// Encode a single protein chain into Foldseek 3Di states.
/// Slices `ca`, `n`, `c`, `cb` must have identical length. Missing atoms use NaN coordinates.
/// If `bfactors` is non-null and `opts.mask_bfactor_threshold > 0`, residues below threshold
/// are lowercased in `chars`.
pub fn encodeChain(
    allocator: Allocator,
    ca: []const Vec3,
    n: []const Vec3,
    c: []const Vec3,
    cb: []const Vec3,
    bfactors: ?[]const f32,
    weights: *const EncoderWeights,
    opts: Options,
) Allocator.Error!EncodedChain {
    const len = ca.len;
    std.debug.assert(n.len == len and c.len == len and cb.len == len);

    const states = try allocator.alloc(u8, len);
    errdefer allocator.free(states);
    const chars = try allocator.alloc(u8, len);
    errdefer allocator.free(chars);
    const valid_mask = try allocator.alloc(bool, len);
    errdefer allocator.free(valid_mask);

    const fallback_state: u8 = if (opts.mask_x) matrices.unknown_idx else invalid_state;
    const fallback_char: u8 = if (opts.mask_x) 'X' else matrices.alphabet[invalid_state];

    if (len == 0) {
        return .{ .states = states, .chars = chars, .valid_mask = valid_mask };
    }
    if (len < 3) {
        @memset(states, fallback_state);
        @memset(chars, fallback_char);
        @memset(valid_mask, false);
        return .{ .states = states, .chars = chars, .valid_mask = valid_mask };
    }

    const vcenters = try allocator.alloc(Vec3, len);
    defer allocator.free(vcenters);
    const partner = try allocator.alloc(isize, len);
    defer allocator.free(partner);
    @memset(partner, -1);

    // Step 1 & 2: approximate missing CB and compute virtual centers + initial validity mask.
    for (0..len) |i| {
        if (ca[i].isMissing() or n[i].isMissing() or c[i].isMissing()) {
            valid_mask[i] = false;
            vcenters[i] = Vec3.nan;
        } else {
            const cb_pos = if (cb[i].isMissing()) approxCBetaPosition(ca[i], n[i], c[i]) else cb[i];
            vcenters[i] = calcVirtualCenter(
                ca[i],
                cb_pos,
                n[i],
                virtual_center_alpha_deg,
                virtual_center_beta_deg,
                virtual_center_d,
            );
            valid_mask[i] = true;
        }
    }

    // Step 3: nearest valid interior partner in virtual-center space.
    for (1..len - 1) |i| {
        var min_d: f64 = std.math.inf(f64);
        var best_j: isize = -1;
        for (1..len - 1) |j| {
            if (i != j and valid_mask[j]) {
                const d = Vec3.dist(vcenters[i], vcenters[j]);
                if (d < min_d) {
                    min_d = d;
                    best_j = @intCast(j);
                }
            }
        }
        partner[i] = best_j;
        if (best_j == -1) valid_mask[i] = false;
    }

    // Copy validity mask before checking 6-residue neighborhoods (matches upstream `maskCopy`).
    const mask_copy = try allocator.dupe(bool, valid_mask);
    defer allocator.free(mask_copy);

    valid_mask[0] = false;
    valid_mask[len - 1] = false;
    states[0] = fallback_state;
    chars[0] = fallback_char;
    states[len - 1] = fallback_state;
    chars[len - 1] = fallback_char;

    // Steps 4, 5, 6: descriptor -> MLP -> Voronoi centroid discretization.
    for (1..len - 1) |i| {
        const pj = partner[i];
        if (pj < 1 or pj >= @as(isize, @intCast(len - 1))) {
            valid_mask[i] = false;
            states[i] = fallback_state;
            chars[i] = fallback_char;
            continue;
        }
        const j: usize = @intCast(pj);
        if (mask_copy[i - 1] and mask_copy[i] and mask_copy[i + 1] and
            mask_copy[j - 1] and mask_copy[j] and mask_copy[j + 1])
        {
            const feat = calcFeatures(ca, i, j);
            const emb = mlpForward(feat, weights);
            const st = discretize(emb, &weights.centroids);
            states[i] = st;
            chars[i] = matrices.alphabet[st];
            valid_mask[i] = true;
        } else {
            valid_mask[i] = false;
            states[i] = fallback_state;
            chars[i] = fallback_char;
        }
    }

    if (opts.mask_bfactor_threshold > 0.0) {
        if (bfactors) |bf| {
            for (0..len) |i| {
                if (i < bf.len and bf[i] < opts.mask_bfactor_threshold) {
                    chars[i] = std.ascii.toLower(chars[i]);
                }
            }
        }
    }

    return .{ .states = states, .chars = chars, .valid_mask = valid_mask };
}

test "encodeChain handles short chains and mask_x option" {
    const alloc = std.testing.allocator;
    const ca = [_]Vec3{ .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 3.8, .y = 0, .z = 0 } };
    const n = [_]Vec3{ .{ .x = -1.2, .y = 0.8, .z = 0 }, .{ .x = 2.6, .y = 0.8, .z = 0 } };
    const c = [_]Vec3{ .{ .x = 1.2, .y = -0.8, .z = 0 }, .{ .x = 5.0, .y = -0.8, .z = 0 } };
    const cb = [_]Vec3{ Vec3.nan, Vec3.nan };

    const synth = model_params.syntheticTestParams();
    var e1 = try encodeChain(alloc, &ca, &n, &c, &cb, null, &synth.encoder, .{});
    defer e1.deinit(alloc);
    try std.testing.expectEqualStrings("DD", e1.chars);

    var e2 = try encodeChain(alloc, &ca, &n, &c, &cb, null, &synth.encoder, .{ .mask_x = true });
    defer e2.deinit(alloc);
    try std.testing.expectEqualStrings("XX", e2.chars);
}
