//! Runtime loader for Foldseek 3Di encoder weights, Voronoi centroids, and
//! substitution matrix (`encoder_weights_3di.kerasify`, `mat3di.out`, and
//! `structureto3di.h` or plain `centroids.txt`).
//!
//! No Foldseek model parameters are bundled in this MIT repository. Users fetch
//! upstream files at runtime via `z3di fetch-weights` or supply `--weights-dir`
//! (or set `Z3DI_WEIGHTS_DIR`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const matrices = @import("matrices.zig");

pub const centroid_count: usize = 20;
pub const feature_count: usize = 10;
pub const embedding_dim: usize = 2;

pub const EncoderWeights = struct {
    l0_w: [10][10]f32,
    l0_b: [10]f32,
    l1_w: [10][10]f32,
    l1_b: [10]f32,
    l2_w: [10][2]f32,
    l2_b: [2]f32,
    centroids: [centroid_count][embedding_dim]f64,
};

pub const SubMatrix3Di = struct {
    mat: [21][21]i8,
    lambda: f64,
    background: [21]f64,
};

pub const ModelParams = struct {
    encoder: EncoderWeights,
    sub: SubMatrix3Di,
};

pub const LayerWeights = struct {
    l0_w: [10][10]f32,
    l0_b: [10]f32,
    l1_w: [10][10]f32,
    l1_b: [10]f32,
    l2_w: [10][2]f32,
    l2_b: [2]f32,
};

fn readU32Le(bytes: []const u8, off: *usize) !u32 {
    if (off.* + 4 > bytes.len) return error.TruncatedKerasify;
    const v = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return v;
}

fn readF32Le(bytes: []const u8, off: *usize) !f32 {
    const bits = try readU32Le(bytes, off);
    return @bitCast(bits);
}

fn readDenseLayer(
    bytes: []const u8,
    off: *usize,
    comptime in_dim: usize,
    comptime out_dim: usize,
    expected_act: u32,
    out_w: *[in_dim][out_dim]f32,
    out_b: *[out_dim]f32,
) !void {
    const layer_type = try readU32Le(bytes, off);
    if (layer_type != 1) return error.InvalidKerasifyLayerType;
    const rows = try readU32Le(bytes, off);
    const cols = try readU32Le(bytes, off);
    const b_len = try readU32Le(bytes, off);
    if (rows != in_dim or cols != out_dim or b_len != out_dim) return error.InvalidKerasifyShape;

    for (0..in_dim) |i| {
        for (0..out_dim) |j| {
            out_w[i][j] = try readF32Le(bytes, off);
        }
    }
    for (0..out_dim) |j| {
        out_b[j] = try readF32Le(bytes, off);
    }
    const act = try readU32Le(bytes, off);
    if (act != expected_act) return error.InvalidKerasifyActivation;
}

/// Parse little-endian kerasify binary weights (`encoder_weights_3di.kerasify`,
/// Dense 10->10 ReLU -> Dense 10->10 ReLU -> Dense 10->2 Linear).
pub fn parseKerasify(bytes: []const u8) !LayerWeights {
    var off: usize = 0;
    const n_layers = try readU32Le(bytes, &off);
    if (n_layers != 3) return error.InvalidKerasifyLayerCount;

    var lw: LayerWeights = undefined;
    try readDenseLayer(bytes, &off, 10, 10, 2, &lw.l0_w, &lw.l0_b);
    try readDenseLayer(bytes, &off, 10, 10, 2, &lw.l1_w, &lw.l1_b);
    try readDenseLayer(bytes, &off, 10, 2, 1, &lw.l2_w, &lw.l2_b);
    if (off != bytes.len) return error.TrailingKerasifyBytes;
    return lw;
}

/// Parse Foldseek `mat3di.out` text into a 21x21 substitution matrix mapped to
/// `matrices.alphabet` (`ACDEFGHIKLMNPQRSTVWYX`).
pub fn parseMat3di(text: []const u8) !SubMatrix3Di {
    var res = SubMatrix3Di{
        .mat = std.mem.zeroes([21][21]i8),
        .lambda = 0.35,
        .background = @splat(0.05),
    };
    res.background[20] = 1e-5;

    var col_map: [21]u8 = undefined;
    var has_header = false;
    var rows_parsed: usize = 0;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;

        if (line[0] == '#') {
            if (std.mem.indexOf(u8, line, "Lambda") != null) {
                if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                    const val_s = std.mem.trim(u8, line[colon + 1 ..], " \t");
                    res.lambda = std.fmt.parseFloat(f64, val_s) catch return error.InvalidMat3diLambda;
                }
            } else if (std.mem.indexOf(u8, line, "Background") != null) {
                if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                    var it = std.mem.tokenizeAny(u8, line[colon + 1 ..], " \t");
                    var bi: usize = 0;
                    while (it.next()) |tok| : (bi += 1) {
                        if (bi >= 21) break;
                        res.background[bi] = std.fmt.parseFloat(f64, tok) catch return error.InvalidMat3diBackground;
                    }
                }
            }
            continue;
        }

        if (!has_header) {
            var it = std.mem.tokenizeAny(u8, line, " \t");
            var ci: usize = 0;
            while (it.next()) |tok| {
                if (tok.len != 1) return error.InvalidMat3diHeader;
                if (ci >= 21) return error.InvalidMat3diHeader;
                col_map[ci] = matrices.encodeChar(tok[0]);
                ci += 1;
            }
            if (ci != 21) return error.InvalidMat3diHeader;
            has_header = true;
            continue;
        }

        var it = std.mem.tokenizeAny(u8, line, " \t");
        const row_tok = it.next() orelse continue;
        if (row_tok.len != 1) return error.InvalidMat3diRow;
        const r_idx = matrices.encodeChar(row_tok[0]);
        var ci: usize = 0;
        while (it.next()) |tok| {
            if (ci >= 21) return error.InvalidMat3diRow;
            const v = std.fmt.parseInt(i8, tok, 10) catch return error.InvalidMat3diValue;
            res.mat[r_idx][col_map[ci]] = v;
            ci += 1;
        }
        if (ci != 21) return error.InvalidMat3diRow;
        rows_parsed += 1;
    }

    if (!has_header or rows_parsed != 21) return error.IncompleteMat3di;
    return res;
}

/// Parse 20 Voronoi 2D centroids from either upstream Foldseek `structureto3di.h`
/// (`centroids[CENTROID_CNT][EMBEDDING_DIM] = { { x, y }, ... };`) or a plain
/// 20-line text file (`x y` per line, `#` comments allowed).
pub fn parseCentroids(text: []const u8) ![centroid_count][embedding_dim]f64 {
    var out: [centroid_count][embedding_dim]f64 = undefined;

    if (std.mem.indexOf(u8, text, "centroids[")) |pos| {
        const eq = std.mem.indexOfPos(u8, text, pos, "=") orelse return error.InvalidCentroidsHeader;
        const open = std.mem.indexOfPos(u8, text, eq, "{") orelse return error.InvalidCentroidsHeader;
        var cursor = open + 1;
        var idx: usize = 0;
        while (idx < centroid_count) : (idx += 1) {
            const p_open = std.mem.indexOfPos(u8, text, cursor, "{") orelse return error.IncompleteCentroids;
            const p_close = std.mem.indexOfPos(u8, text, p_open + 1, "}") orelse return error.IncompleteCentroids;
            const inner = text[p_open + 1 .. p_close];
            var it = std.mem.tokenizeAny(u8, inner, ", \t\r\n");
            const x_s = it.next() orelse return error.IncompleteCentroids;
            const y_s = it.next() orelse return error.IncompleteCentroids;
            out[idx][0] = std.fmt.parseFloat(f64, x_s) catch return error.InvalidCentroidValue;
            out[idx][1] = std.fmt.parseFloat(f64, y_s) catch return error.InvalidCentroidValue;
            cursor = p_close + 1;
        }
        return out;
    }

    // Plain-text fallback: 20 lines of `x y`.
    var idx: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (idx >= centroid_count) break;
        var it = std.mem.tokenizeAny(u8, line, ", \t");
        const x_s = it.next() orelse return error.InvalidCentroidValue;
        const y_s = it.next() orelse return error.InvalidCentroidValue;
        out[idx][0] = std.fmt.parseFloat(f64, x_s) catch return error.InvalidCentroidValue;
        out[idx][1] = std.fmt.parseFloat(f64, y_s) catch return error.InvalidCentroidValue;
        idx += 1;
    }
    if (idx != centroid_count) return error.IncompleteCentroids;
    return out;
}

/// Resolve the default weights directory (`$Z3DI_WEIGHTS_DIR`, or `$HOME/.cache/z3di/weights`).
pub fn defaultWeightsDir(allocator: Allocator, environ: *const std.process.Environ.Map) ![]u8 {
    if (environ.get("Z3DI_WEIGHTS_DIR")) |dir| {
        if (dir.len > 0) return allocator.dupe(u8, dir);
    }
    const home = environ.get("HOME") orelse return error.NoHomeDir;
    return std.fs.path.join(allocator, &.{ home, ".cache", "z3di", "weights" });
}

/// Load `encoder_weights_3di.kerasify`, `mat3di.out`, and `structureto3di.h`
/// (or `centroids.txt`) from `dir_path`.
pub fn loadFromDir(allocator: Allocator, io: std.Io, dir_path: []const u8) !ModelParams {
    const k_path = try std.fs.path.join(allocator, &.{ dir_path, "encoder_weights_3di.kerasify" });
    defer allocator.free(k_path);
    const m_path = try std.fs.path.join(allocator, &.{ dir_path, "mat3di.out" });
    defer allocator.free(m_path);
    const h_path = try std.fs.path.join(allocator, &.{ dir_path, "structureto3di.h" });
    defer allocator.free(h_path);
    const c_path = try std.fs.path.join(allocator, &.{ dir_path, "centroids.txt" });
    defer allocator.free(c_path);

    const k_bytes = try std.Io.Dir.cwd().readFileAlloc(io, k_path, allocator, .limited(1 * 1024 * 1024));
    defer allocator.free(k_bytes);
    const lw = try parseKerasify(k_bytes);

    const m_bytes = try std.Io.Dir.cwd().readFileAlloc(io, m_path, allocator, .limited(1 * 1024 * 1024));
    defer allocator.free(m_bytes);
    const sub = try parseMat3di(m_bytes);

    const c_bytes = std.Io.Dir.cwd().readFileAlloc(io, h_path, allocator, .limited(1 * 1024 * 1024)) catch
        try std.Io.Dir.cwd().readFileAlloc(io, c_path, allocator, .limited(1 * 1024 * 1024));
    defer allocator.free(c_bytes);
    const centroids = try parseCentroids(c_bytes);

    return .{
        .encoder = .{
            .l0_w = lw.l0_w,
            .l0_b = lw.l0_b,
            .l1_w = lw.l1_w,
            .l1_b = lw.l1_b,
            .l2_w = lw.l2_w,
            .l2_b = lw.l2_b,
            .centroids = centroids,
        },
        .sub = sub,
    };
}

/// Deterministic synthetic parameters for offline unit tests (zero Foldseek data).
pub fn syntheticTestParams() ModelParams {
    var l0_w: [10][10]f32 = std.mem.zeroes([10][10]f32);
    var l1_w: [10][10]f32 = std.mem.zeroes([10][10]f32);
    var l2_w: [10][2]f32 = std.mem.zeroes([10][2]f32);
    for (0..10) |i| {
        l0_w[i][i] = 0.5;
        l1_w[i][i] = 0.5;
        l2_w[i][i % 2] = if (i % 2 == 0) 0.25 else -0.25;
    }

    var centroids: [centroid_count][embedding_dim]f64 = undefined;
    for (0..centroid_count) |i| {
        const angle = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(centroid_count));
        const r: f64 = if (i % 2 == 0) 1.0 else 2.0;
        centroids[i] = .{ r * @cos(angle), r * @sin(angle) };
    }

    var mat: [21][21]i8 = undefined;
    for (0..21) |i| {
        for (0..21) |j| {
            if (i == 20 or j == 20) {
                mat[i][j] = 0;
            } else if (i == j) {
                mat[i][j] = 6;
            } else {
                mat[i][j] = -2;
            }
        }
    }

    var bg: [21]f64 = @splat(0.05);
    bg[20] = 1e-5;

    return .{
        .encoder = .{
            .l0_w = l0_w,
            .l0_b = @splat(0.1),
            .l1_w = l1_w,
            .l1_b = @splat(0.0),
            .l2_w = l2_w,
            .l2_b = @splat(0.0),
            .centroids = centroids,
        },
        .sub = .{
            .mat = mat,
            .lambda = 0.35,
            .background = bg,
        },
    };
}

fn appendU32Le(list: *std.ArrayList(u8), alloc: Allocator, v: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    try list.appendSlice(alloc, &buf);
}

fn appendF32Le(list: *std.ArrayList(u8), alloc: Allocator, v: f32) !void {
    try appendU32Le(list, alloc, @bitCast(v));
}

test "parseKerasify round-trips synthetic 3-layer dense weights" {
    const alloc = std.testing.allocator;
    const synth = syntheticTestParams().encoder;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    try appendU32Le(&buf, alloc, 3);

    // Layer 0
    try appendU32Le(&buf, alloc, 1);
    try appendU32Le(&buf, alloc, 10);
    try appendU32Le(&buf, alloc, 10);
    try appendU32Le(&buf, alloc, 10);
    for (0..10) |i| for (0..10) |j| try appendF32Le(&buf, alloc, synth.l0_w[i][j]);
    for (0..10) |j| try appendF32Le(&buf, alloc, synth.l0_b[j]);
    try appendU32Le(&buf, alloc, 2);

    // Layer 1
    try appendU32Le(&buf, alloc, 1);
    try appendU32Le(&buf, alloc, 10);
    try appendU32Le(&buf, alloc, 10);
    try appendU32Le(&buf, alloc, 10);
    for (0..10) |i| for (0..10) |j| try appendF32Le(&buf, alloc, synth.l1_w[i][j]);
    for (0..10) |j| try appendF32Le(&buf, alloc, synth.l1_b[j]);
    try appendU32Le(&buf, alloc, 2);

    // Layer 2
    try appendU32Le(&buf, alloc, 1);
    try appendU32Le(&buf, alloc, 10);
    try appendU32Le(&buf, alloc, 2);
    try appendU32Le(&buf, alloc, 2);
    for (0..10) |i| for (0..2) |j| try appendF32Le(&buf, alloc, synth.l2_w[i][j]);
    for (0..2) |j| try appendF32Le(&buf, alloc, synth.l2_b[j]);
    try appendU32Le(&buf, alloc, 1);

    try std.testing.expectEqual(@as(usize, 1032), buf.items.len);
    const parsed = try parseKerasify(buf.items);
    try std.testing.expectEqual(synth.l0_w[0][0], parsed.l0_w[0][0]);
    try std.testing.expectEqual(synth.l0_b[0], parsed.l0_b[0]);
    try std.testing.expectEqual(synth.l2_w[1][1], parsed.l2_w[1][1]);
}

test "parseCentroids supports C header and plain text formats" {
    const header =
        \\const double centroids[CENTROID_CNT][EMBEDDING_DIM] = {
        \\  { 0.0, 1.0 }, { 1.0, 0.0 }, { 2.0, 0.0 }, { 3.0, 0.0 }, { 4.0, 0.0 },
        \\  { 5.0, 0.0 }, { 6.0, 0.0 }, { 7.0, 0.0 }, { 8.0, 0.0 }, { 9.0, 0.0 },
        \\  { 10.0, 0.0 }, { 11.0, 0.0 }, { 12.0, 0.0 }, { 13.0, 0.0 }, { 14.0, 0.0 },
        \\  { 15.0, 0.0 }, { 16.0, 0.0 }, { 17.0, 0.0 }, { 18.0, 0.0 }, { 19.0, -1.5 },
        \\};
    ;
    const ch = try parseCentroids(header);
    try std.testing.expectEqual(@as(f64, 1.0), ch[0][1]);
    try std.testing.expectEqual(@as(f64, -1.5), ch[19][1]);

    const plain =
        \\# synthetic centroids
        \\0.0 1.0
        \\1.0 0.0
        \\2.0 0.0
        \\3.0 0.0
        \\4.0 0.0
        \\5.0 0.0
        \\6.0 0.0
        \\7.0 0.0
        \\8.0 0.0
        \\9.0 0.0
        \\10.0 0.0
        \\11.0 0.0
        \\12.0 0.0
        \\13.0 0.0
        \\14.0 0.0
        \\15.0 0.0
        \\16.0 0.0
        \\17.0 0.0
        \\18.0 0.0
        \\19.0 -1.5
    ;
    const cp = try parseCentroids(plain);
    try std.testing.expectEqual(ch[0][1], cp[0][1]);
    try std.testing.expectEqual(ch[19][1], cp[19][1]);
}

test "parseMat3di parses header, lambda, background, and rows" {
    const alloc = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    try buf.appendSlice(alloc, "# Synthetic\n# Background: ");
    for (0..21) |_| try buf.appendSlice(alloc, "0.05 ");
    try buf.appendSlice(alloc, "\n# Lambda: 0.42\n");
    for (matrices.alphabet) |c| {
        try buf.append(alloc, c);
        try buf.append(alloc, ' ');
    }
    try buf.append(alloc, '\n');
    for (matrices.alphabet, 0..) |c, i| {
        try buf.append(alloc, c);
        try buf.append(alloc, ' ');
        for (0..21) |j| {
            const v: i8 = if (i == 20 or j == 20) 0 else if (i == j) 5 else -1;
            var tmp: [8]u8 = undefined;
            const s = try std.fmt.bufPrint(&tmp, "{d} ", .{v});
            try buf.appendSlice(alloc, s);
        }
        try buf.append(alloc, '\n');
    }
    const parsed = try parseMat3di(buf.items);
    try std.testing.expectApproxEqAbs(@as(f64, 0.42), parsed.lambda, 1e-9);
    try std.testing.expectEqual(@as(i8, 5), parsed.mat[0][0]);
    try std.testing.expectEqual(@as(i8, -1), parsed.mat[0][1]);
    try std.testing.expectEqual(@as(i8, 0), parsed.mat[20][20]);
}
