//! Substitution matrix (`BLOSUM62`), alphabet helpers, and Karlin-Altschul
//! statistics (bitscore / E-value). The Foldseek 3Di substitution matrix
//! (`mat3di.out`) is loaded at runtime via `model_params.zig`.

const std = @import("std");

pub const alphabet: [21]u8 = "ACDEFGHIKLMNPQRSTVWYX".*;
pub const num_states: usize = 20;
pub const matrix_dim: usize = 21;
pub const unknown_idx: u8 = 20;

/// Default Karlin-Altschul parameters for hybrid 3Di+AA scoring (approximate).
/// Note: calibrated against random pairs; for exact Foldseek neural E-values use
/// upstream `evalue_nn.kerasify`.
pub const hybrid_k: f64 = 0.041;
pub const blosum62_lambda: f64 = 0.267;
pub const blosum62_k: f64 = 0.041;

/// Standard NCBI BLOSUM62 21x21 substitution matrix reordered to `ACDEFGHIKLMNPQRSTVWYX`.
pub const blosum62: [21][21]i8 = .{
    .{ 4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2, 0 },
    .{ 0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2, -2 },
    .{ -2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3, -1 },
    .{ -1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2, -1 },
    .{ -2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3, -1 },
    .{ 0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3, -1 },
    .{ -2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2, -1 },
    .{ -1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1, -1 },
    .{ -1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2, -1 },
    .{ -1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1, -1 },
    .{ -1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1, -1 },
    .{ -2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2, -1 },
    .{ -1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3, -2 },
    .{ -1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1, -1 },
    .{ -1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2, -1 },
    .{ 1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2, 0 },
    .{ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2, 0 },
    .{ 0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1, -1 },
    .{ -3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2, -2 },
    .{ -2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7, -1 },
    .{ 0, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -1, -1, 0, 0, -1, -2, -1, -1 },
};

/// Lookup table mapping ASCII letters (upper or lower) to `0..19` or `20` (`X`).
pub const char_to_idx: [256]u8 = blk: {
    @setEvalBranchQuota(2000);
    var lut: [256]u8 = @splat(unknown_idx);
    for (alphabet[0..20], 0..) |c, i| {
        lut[c] = @intCast(i);
        lut[c + 32] = @intCast(i);
    }
    break :blk lut;
};

pub inline fn encodeChar(c: u8) u8 {
    return char_to_idx[c];
}

pub inline fn decodeIdx(idx: u8) u8 {
    return if (idx < alphabet.len) alphabet[idx] else 'X';
}

pub fn hybridScoreI16(s_3di: i8, s_aa: i8, w_3di: f32, w_aa: f32) i16 {
    const val = @as(f32, @floatFromInt(s_3di)) * w_3di + @as(f32, @floatFromInt(s_aa)) * w_aa;
    return @intFromFloat(@round(val));
}

pub fn bitscore(raw_score: i32, lambda: f64, k: f64) f64 {
    const s: f64 = @floatFromInt(@max(raw_score, 0));
    const ln2: f64 = 0.6931471805599453;
    return (lambda * s - @log(k)) / ln2;
}

pub fn evalue(raw_score: i32, q_len: usize, db_residues: u64, lambda: f64, k: f64) f64 {
    if (raw_score <= 0 or q_len == 0 or db_residues == 0) return 1e9;
    const m: f64 = @floatFromInt(q_len);
    const n: f64 = @floatFromInt(db_residues);
    const s: f64 = @floatFromInt(raw_score);
    const ex = -(lambda * s - @log(k));
    if (ex > 700.0) return 1e9;
    return m * n * @exp(ex);
}

/// Independent-sum scale estimate for Karlin-Altschul lambda of a hybrid 3Di+AA matrix.
pub fn approxHybridLambda(mat3di_lambda: f64, w_3di: f32, w_aa: f32) f64 {
    const w3: f64 = @max(@as(f64, w_3di), 0.0);
    const wa: f64 = @max(@as(f64, w_aa), 0.0);
    if (w3 == 0.0 and wa == 0.0) return 0.3;
    if (wa == 0.0) return mat3di_lambda / w3;
    if (w3 == 0.0) return blosum62_lambda / wa;
    const inv3 = w3 / mat3di_lambda;
    const inva = wa / blosum62_lambda;
    return 1.0 / @sqrt(inv3 * inv3 + inva * inva);
}

test "matrices symmetry and lookup" {
    for (0..21) |i| {
        for (0..21) |j| {
            try std.testing.expectEqual(blosum62[i][j], blosum62[j][i]);
        }
    }
    try std.testing.expectEqual(@as(u8, 0), encodeChar('A'));
    try std.testing.expectEqual(@as(u8, 2), encodeChar('d'));
    try std.testing.expectEqual(@as(u8, 19), encodeChar('Y'));
    try std.testing.expectEqual(@as(u8, 20), encodeChar('X'));
    try std.testing.expectEqual(@as(u8, 20), encodeChar('B'));
    try std.testing.expectEqual(@as(i8, 11), blosum62[encodeChar('W')][encodeChar('W')]);
}
