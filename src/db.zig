//! Zero-copy `mmap`-backed `.z3di` v1 binary structural database.
//!
//! Layout (little-endian, 8-byte aligned sections):
//!   [Header: 64 bytes]
//!   [EntryDesc x num_entries]
//!   [AA bytes: total_residues (indices 0..20)]
//!   [3Di bytes: total_residues (indices 0..20)]
//!   [CA coords: total_residues * 3 * f32 (Angstroms)]
//!   [Name bytes: total_name_bytes]
//!   [k-mer bucket offsets: (kmer_bucket_count + 1) * u32]
//!   [k-mer postings: total_postings * Posting (8 bytes each)]

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const align_sw = @import("align_sw.zig");

pub const magic: [8]u8 = "Z3DI0001".*;
pub const version: u32 = 1;

pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = version,
    flags: u32 = 0,
    num_entries: u64 = 0,
    total_residues: u64 = 0,
    total_name_bytes: u64 = 0,
    total_postings: u64 = 0,
    entries_offset: u64 = 0,
    aa_offset: u64 = 0,
    s3di_offset: u64 = 0,
    ca_offset: u64 = 0,
    names_offset: u64 = 0,
    buckets_offset: u64 = 0,
    postings_offset: u64 = 0,
    reserved: u64 = 0,
};

pub const EntryDesc = extern struct {
    name_offset: u64,
    name_len: u32,
    len: u32,
    seq_offset: u64,
    model_num: i32,
    reserved: i32 = 0,
};

pub const Posting = extern struct {
    entry_idx: u32,
    pos: u16,
    reserved: u16 = 0,
};

comptime {
    std.debug.assert(@sizeOf(EntryDesc) == 32);
    std.debug.assert(@sizeOf(Posting) == 8);
}

inline fn align8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub const OwnedEntry = struct {
    name: []u8,
    aa_idx: []u8,
    s3di_idx: []u8,
    ca_xyz: [][3]f32,
    model_num: i32,

    pub fn deinit(self: *OwnedEntry, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.aa_idx);
        allocator.free(self.s3di_idx);
        allocator.free(self.ca_xyz);
        self.* = undefined;
    }
};

pub const Database = struct {
    mapped: ?commons.io.file.MappedFile = null,
    owned_bytes: ?[]u8 = null,
    allocator: ?Allocator = null,
    header: Header,
    entries: []const EntryDesc,
    aa_data: []const u8,
    s3di_data: []const u8,
    ca_data: []const [3]f32,
    names_data: []const u8,
    buckets: []const u32,
    postings: []const Posting,

    pub fn openMapped(allocator: Allocator, io: std.Io, path: []const u8) !Database {
        const mapped = try commons.io.file.mmapFile(allocator, io, path);
        errdefer mapped.deinit();
        var db = try parseSlice(mapped.data);
        db.mapped = mapped;
        return db;
    }

    pub fn openSlice(bytes: []const u8) !Database {
        return parseSlice(bytes);
    }

    pub fn deinit(self: *Database) void {
        if (self.mapped) |m| m.deinit();
        if (self.owned_bytes) |b| {
            if (self.allocator) |a| a.free(b);
        }
        self.* = undefined;
    }

    fn parseSlice(data: []const u8) !Database {
        if (data.len < @sizeOf(Header)) return error.InvalidDatabase;
        const hdr = std.mem.bytesToValue(Header, data[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &hdr.magic, &magic)) return error.InvalidMagic;
        if (hdr.version != version) return error.UnsupportedVersion;

        const entries_bytes = hdr.num_entries * @sizeOf(EntryDesc);
        const aa_bytes = hdr.total_residues;
        const s3di_bytes = hdr.total_residues;
        const ca_bytes = hdr.total_residues * @sizeOf([3]f32);
        const bucket_count = align_sw.kmer_bucket_count + 1;
        const buckets_bytes = bucket_count * @sizeOf(u32);
        const postings_bytes = hdr.total_postings * @sizeOf(Posting);

        if (hdr.entries_offset + entries_bytes > data.len or
            hdr.aa_offset + aa_bytes > data.len or
            hdr.s3di_offset + s3di_bytes > data.len or
            hdr.ca_offset + ca_bytes > data.len or
            hdr.names_offset + hdr.total_name_bytes > data.len or
            hdr.buckets_offset + buckets_bytes > data.len or
            hdr.postings_offset + postings_bytes > data.len)
        {
            return error.TruncatedDatabase;
        }

        const entries_ptr: [*]const EntryDesc = @ptrCast(@alignCast(data.ptr + hdr.entries_offset));
        const ca_ptr: [*]const [3]f32 = @ptrCast(@alignCast(data.ptr + hdr.ca_offset));
        const buckets_ptr: [*]const u32 = @ptrCast(@alignCast(data.ptr + hdr.buckets_offset));
        const postings_ptr: [*]const Posting = @ptrCast(@alignCast(data.ptr + hdr.postings_offset));

        return .{
            .header = hdr,
            .entries = entries_ptr[0..hdr.num_entries],
            .aa_data = data[hdr.aa_offset..][0..aa_bytes],
            .s3di_data = data[hdr.s3di_offset..][0..s3di_bytes],
            .ca_data = ca_ptr[0..hdr.total_residues],
            .names_data = data[hdr.names_offset..][0..hdr.total_name_bytes],
            .buckets = buckets_ptr[0..bucket_count],
            .postings = postings_ptr[0..hdr.total_postings],
        };
    }

    pub inline fn entryCount(self: *const Database) usize {
        return self.entries.len;
    }

    pub inline fn entryName(self: *const Database, idx: usize) []const u8 {
        const e = self.entries[idx];
        return self.names_data[e.name_offset..][0..e.name_len];
    }

    pub inline fn entryAa(self: *const Database, idx: usize) []const u8 {
        const e = self.entries[idx];
        return self.aa_data[e.seq_offset..][0..e.len];
    }

    pub inline fn entry3di(self: *const Database, idx: usize) []const u8 {
        const e = self.entries[idx];
        return self.s3di_data[e.seq_offset..][0..e.len];
    }

    pub inline fn entryCa(self: *const Database, idx: usize) []const [3]f32 {
        const e = self.entries[idx];
        return self.ca_data[e.seq_offset..][0..e.len];
    }

    pub inline fn bucketPostings(self: *const Database, bucket: u32) []const Posting {
        const start = self.buckets[bucket];
        const end = self.buckets[bucket + 1];
        return self.postings[start..end];
    }
};

/// Serialize `entries` (with precomputed AA, 3Di, and CA coords) into a single
/// zero-copy-ready `.z3di` binary database buffer.
pub fn buildBytes(allocator: Allocator, entries: []const OwnedEntry) ![]u8 {
    var total_res: u64 = 0;
    var total_names: u64 = 0;
    for (entries) |e| {
        total_res += e.aa_idx.len;
        total_names += e.name.len;
    }

    const bucket_count = align_sw.kmer_bucket_count;
    const counts = try allocator.alloc(u32, bucket_count);
    defer allocator.free(counts);
    @memset(counts, 0);

    var total_postings: u64 = 0;
    for (entries) |e| {
        const s3 = e.s3di_idx;
        if (s3.len < align_sw.kmer_span) continue;
        const max_pos = @min(s3.len - align_sw.kmer_span + 1, std.math.maxInt(u16));
        for (0..max_pos) |pos| {
            if (align_sw.encodeSpacedKmer(s3, pos)) |k| {
                counts[k] += 1;
                total_postings += 1;
            }
        }
    }

    const entries_offset: u64 = align8(@sizeOf(Header));
    const aa_offset: u64 = align8(entries_offset + entries.len * @sizeOf(EntryDesc));
    const s3di_offset: u64 = align8(aa_offset + total_res);
    const ca_offset: u64 = align8(s3di_offset + total_res);
    const names_offset: u64 = align8(ca_offset + total_res * @sizeOf([3]f32));
    const buckets_offset: u64 = align8(names_offset + total_names);
    const postings_offset: u64 = align8(buckets_offset + (bucket_count + 1) * @sizeOf(u32));
    const total_size: u64 = postings_offset + total_postings * @sizeOf(Posting);

    const buf = try allocator.alloc(u8, total_size);
    errdefer allocator.free(buf);
    @memset(buf, 0);

    const hdr = Header{
        .num_entries = entries.len,
        .total_residues = total_res,
        .total_name_bytes = total_names,
        .total_postings = total_postings,
        .entries_offset = entries_offset,
        .aa_offset = aa_offset,
        .s3di_offset = s3di_offset,
        .ca_offset = ca_offset,
        .names_offset = names_offset,
        .buckets_offset = buckets_offset,
        .postings_offset = postings_offset,
    };
    @memcpy(buf[0..@sizeOf(Header)], std.mem.asBytes(&hdr));

    const entries_out: [*]EntryDesc = @ptrCast(@alignCast(buf.ptr + entries_offset));
    const aa_out = buf[aa_offset..][0..total_res];
    const s3di_out = buf[s3di_offset..][0..total_res];
    const ca_out: [*][3]f32 = @ptrCast(@alignCast(buf.ptr + ca_offset));
    const names_out = buf[names_offset..][0..total_names];
    const buckets_out: [*]u32 = @ptrCast(@alignCast(buf.ptr + buckets_offset));
    const postings_out: [*]Posting = @ptrCast(@alignCast(buf.ptr + postings_offset));

    var seq_cursor: u64 = 0;
    var name_cursor: u64 = 0;
    for (entries, 0..) |e, i| {
        const len = e.aa_idx.len;
        entries_out[i] = .{
            .name_offset = name_cursor,
            .name_len = @intCast(e.name.len),
            .len = @intCast(len),
            .seq_offset = seq_cursor,
            .model_num = e.model_num,
        };
        @memcpy(aa_out[seq_cursor..][0..len], e.aa_idx);
        @memcpy(s3di_out[seq_cursor..][0..len], e.s3di_idx);
        @memcpy(ca_out[seq_cursor..][0..len], e.ca_xyz);
        @memcpy(names_out[name_cursor..][0..e.name.len], e.name);
        seq_cursor += len;
        name_cursor += e.name.len;
    }

    // Build CSR bucket offsets.
    var running: u32 = 0;
    for (0..bucket_count) |b| {
        buckets_out[b] = running;
        running += counts[b];
    }
    buckets_out[bucket_count] = running;

    const write_pos = try allocator.alloc(u32, bucket_count);
    defer allocator.free(write_pos);
    for (0..bucket_count) |b| write_pos[b] = buckets_out[b];

    for (entries, 0..) |e, idx| {
        const s3 = e.s3di_idx;
        if (s3.len < align_sw.kmer_span) continue;
        const max_pos = @min(s3.len - align_sw.kmer_span + 1, std.math.maxInt(u16));
        for (0..max_pos) |pos| {
            if (align_sw.encodeSpacedKmer(s3, pos)) |k| {
                const dst = write_pos[k];
                postings_out[dst] = .{
                    .entry_idx = @intCast(idx),
                    .pos = @intCast(pos),
                };
                write_pos[k] = dst + 1;
            }
        }
    }

    return buf;
}

pub fn writeFile(allocator: Allocator, io: std.Io, path: []const u8, entries: []const OwnedEntry) !void {
    const bytes = try buildBytes(allocator, entries);
    defer allocator.free(bytes);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

test "database round-trip via buildBytes and openSlice" {
    const alloc = std.testing.allocator;
    const aa1 = try alloc.dupe(u8, &[_]u8{ 0, 1, 2, 3, 4, 5, 6, 7 });
    const s31 = try alloc.dupe(u8, &[_]u8{ 2, 3, 4, 5, 6, 7, 8, 9 });
    const ca1 = try alloc.alloc([3]f32, 8);
    for (0..8) |i| ca1[i] = .{ @floatFromInt(i), 0, 0 };
    var e1 = OwnedEntry{
        .name = try alloc.dupe(u8, "test_A"),
        .aa_idx = aa1,
        .s3di_idx = s31,
        .ca_xyz = ca1,
        .model_num = 1,
    };
    defer e1.deinit(alloc);

    const bytes = try buildBytes(alloc, &.{e1});
    defer alloc.free(bytes);

    var db = try Database.openSlice(bytes);
    defer db.deinit();
    try std.testing.expectEqual(@as(usize, 1), db.entryCount());
    try std.testing.expectEqualStrings("test_A", db.entryName(0));
    try std.testing.expectEqualSlices(u8, s31, db.entry3di(0));
    const k = align_sw.encodeSpacedKmer(s31, 0).?;
    const post = db.bucketPostings(k);
    try std.testing.expectEqual(@as(usize, 1), post.len);
    try std.testing.expectEqual(@as(u32, 0), post[0].entry_idx);
    try std.testing.expectEqual(@as(u16, 0), post[0].pos);
}
