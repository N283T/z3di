//! Fast PDB / mmCIF / BinaryCIF (+ .gz / .zst / .lz4) protein chain loader
//! backed by `zbiokit-commons`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const enc = @import("encoder.zig");
const matrices = @import("matrices.zig");

pub const max_structure_bytes: usize = 256 * 1024 * 1024;

pub const AltlocMode = enum {
    best,
    last,
};

pub const LoadOptions = struct {
    first_model_only: bool = true,
    altloc: AltlocMode = .best,
};

pub const Chain = struct {
    /// Entry chain identifier (e.g. `"A"`).
    chain_id: []u8,
    model_num: i32,
    /// Single-letter amino acid sequence (`ACDEFGHIKLMNPQRSTVWYX`).
    aa: []u8,
    /// Encoded AA indices (`0..20`).
    aa_idx: []u8,
    ca: []enc.Vec3,
    n: []enc.Vec3,
    c: []enc.Vec3,
    cb: []enc.Vec3,
    ca_bfactor: []f32,
    res_seq: []i32,

    pub fn len(self: Chain) usize {
        return self.ca.len;
    }

    pub fn deinit(self: *Chain, allocator: Allocator) void {
        allocator.free(self.chain_id);
        allocator.free(self.aa);
        allocator.free(self.aa_idx);
        allocator.free(self.ca);
        allocator.free(self.n);
        allocator.free(self.c);
        allocator.free(self.cb);
        allocator.free(self.ca_bfactor);
        allocator.free(self.res_seq);
        self.* = undefined;
    }
};

pub const Structure = struct {
    name: []u8,
    chains: []Chain,

    pub fn deinit(self: *Structure, allocator: Allocator) void {
        for (self.chains) |*ch| ch.deinit(allocator);
        allocator.free(self.chains);
        allocator.free(self.name);
        self.* = undefined;
    }
};

const ResidueKey = struct {
    model_num: i32,
    chain_idx: usize,
    res_seq: i32,
    i_code: u8,
};

const PendingResidue = struct {
    key: ResidueKey,
    aa: u8,
    ca: enc.Vec3 = enc.Vec3.nan,
    n: enc.Vec3 = enc.Vec3.nan,
    c: enc.Vec3 = enc.Vec3.nan,
    cb: enc.Vec3 = enc.Vec3.nan,
    has_ca: bool = false,
    ca_bfactor: f32 = 0.0,
    ca_occ: f64 = -1.0,
    n_occ: f64 = -1.0,
    c_occ: f64 = -1.0,
    cb_occ: f64 = -1.0,
};

/// Map standard 3-letter amino acid names (plus MSE -> M, HSD/HSE/HSP -> H) to 1-letter ASCII.
pub fn resNameToAa(name: []const u8) ?u8 {
    if (name.len != 3) return null;
    var u: [3]u8 = undefined;
    for (0..3) |i| u[i] = std.ascii.toUpper(name[i]);
    const s = &u;
    if (std.mem.eql(u8, s, "ALA")) return 'A';
    if (std.mem.eql(u8, s, "CYS")) return 'C';
    if (std.mem.eql(u8, s, "ASP")) return 'D';
    if (std.mem.eql(u8, s, "GLU")) return 'E';
    if (std.mem.eql(u8, s, "PHE")) return 'F';
    if (std.mem.eql(u8, s, "GLY")) return 'G';
    if (std.mem.eql(u8, s, "HIS") or std.mem.eql(u8, s, "HSD") or std.mem.eql(u8, s, "HSE") or std.mem.eql(u8, s, "HSP")) return 'H';
    if (std.mem.eql(u8, s, "ILE")) return 'I';
    if (std.mem.eql(u8, s, "LYS")) return 'K';
    if (std.mem.eql(u8, s, "LEU")) return 'L';
    if (std.mem.eql(u8, s, "MET") or std.mem.eql(u8, s, "MSE")) return 'M';
    if (std.mem.eql(u8, s, "ASN")) return 'N';
    if (std.mem.eql(u8, s, "PRO")) return 'P';
    if (std.mem.eql(u8, s, "GLN")) return 'Q';
    if (std.mem.eql(u8, s, "ARG")) return 'R';
    if (std.mem.eql(u8, s, "SER")) return 'S';
    if (std.mem.eql(u8, s, "THR")) return 'T';
    if (std.mem.eql(u8, s, "VAL")) return 'V';
    if (std.mem.eql(u8, s, "TRP")) return 'W';
    if (std.mem.eql(u8, s, "TYR")) return 'Y';
    if (std.mem.eql(u8, s, "SEC")) return 'C';
    if (std.mem.eql(u8, s, "PYL")) return 'K';
    if (std.mem.eql(u8, s, "UNK")) return 'X';
    return null;
}

/// Extract a clean basename without structure/compression extensions.
pub fn stemFromPath(path: []const u8) []const u8 {
    var base = std.fs.path.basename(path);
    base = commons.io.compress.stripExtension(base);
    if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| {
        const ext = base[dot + 1 ..];
        if (std.ascii.eqlIgnoreCase(ext, "pdb") or
            std.ascii.eqlIgnoreCase(ext, "ent") or
            std.ascii.eqlIgnoreCase(ext, "cif") or
            std.ascii.eqlIgnoreCase(ext, "mmcif") or
            std.ascii.eqlIgnoreCase(ext, "bcif"))
        {
            return base[0..dot];
        }
    }
    return base;
}

const ChainMeta = struct {
    id: []const u8,
    model_num: i32,
};

const Builder = struct {
    allocator: Allocator,
    altloc: AltlocMode,
    chain_metas: std.ArrayList(ChainMeta) = .empty,
    chain_ids_owned: std.ArrayList([]u8) = .empty,
    residues: std.ArrayList(PendingResidue) = .empty,
    last_chain_idx: ?usize = null,
    last_res_idx: ?usize = null,

    fn deinit(self: *Builder) void {
        for (self.chain_ids_owned.items) |s| self.allocator.free(s);
        self.chain_ids_owned.deinit(self.allocator);
        self.chain_metas.deinit(self.allocator);
        self.residues.deinit(self.allocator);
    }

    fn getOrCreateChain(self: *Builder, model_num: i32, chain_id: []const u8) Allocator.Error!usize {
        if (self.last_chain_idx) |idx| {
            const m = self.chain_metas.items[idx];
            if (m.model_num == model_num and std.mem.eql(u8, m.id, chain_id)) return idx;
        }
        // Only merge into the most recent matching chain for the same model.
        // In PDB/mmCIF files chains are contiguous, but checking from the end keeps order intact.
        var i: usize = self.chain_metas.items.len;
        while (i > 0) {
            i -= 1;
            const m = self.chain_metas.items[i];
            if (m.model_num == model_num and std.mem.eql(u8, m.id, chain_id)) {
                self.last_chain_idx = i;
                return i;
            }
        }
        const owned = try self.allocator.dupe(u8, chain_id);
        errdefer self.allocator.free(owned);
        try self.chain_ids_owned.append(self.allocator, owned);
        const idx = self.chain_metas.items.len;
        try self.chain_metas.append(self.allocator, .{ .id = owned, .model_num = model_num });
        self.last_chain_idx = idx;
        return idx;
    }

    fn addAtom(
        self: *Builder,
        is_het: bool,
        model_num: i32,
        chain_id_raw: []const u8,
        res_name: []const u8,
        res_seq: i32,
        i_code: u8,
        atom_name: []const u8,
        x: f64,
        y: f64,
        z: f64,
        occ: f64,
        bfac: f64,
    ) Allocator.Error!void {
        // Quick atom-name filter before touching residue map.
        const slot: enum { ca, n, c, cb } = if (std.mem.eql(u8, atom_name, "CA"))
            .ca
        else if (std.mem.eql(u8, atom_name, "N"))
            .n
        else if (std.mem.eql(u8, atom_name, "C"))
            .c
        else if (std.mem.eql(u8, atom_name, "CB") or std.mem.eql(u8, atom_name, "CB A"))
            .cb
        else
            return;

        // Filter non-polymer HETATM except selenomethionine (MSE) and standard residues.
        const aa_opt = resNameToAa(res_name);
        if (is_het) {
            if (!(std.ascii.eqlIgnoreCase(res_name, "MSE") or
                std.ascii.eqlIgnoreCase(res_name, "SEC") or
                std.ascii.eqlIgnoreCase(res_name, "PYL")))
            {
                return;
            }
        }
        const aa: u8 = aa_opt orelse if (!is_het) 'X' else return;

        const cid = if (chain_id_raw.len == 0) "A" else chain_id_raw;
        const chain_idx = try self.getOrCreateChain(model_num, cid);

        var res_idx: usize = undefined;
        if (self.last_res_idx) |li| {
            const r = self.residues.items[li];
            if (r.key.model_num == model_num and
                r.key.chain_idx == chain_idx and
                r.key.res_seq == res_seq and
                r.key.i_code == i_code)
            {
                res_idx = li;
            } else {
                res_idx = self.residues.items.len;
                try self.residues.append(self.allocator, .{
                    .key = .{
                        .model_num = model_num,
                        .chain_idx = chain_idx,
                        .res_seq = res_seq,
                        .i_code = i_code,
                    },
                    .aa = aa,
                });
                self.last_res_idx = res_idx;
            }
        } else {
            res_idx = self.residues.items.len;
            try self.residues.append(self.allocator, .{
                .key = .{
                    .model_num = model_num,
                    .chain_idx = chain_idx,
                    .res_seq = res_seq,
                    .i_code = i_code,
                },
                .aa = aa,
            });
            self.last_res_idx = res_idx;
        }

        const r = &self.residues.items[res_idx];
        const pos = enc.Vec3{ .x = x, .y = y, .z = z };
        switch (slot) {
            .ca => {
                const take = switch (self.altloc) {
                    .best => !r.has_ca or occ > r.ca_occ,
                    .last => true,
                };
                if (take) {
                    r.ca = pos;
                    r.has_ca = true;
                    r.ca_occ = occ;
                    r.ca_bfactor = @floatCast(bfac);
                }
            },
            .n => {
                const take = switch (self.altloc) {
                    .best => r.n.isMissing() or occ > r.n_occ,
                    .last => true,
                };
                if (take) {
                    r.n = pos;
                    r.n_occ = occ;
                }
            },
            .c => {
                const take = switch (self.altloc) {
                    .best => r.c.isMissing() or occ > r.c_occ,
                    .last => true,
                };
                if (take) {
                    r.c = pos;
                    r.c_occ = occ;
                }
            },
            .cb => {
                const take = switch (self.altloc) {
                    .best => r.cb.isMissing() or occ > r.cb_occ,
                    .last => true,
                };
                if (take) {
                    r.cb = pos;
                    r.cb_occ = occ;
                }
            },
        }
    }

    fn finish(self: *Builder, name: []const u8) Allocator.Error!Structure {
        const alloc = self.allocator;
        const n_chains = self.chain_metas.items.len;

        const counts = try alloc.alloc(usize, n_chains);
        defer alloc.free(counts);
        @memset(counts, 0);

        for (self.residues.items) |r| {
            if (r.has_ca) counts[r.key.chain_idx] += 1;
        }

        var out_chains: std.ArrayList(Chain) = .empty;
        errdefer {
            for (out_chains.items) |*ch| ch.deinit(alloc);
            out_chains.deinit(alloc);
        }

        const chain_map = try alloc.alloc(?usize, n_chains);
        defer alloc.free(chain_map);
        @memset(chain_map, null);

        const cursors = try alloc.alloc(usize, n_chains);
        defer alloc.free(cursors);
        @memset(cursors, 0);

        for (self.chain_metas.items, 0..) |m, ci| {
            const cnt = counts[ci];
            if (cnt == 0) continue;
            const out_idx = out_chains.items.len;
            chain_map[ci] = out_idx;

            const cid_dup = try alloc.dupe(u8, m.id);
            errdefer alloc.free(cid_dup);
            const aa = try alloc.alloc(u8, cnt);
            errdefer alloc.free(aa);
            const aa_idx = try alloc.alloc(u8, cnt);
            errdefer alloc.free(aa_idx);
            const ca = try alloc.alloc(enc.Vec3, cnt);
            errdefer alloc.free(ca);
            const n = try alloc.alloc(enc.Vec3, cnt);
            errdefer alloc.free(n);
            const c = try alloc.alloc(enc.Vec3, cnt);
            errdefer alloc.free(c);
            const cb = try alloc.alloc(enc.Vec3, cnt);
            errdefer alloc.free(cb);
            const bf = try alloc.alloc(f32, cnt);
            errdefer alloc.free(bf);
            const rs = try alloc.alloc(i32, cnt);
            errdefer alloc.free(rs);

            try out_chains.append(alloc, .{
                .chain_id = cid_dup,
                .model_num = m.model_num,
                .aa = aa,
                .aa_idx = aa_idx,
                .ca = ca,
                .n = n,
                .c = c,
                .cb = cb,
                .ca_bfactor = bf,
                .res_seq = rs,
            });
        }

        for (self.residues.items) |r| {
            if (!r.has_ca) continue;
            const out_idx = chain_map[r.key.chain_idx].?;
            const pos = cursors[r.key.chain_idx];
            cursors[r.key.chain_idx] += 1;

            const ch = &out_chains.items[out_idx];
            ch.aa[pos] = r.aa;
            ch.aa_idx[pos] = matrices.encodeChar(r.aa);
            ch.ca[pos] = r.ca;
            ch.n[pos] = r.n;
            ch.c[pos] = r.c;
            ch.cb[pos] = r.cb;
            ch.ca_bfactor[pos] = r.ca_bfactor;
            ch.res_seq[pos] = r.key.res_seq;
        }

        const owned_name = try alloc.dupe(u8, name);
        errdefer alloc.free(owned_name);
        const chains_slice = try out_chains.toOwnedSlice(alloc);
        return .{ .name = owned_name, .chains = chains_slice };
    }
};

fn parsePdbBytes(allocator: Allocator, bytes: []const u8, name: []const u8, opts: LoadOptions) !Structure {
    var builder = Builder{ .allocator = allocator, .altloc = opts.altloc };
    defer builder.deinit();

    var it = commons.io.pdb.RecordIterator.init(bytes);
    var first_model: ?i32 = null;
    while (try it.next()) |rec| {
        switch (rec) {
            .atom => |a| {
                if (opts.first_model_only) {
                    if (first_model) |fm| {
                        if (a.model_num != fm) break;
                    } else {
                        first_model = a.model_num;
                    }
                }
                const cid_slice: []const u8 = if (a.chain_id == ' ') "A" else (&a.chain_id)[0..1];
                try builder.addAtom(
                    a.is_hetatm,
                    a.model_num,
                    cid_slice,
                    a.res_name,
                    a.res_seq,
                    a.i_code,
                    a.name,
                    a.x,
                    a.y,
                    a.z,
                    a.occupancy,
                    a.temp_factor,
                );
            },
            else => {},
        }
    }
    return builder.finish(name);
}

fn parseCifBytes(allocator: Allocator, bytes: []const u8, name: []const u8, opts: LoadOptions) !Structure {
    var list = try commons.io.cif_parser.parseAtomSites(allocator, bytes, .{
        .first_model_only = opts.first_model_only,
        .include_hetatm = true,
        .prefer_auth = true,
    });
    defer list.deinit();

    var builder = Builder{ .allocator = allocator, .altloc = opts.altloc };
    defer builder.deinit();

    for (list.atoms) |a| {
        try builder.addAtom(
            a.is_hetatm,
            a.model_num,
            a.chain_id,
            a.comp_id,
            a.seq_id,
            a.ins_code,
            a.atom_name,
            a.x,
            a.y,
            a.z,
            a.occupancy,
            a.b_factor,
        );
    }
    return builder.finish(name);
}

fn colByName(cat: commons.io.bcif.Category, name: []const u8) ?commons.io.bcif.Column {
    return cat.column(name);
}

fn parseF64Text(s: []const u8) ?f64 {
    return commons.io.fast_parse.parseFloat(s) catch null;
}

fn parseI32Text(s: []const u8) ?i32 {
    return std.fmt.parseInt(i32, s, 10) catch null;
}

fn parseBcifBytes(allocator: Allocator, bytes: []const u8, name: []const u8, opts: LoadOptions) !Structure {
    var doc = try commons.io.bcif.parse(allocator, bytes);
    defer doc.deinit();

    var builder = Builder{ .allocator = allocator, .altloc = opts.altloc };
    defer builder.deinit();

    if (doc.blocks.len == 0) return builder.finish(name);
    const blk = doc.blocks[0];
    const cat = blk.category("_atom_site") orelse blk.category("atom_site") orelse return builder.finish(name);

    const c_group = colByName(cat, "group_PDB");
    const c_atom = colByName(cat, "auth_atom_id") orelse colByName(cat, "label_atom_id") orelse return builder.finish(name);
    const c_comp = colByName(cat, "auth_comp_id") orelse colByName(cat, "label_comp_id") orelse return builder.finish(name);
    const c_asym = colByName(cat, "auth_asym_id") orelse colByName(cat, "label_asym_id");
    const c_seq = colByName(cat, "auth_seq_id") orelse colByName(cat, "label_seq_id");
    const c_ins = colByName(cat, "pdbx_PDB_ins_code");
    const c_x = colByName(cat, "Cartn_x") orelse return builder.finish(name);
    const c_y = colByName(cat, "Cartn_y") orelse return builder.finish(name);
    const c_z = colByName(cat, "Cartn_z") orelse return builder.finish(name);
    const c_occ = colByName(cat, "occupancy");
    const c_bfac = colByName(cat, "B_iso_or_equiv");
    const c_model = colByName(cat, "pdbx_PDB_model_num");

    const nrows = cat.rowCount();
    var first_model: ?i32 = null;
    for (0..nrows) |i| {
        const model: i32 = if (c_model) |cm| parseI32Text(cm.values[i].text) orelse 1 else 1;
        if (opts.first_model_only) {
            if (first_model) |fm| {
                if (model != fm) continue;
            } else {
                first_model = model;
            }
        }
        const is_het = if (c_group) |cg| std.mem.eql(u8, cg.values[i].text, "HETATM") else false;
        const atom_name = c_atom.values[i].text;
        const comp_id = c_comp.values[i].text;
        const cid = if (c_asym) |ca| (if (ca.values[i].kind == .present) ca.values[i].text else "A") else "A";
        const seq_id = if (c_seq) |cs| parseI32Text(cs.values[i].text) orelse 0 else @as(i32, @intCast(i));
        const ins_code: u8 = if (c_ins) |ci|
            (if (ci.values[i].kind == .present and ci.values[i].text.len > 0) ci.values[i].text[0] else 0)
        else
            0;
        const x = parseF64Text(c_x.values[i].text) orelse continue;
        const y = parseF64Text(c_y.values[i].text) orelse continue;
        const z = parseF64Text(c_z.values[i].text) orelse continue;
        const occ = if (c_occ) |co| parseF64Text(co.values[i].text) orelse 1.0 else 1.0;
        const bfac = if (c_bfac) |cb| parseF64Text(cb.values[i].text) orelse 0.0 else 0.0;

        try builder.addAtom(is_het, model, cid, comp_id, seq_id, ins_code, atom_name, x, y, z, occ, bfac);
    }
    return builder.finish(name);
}

/// Load a structure from raw (already decompressed) bytes, inferring format from path/magic.
pub fn parseBytes(
    allocator: Allocator,
    bytes: []const u8,
    path_hint: []const u8,
    opts: LoadOptions,
) !Structure {
    const det = commons.io.format.fromPath(path_hint);
    const name = stemFromPath(path_hint);
    return switch (det.format) {
        .bcif => parseBcifBytes(allocator, bytes, name, opts),
        .mmcif => parseCifBytes(allocator, bytes, name, opts),
        .pdb, .pqr => parsePdbBytes(allocator, bytes, name, opts),
        else => {
            if (commons.io.bcif.looksLike(bytes)) {
                return parseBcifBytes(allocator, bytes, name, opts);
            }
            if (std.mem.indexOf(u8, bytes[0..@min(bytes.len, 4096)], "data_") != null and
                std.mem.indexOf(u8, bytes[0..@min(bytes.len, 4096)], "_") != null)
            {
                return parseCifBytes(allocator, bytes, name, opts);
            }
            return parsePdbBytes(allocator, bytes, name, opts);
        },
    };
}

/// Load a structure file from disk with transparent `.gz`/`.zst`/`.lz4` decompression.
pub fn loadFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    opts: LoadOptions,
) !Structure {
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, max_structure_bytes);
    defer allocator.free(raw);
    return parseBytes(allocator, raw, path, opts);
}

pub fn isStructurePath(path: []const u8) bool {
    return switch (commons.io.format.fromPath(path).format) {
        .pdb, .mmcif, .bcif => true,
        else => false,
    };
}

test "resNameToAa and stemFromPath" {
    try std.testing.expectEqual(@as(?u8, 'A'), resNameToAa("ALA"));
    try std.testing.expectEqual(@as(?u8, 'M'), resNameToAa("MSE"));
    try std.testing.expectEqual(@as(?u8, 'H'), resNameToAa("HSD"));
    try std.testing.expectEqual(@as(?u8, null), resNameToAa("HOH"));
    try std.testing.expectEqual(@as(?u8, null), resNameToAa("LIG"));
    try std.testing.expectEqualStrings("5l33", stemFromPath("/foo/bar/5l33.cif.gz"));
    try std.testing.expectEqualStrings("1BC8", stemFromPath("1BC8.pdb"));
    try std.testing.expectEqualStrings("model", stemFromPath("model.bcif.zst"));
}
