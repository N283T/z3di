const std = @import("std");
const build_options = @import("build_options");
const z3di = @import("z3di");
const commons = @import("zbiokit_commons");
const geom = commons.geom;

const Allocator = std.mem.Allocator;

const usage_text =
    \\z3di {s} — pure-Zig Foldseek 3Di structural alphabet, search & clustering engine
    \\
    \\USAGE:
    \\  z3di fetch-weights [--out <dir>]
    \\  z3di encode        <in.pdb|cif|bcif|dir> [--out <out.3di.fasta>] [OPTIONS]
    \\  z3di index         <dir> --out <db.z3di> [OPTIONS]
    \\  z3di search        <query.pdb|cif|bcif> --db <db.z3di> [OPTIONS]
    \\  z3di cluster       <dir|db.z3di> [OPTIONS]
    \\  z3di msta          <in1.pdb|cif|bcif|dir> [in2 ...] [OPTIONS]
    \\  z3di version
    \\  z3di help
    \\
    \\COMMON OPTIONS:
    \\      --weights-dir PATH         Directory with encoder_weights_3di.kerasify, mat3di.out,
    \\                                 and structureto3di.h (or centroids.txt).
    \\                                 Default: $Z3DI_WEIGHTS_DIR or ~/.cache/z3di/weights
    \\
    \\FETCH-WEIGHTS OPTIONS:
    \\  -o, --out PATH                 Target directory (default: $Z3DI_WEIGHTS_DIR or ~/.cache/z3di/weights)
    \\
    \\ENCODE OPTIONS:
    \\  -o, --out PATH                 Output FASTA path (default: stdout)
    \\      --mask-x                   Emit 'X' instead of Foldseek INVALID_STATE 'D'
    \\      --mask-bfactor-threshold T Lowercase residues with CA B-factor < T
    \\      --altloc MODE              best (default, Bio.PDB) | last (Foldseek)
    \\      --min-len N                Minimum chain length (default: 1)
    \\
    \\INDEX OPTIONS:
    \\  -o, --out PATH                 Output zero-copy .z3di database path (required)
    \\      --mask-x                   Emit 'X' instead of 'D' for invalid/terminal residues
    \\      --altloc MODE              best (default) | last
    \\      --min-len N                Minimum chain length (default: 5)
    \\      --threads N                Worker threads (0 = auto)
    \\
    \\SEARCH OPTIONS:
    \\      --db PATH                  Path to .z3di database (required)
    \\  -o, --out PATH                 Output TSV/JSONL path (default: stdout)
    \\      --format FMT               tsv (default) | jsonl
    \\      --top K                    Max hits per query chain (default: 20)
    \\      --min-tm T                 Minimum TM-score filter (default: 0.0)
    \\      --threads N                Worker threads (0 = auto)
    \\      --exhaustive               Skip k-mer prefilter, evaluate all DB entries
    \\      --no-refine-tm             Skip iterative TM-align DP refinement
    \\      --rerank MODE              tm (default) | lol (local log-odds rescoring)
    \\      --lol-mode MODE            single (default, normalized) | multi (raw sum)
    \\      --w-3di F                  3Di substitution weight (default: 2.1)
    \\      --w-aa F                   BLOSUM62 substitution weight (default: 1.4)
    \\      --gap-open N               Affine gap-open penalty (default: 25)
    \\      --gap-extend N             Affine gap-extend penalty (default: 3)
    \\
    \\CLUSTER OPTIONS:
    \\  -o, --out PATH                 Output cluster TSV path (default: stdout)
    \\      --min-tm T                 Minimum TM-score threshold (default: 0.5)
    \\      --cov C                    Minimum bidirectional coverage (default: 0.8)
    \\      --threads N                Worker threads (0 = auto)
    \\      --min-len N                Minimum chain length when indexing dir (default: 5)
    \\
    \\MSTA OPTIONS (FoldMason-style progressive 3Di+AA alignment):
    \\      --out-aa PATH              Output gapped AA FASTA MSA path
    \\      --out-3di PATH             Output gapped 3Di FASTA MSA path
    \\      --out-pdb PATH             Output superposed multi-model PDB path
    \\      --out-cif PATH             Output superposed multi-model mmCIF path
    \\      --tree MODE                Guide tree: mst (default, Prim MST) | upgma
    \\      --refine N                 Iterative LDDT bipartition refinement steps (default: 2)
    \\      --first-chain              Use only the first protein chain per input file
    \\      --chain ID                 Select a specific chain ID from multi-chain files
    \\      --mask-x                   Emit 'X' instead of Foldseek INVALID_STATE 'D'
    \\      --altloc MODE              best (default) | last
    \\      --min-len N                Minimum chain length (default: 5)
    \\      --threads N                Worker threads (0 = auto)
    \\      --w-3di F                  3Di substitution weight (default: 2.1)
    \\      --w-aa F                   BLOSUM62 substitution weight (default: 1.4)
    \\      --gap-open F               Profile gap-open penalty (default: 18.0)
    \\      --gap-extend F             Profile gap-extend penalty (default: 2.5)
    \\
;

fn printStderr(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stderr().writer(io, &buf);
    w.interface.print(fmt, args) catch {};
    w.interface.flush() catch {};
}

fn isDir(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return false;
    d.close(io);
    return true;
}

fn collectStructureFiles(allocator: Allocator, io: std.Io, path: []const u8) ![][]u8 {
    var files: std.ArrayList([]u8) = .empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }

    if (!isDir(io, path)) {
        try files.append(allocator, try allocator.dupe(u8, path));
        return files.toOwnedSlice(allocator);
    }

    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(allocator);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!z3di.structure.isStructurePath(entry.path)) continue;
        const full = try std.fs.path.join(allocator, &.{ path, entry.path });
        errdefer allocator.free(full);
        try files.append(allocator, full);
    }

    std.mem.sort([]u8, files.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return files.toOwnedSlice(allocator);
}

fn parseAltloc(s: []const u8) !z3di.structure.AltlocMode {
    if (std.mem.eql(u8, s, "best")) return .best;
    if (std.mem.eql(u8, s, "last")) return .last;
    return error.InvalidArgument;
}

fn formatEntryName(allocator: Allocator, st_name: []const u8, chain_id: []const u8, n_chains: usize) ![]u8 {
    if (n_chains > 1) {
        return std.fmt.allocPrint(allocator, "{s}_{s}", .{ st_name, chain_id });
    }
    return allocator.dupe(u8, st_name);
}

fn openOutWriter(io: std.Io, out_path: ?[]const u8) !struct { file: ?std.Io.File, is_stdout: bool } {
    if (out_path) |p| {
        if (!std.mem.eql(u8, p, "-")) {
            const f = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
            return .{ .file = f, .is_stdout = false };
        }
    }
    return .{ .file = null, .is_stdout = true };
}

fn writeOutputBytes(io: std.Io, out_path: ?[]const u8, data: []const u8) !void {
    const target = try openOutWriter(io, out_path);
    if (target.file) |f| {
        defer f.close(io);
        try f.writeStreamingAll(io, data);
    } else {
        var buf: [16 * 1024]u8 = undefined;
        var w = std.Io.File.stdout().writer(io, &buf);
        try w.interface.writeAll(data);
        try w.interface.flush();
    }
}

fn loadModelParams(
    allocator: Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    override_dir: ?[]const u8,
) !z3di.model_params.ModelParams {
    const dir = if (override_dir) |d|
        try allocator.dupe(u8, d)
    else
        z3di.model_params.defaultWeightsDir(allocator, environ) catch |err| {
            printStderr(io, "Missing Foldseek 3Di model weights ({}). Run 'z3di fetch-weights' or pass '--weights-dir <dir>' (or set Z3DI_WEIGHTS_DIR).\n", .{err});
            return err;
        };
    defer allocator.free(dir);

    return z3di.model_params.loadFromDir(allocator, io, dir) catch |err| {
        printStderr(
            io,
            "Missing or invalid Foldseek 3Di model weights in '{s}' ({}).\nRun 'z3di fetch-weights' or pass '--weights-dir <dir>' (or set Z3DI_WEIGHTS_DIR).\n",
            .{ dir, err },
        );
        return err;
    };
}

fn downloadFileCurl(allocator: Allocator, io: std.Io, url: []const u8, dest_path: []const u8) !void {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "curl", "-fsSL", "-o", dest_path, url },
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) {
            printStderr(io, "curl failed ({d}) for {s}: {s}\n", .{ code, url, res.stderr });
            return error.DownloadFailed;
        },
        else => return error.DownloadFailed,
    }
}

fn runFetchWeights(
    allocator: Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    var out_dir: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_dir = args[i];
        } else {
            printStderr(io, "Unknown fetch-weights flag: {s}\n", .{a});
            return error.InvalidArgument;
        }
    }

    const dir = if (out_dir) |d|
        try allocator.dupe(u8, d)
    else
        try z3di.model_params.defaultWeightsDir(allocator, environ);
    defer allocator.free(dir);

    try std.Io.Dir.cwd().createDirPath(io, dir);

    const base_url = "https://raw.githubusercontent.com/steineggerlab/foldseek/master/";
    const files = [_]struct { rel: []const u8, name: []const u8 }{
        .{ .rel = "data/encoder_weights_3di.kerasify", .name = "encoder_weights_3di.kerasify" },
        .{ .rel = "data/mat3di.out", .name = "mat3di.out" },
        .{ .rel = "lib/3di/structureto3di.h", .name = "structureto3di.h" },
    };

    for (files) |f| {
        const url = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base_url, f.rel });
        defer allocator.free(url);
        const dest = try std.fs.path.join(allocator, &.{ dir, f.name });
        defer allocator.free(dest);
        printStderr(io, "Downloading {s} -> {s}\n", .{ url, dest });
        try downloadFileCurl(allocator, io, url, dest);
    }

    _ = try z3di.model_params.loadFromDir(allocator, io, dir);
    printStderr(
        io,
        "Validated Foldseek 3Di weights in {s}.\n" ++
            "Attribution: fetched upstream files originate from steineggerlab/foldseek (GPL-3.0); " ++
            "z3di source code itself is MIT-licensed.\n",
        .{dir},
    );
}

fn runEncode(allocator: Allocator, io: std.Io, environ: *const std.process.Environ.Map, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_dir: ?[]const u8 = null;
    var mask_x = false;
    var mask_bfac: f32 = 0.0;
    var altloc: z3di.structure.AltlocMode = .best;
    var min_len: usize = 1;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            weights_dir = args[i];
        } else if (std.mem.eql(u8, a, "--mask-x")) {
            mask_x = true;
        } else if (std.mem.eql(u8, a, "--mask-bfactor-threshold")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            mask_bfac = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--altloc")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            altloc = try parseAltloc(args[i]);
        } else if (std.mem.eql(u8, a, "--min-len")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            min_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.startsWith(u8, a, "-")) {
            printStderr(io, "Unknown encode flag: {s}\n", .{a});
            return error.InvalidArgument;
        } else {
            input_path = a;
        }
    }

    const inp = input_path orelse {
        printStderr(io, "z3di encode: missing input file or directory\n", .{});
        return error.MissingArgument;
    };

    const params = try loadModelParams(allocator, io, environ, weights_dir);

    const files = try collectStructureFiles(allocator, io, inp);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();

    for (files) |fpath| {
        var st = z3di.structure.loadFile(allocator, io, fpath, .{ .altloc = altloc }) catch |err| {
            printStderr(io, "warn: failed to load {s}: {}\n", .{ fpath, err });
            continue;
        };
        defer st.deinit(allocator);

        for (st.chains) |ch| {
            if (ch.len() < min_len) continue;
            var enc_res = try z3di.encoder.encodeChain(allocator, ch.ca, ch.n, ch.c, ch.cb, ch.ca_bfactor, &params.encoder, .{
                .mask_x = mask_x,
                .mask_bfactor_threshold = mask_bfac,
            });
            defer enc_res.deinit(allocator);

            const entry_name = try formatEntryName(allocator, st.name, ch.chain_id, st.chains.len);
            defer allocator.free(entry_name);

            try out.writer.print(">{s} chain={s} len={d} type=AA\n{s}\n", .{ entry_name, ch.chain_id, ch.len(), ch.aa });
            try out.writer.print(">{s} chain={s} len={d} type=3Di\n{s}\n", .{ entry_name, ch.chain_id, ch.len(), enc_res.chars });
        }
    }

    try writeOutputBytes(io, out_path, out.written());
}

fn buildEntriesFromFiles(
    allocator: Allocator,
    io: std.Io,
    files: []const []const u8,
    weights: *const z3di.model_params.EncoderWeights,
    altloc: z3di.structure.AltlocMode,
    mask_x: bool,
    min_len: usize,
    req_threads: usize,
) ![]z3di.db.OwnedEntry {
    const PerFileResult = struct {
        entries: []z3di.db.OwnedEntry = &.{},
        err: bool = false,
    };
    const results = try allocator.alloc(PerFileResult, files.len);
    defer allocator.free(results);
    @memset(results, .{});

    const Ctx = struct {
        io: std.Io,
        files: []const []const u8,
        results: []PerFileResult,
        weights: *const z3di.model_params.EncoderWeights,
        altloc: z3di.structure.AltlocMode,
        mask_x: bool,
        min_len: usize,
    };
    const ctx = Ctx{
        .io = io,
        .files = files,
        .results = results,
        .weights = weights,
        .altloc = altloc,
        .mask_x = mask_x,
        .min_len = min_len,
    };

    const worker = struct {
        fn run(c: *const Ctx, start: usize, end: usize) void {
            const gpa = std.heap.page_allocator;
            for (start..end) |fi| {
                const fpath = c.files[fi];
                var st = z3di.structure.loadFile(gpa, c.io, fpath, .{ .altloc = c.altloc }) catch {
                    c.results[fi].err = true;
                    continue;
                };
                defer st.deinit(gpa);

                var local: std.ArrayList(z3di.db.OwnedEntry) = .empty;
                for (st.chains) |ch| {
                    if (ch.len() < c.min_len) continue;
                    var enc_res = z3di.encoder.encodeChain(gpa, ch.ca, ch.n, ch.c, ch.cb, ch.ca_bfactor, c.weights, .{
                        .mask_x = c.mask_x,
                    }) catch continue;
                    defer enc_res.deinit(gpa);

                    const name = formatEntryName(gpa, st.name, ch.chain_id, st.chains.len) catch continue;
                    const aa_dup = gpa.dupe(u8, ch.aa_idx) catch {
                        gpa.free(name);
                        continue;
                    };
                    const s3_dup = gpa.dupe(u8, enc_res.states) catch {
                        gpa.free(name);
                        gpa.free(aa_dup);
                        continue;
                    };
                    const ca_f32 = gpa.alloc([3]f32, ch.len()) catch {
                        gpa.free(name);
                        gpa.free(aa_dup);
                        gpa.free(s3_dup);
                        continue;
                    };
                    for (ch.ca, 0..) |p, k| {
                        ca_f32[k] = .{ @floatCast(p.x), @floatCast(p.y), @floatCast(p.z) };
                    }
                    local.append(gpa, .{
                        .name = name,
                        .aa_idx = aa_dup,
                        .s3di_idx = s3_dup,
                        .ca_xyz = ca_f32,
                        .model_num = ch.model_num,
                    }) catch {
                        gpa.free(name);
                        gpa.free(aa_dup);
                        gpa.free(s3_dup);
                        gpa.free(ca_f32);
                        continue;
                    };
                }
                c.results[fi].entries = local.toOwnedSlice(gpa) catch &.{};
            }
        }
    }.run;

    const n_threads = commons.thread.resolveThreadCount(req_threads, files.len, 2);
    if (n_threads <= 1 or files.len < 4) {
        worker(&ctx, 0, files.len);
    } else {
        const chunk = (files.len + n_threads - 1) / n_threads;
        var threads = try allocator.alloc(std.Thread, n_threads - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        for (1..n_threads) |t| {
            const s = t * chunk;
            if (s >= files.len) break;
            const e = @min(s + chunk, files.len);
            threads[spawned] = std.Thread.spawn(.{}, worker, .{ &ctx, s, e }) catch break;
            spawned += 1;
        }
        worker(&ctx, 0, @min(chunk, files.len));
        if (spawned < n_threads - 1) {
            const done_end = @min((spawned + 1) * chunk, files.len);
            if (done_end < files.len) worker(&ctx, done_end, files.len);
        }
        for (threads[0..spawned]) |th| th.join();
    }

    var all: std.ArrayList(z3di.db.OwnedEntry) = .empty;
    errdefer {
        for (all.items) |*e| e.deinit(allocator);
        all.deinit(allocator);
    }
    const gpa = std.heap.page_allocator;
    for (results) |r| {
        for (r.entries) |e| {
            defer {
                gpa.free(e.name);
                gpa.free(e.aa_idx);
                gpa.free(e.s3di_idx);
                gpa.free(e.ca_xyz);
            }
            try all.append(allocator, .{
                .name = try allocator.dupe(u8, e.name),
                .aa_idx = try allocator.dupe(u8, e.aa_idx),
                .s3di_idx = try allocator.dupe(u8, e.s3di_idx),
                .ca_xyz = try allocator.dupe([3]f32, e.ca_xyz),
                .model_num = e.model_num,
            });
        }
        if (r.entries.len > 0) gpa.free(r.entries);
    }
    return all.toOwnedSlice(allocator);
}

fn runIndex(allocator: Allocator, io: std.Io, environ: *const std.process.Environ.Map, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_dir: ?[]const u8 = null;
    var mask_x = false;
    var altloc: z3di.structure.AltlocMode = .best;
    var min_len: usize = 5;
    var threads: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            weights_dir = args[i];
        } else if (std.mem.eql(u8, a, "--mask-x")) {
            mask_x = true;
        } else if (std.mem.eql(u8, a, "--altloc")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            altloc = try parseAltloc(args[i]);
        } else if (std.mem.eql(u8, a, "--min-len")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            min_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--threads")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.startsWith(u8, a, "-")) {
            printStderr(io, "Unknown index flag: {s}\n", .{a});
            return error.InvalidArgument;
        } else {
            input_path = a;
        }
    }

    const inp = input_path orelse {
        printStderr(io, "z3di index: missing input directory\n", .{});
        return error.MissingArgument;
    };
    const op = out_path orelse {
        printStderr(io, "z3di index: missing --out <db.z3di>\n", .{});
        return error.MissingArgument;
    };

    const params = try loadModelParams(allocator, io, environ, weights_dir);

    const t0 = std.Io.Clock.awake.now(io);
    const files = try collectStructureFiles(allocator, io, inp);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }

    const entries = try buildEntriesFromFiles(allocator, io, files, &params.encoder, altloc, mask_x, min_len, threads);
    defer {
        for (entries) |*e| e.deinit(allocator);
        allocator.free(entries);
    }

    try z3di.db.writeFile(allocator, io, op, entries);
    const t1 = std.Io.Clock.awake.now(io);
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    var total_res: usize = 0;
    for (entries) |e| total_res += e.aa_idx.len;
    printStderr(io, "Indexed {d} files -> {d} chains ({d} residues) in {d:.2} ms -> {s}\n", .{
        files.len, entries.len, total_res, ms, op,
    });
}

fn runSearch(allocator: Allocator, io: std.Io, environ: *const std.process.Environ.Map, args: []const []const u8) !void {
    var query_path: ?[]const u8 = null;
    var db_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_dir: ?[]const u8 = null;
    var format_jsonl = false;
    var opts = z3di.search.SearchOptions{ .scoring = undefined };
    var w_3di: f32 = 2.1;
    var w_aa: f32 = 1.4;
    var gap_open: i16 = 25;
    var gap_extend: i16 = 3;
    var altloc: z3di.structure.AltlocMode = .best;
    var mask_x = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--db")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            db_path = args[i];
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            weights_dir = args[i];
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--format")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            if (std.mem.eql(u8, args[i], "jsonl")) {
                format_jsonl = true;
            } else if (std.mem.eql(u8, args[i], "tsv")) {
                format_jsonl = false;
            } else return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--top")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.top_k = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--min-tm")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.min_tm = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--threads")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--exhaustive")) {
            opts.exhaustive = true;
        } else if (std.mem.eql(u8, a, "--no-refine-tm")) {
            opts.refine_tm = false;
        } else if (std.mem.eql(u8, a, "--rerank")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            if (std.mem.eql(u8, args[i], "tm")) {
                opts.rerank = .tm;
            } else if (std.mem.eql(u8, args[i], "lol")) {
                opts.rerank = .lol;
            } else return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--lol-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            if (std.mem.eql(u8, args[i], "single")) {
                opts.lol_mode = .single;
            } else if (std.mem.eql(u8, args[i], "multi")) {
                opts.lol_mode = .multi;
            } else return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--mask-x")) {
            mask_x = true;
        } else if (std.mem.eql(u8, a, "--altloc")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            altloc = try parseAltloc(args[i]);
        } else if (std.mem.eql(u8, a, "--w-3di")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            w_3di = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--w-aa")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            w_aa = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--gap-open")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            gap_open = try std.fmt.parseInt(i16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--gap-extend")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            gap_extend = try std.fmt.parseInt(i16, args[i], 10);
        } else if (std.mem.startsWith(u8, a, "-")) {
            printStderr(io, "Unknown search flag: {s}\n", .{a});
            return error.InvalidArgument;
        } else {
            query_path = a;
        }
    }

    const qp = query_path orelse {
        printStderr(io, "z3di search: missing query structure\n", .{});
        return error.MissingArgument;
    };
    const dp = db_path orelse {
        printStderr(io, "z3di search: missing --db <db.z3di>\n", .{});
        return error.MissingArgument;
    };

    const params = try loadModelParams(allocator, io, environ, weights_dir);
    opts.scoring = z3di.align_sw.ScoringParams.init(&params.sub.mat, params.sub.lambda, w_3di, w_aa, gap_open, gap_extend);

    const t0 = std.Io.Clock.awake.now(io);
    var database = try z3di.db.Database.openMapped(allocator, io, dp);
    defer database.deinit();

    var q_struct = try z3di.structure.loadFile(allocator, io, qp, .{ .altloc = altloc });
    defer q_struct.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();

    if (!format_jsonl) {
        try out.writer.writeAll("query\ttarget\tsw_score\tbitscore\tevalue\taa_id\ts3di_id\taln_len\tq_cov\tt_cov\ttm_query\ttm_target\ttm_max\trmsd\tlol_score\tlol_norm\tkmer_hits\n");
    }

    var total_hits: usize = 0;
    var last_cands: usize = 0;
    for (q_struct.chains) |ch| {
        if (ch.len() < 3) continue;
        var enc_res = try z3di.encoder.encodeChain(allocator, ch.ca, ch.n, ch.c, ch.cb, ch.ca_bfactor, &params.encoder, .{ .mask_x = mask_x });
        defer enc_res.deinit(allocator);

        const q_ca = try allocator.alloc(geom.Vec3, ch.len());
        defer allocator.free(q_ca);
        for (ch.ca, 0..) |p, k| q_ca[k] = .{ .x = p.x, .y = p.y, .z = p.z };

        const q_name = try formatEntryName(allocator, q_struct.name, ch.chain_id, q_struct.chains.len);
        defer allocator.free(q_name);

        var res = try z3di.search.searchQuery(allocator, &database, ch.aa_idx, enc_res.states, q_ca, opts);
        defer res.deinit(allocator);
        last_cands = res.stats.prefilter_candidates;

        for (res.hits) |h| {
            total_hits += 1;
            if (format_jsonl) {
                try out.writer.print(
                    "{{\"query\":\"{s}\",\"target\":\"{s}\",\"sw_score\":{d},\"bitscore\":{d:.2},\"evalue\":{e:.3},\"aa_id\":{d:.4},\"s3di_id\":{d:.4},\"aln_len\":{d},\"q_cov\":{d:.4},\"t_cov\":{d:.4},\"tm_query\":{d:.5},\"tm_target\":{d:.5},\"tm_max\":{d:.5},\"rmsd\":{d:.4},\"lol_score\":{d:.2},\"lol_norm\":{d:.4},\"kmer_hits\":{d}}}\n",
                    .{ q_name, h.target_name, h.sw_score, h.bitscore, h.evalue, h.aa_id, h.s3di_id, h.aln_len, h.q_cov, h.t_cov, h.tm_query, h.tm_target, h.tm_max, h.rmsd, h.lol_score, h.lol_norm, h.kmer_hits },
                );
            } else {
                try out.writer.print(
                    "{s}\t{s}\t{d}\t{d:.2}\t{e:.3}\t{d:.4}\t{d:.4}\t{d}\t{d:.4}\t{d:.4}\t{d:.5}\t{d:.5}\t{d:.5}\t{d:.4}\t{d:.2}\t{d:.4}\t{d}\n",
                    .{ q_name, h.target_name, h.sw_score, h.bitscore, h.evalue, h.aa_id, h.s3di_id, h.aln_len, h.q_cov, h.t_cov, h.tm_query, h.tm_target, h.tm_max, h.rmsd, h.lol_score, h.lol_norm, h.kmer_hits },
                );
            }
        }
    }

    const t1 = std.Io.Clock.awake.now(io);
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    printStderr(io, "Searched {d} chains against {d} DB entries ({d} cands) -> {d} hits in {d:.2} ms\n", .{
        q_struct.chains.len, database.entryCount(), last_cands, total_hits, ms,
    });
    try writeOutputBytes(io, out_path, out.written());
}

fn runCluster(allocator: Allocator, io: std.Io, environ: *const std.process.Environ.Map, args: []const []const u8) !void {
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_dir: ?[]const u8 = null;
    var opts = z3di.cluster.ClusterOptions{ .scoring = undefined };
    var min_len: usize = 5;
    var altloc: z3di.structure.AltlocMode = .best;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            weights_dir = args[i];
        } else if (std.mem.eql(u8, a, "--min-tm")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.min_tm = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--cov")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.min_cov = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--threads")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--min-len")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            min_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--altloc")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            altloc = try parseAltloc(args[i]);
        } else if (std.mem.startsWith(u8, a, "-")) {
            printStderr(io, "Unknown cluster flag: {s}\n", .{a});
            return error.InvalidArgument;
        } else {
            input_path = a;
        }
    }

    const inp = input_path orelse {
        printStderr(io, "z3di cluster: missing directory or .z3di DB path\n", .{});
        return error.MissingArgument;
    };

    const params = try loadModelParams(allocator, io, environ, weights_dir);
    opts.scoring = z3di.align_sw.ScoringParams.init(&params.sub.mat, params.sub.lambda, 2.1, 1.4, 25, 3);

    const t0 = std.Io.Clock.awake.now(io);
    var database: z3di.db.Database = undefined;
    if (!isDir(io, inp) and std.mem.endsWith(u8, inp, ".z3di")) {
        database = try z3di.db.Database.openMapped(allocator, io, inp);
    } else {
        const files = try collectStructureFiles(allocator, io, inp);
        defer {
            for (files) |f| allocator.free(f);
            allocator.free(files);
        }
        const entries = try buildEntriesFromFiles(allocator, io, files, &params.encoder, altloc, false, min_len, opts.threads);
        defer {
            for (entries) |*e| e.deinit(allocator);
            allocator.free(entries);
        }
        const bytes = try z3di.db.buildBytes(allocator, entries);
        database = try z3di.db.Database.openSlice(bytes);
        database.owned_bytes = bytes;
        database.allocator = allocator;
    }
    defer database.deinit();

    var res = try z3di.cluster.clusterDatabase(allocator, &database, opts);
    defer res.deinit(allocator);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try out.writer.writeAll("representative\tmember\ttm_score\trmsd\tcov\n");
    for (res.assignments) |a| {
        try out.writer.print("{s}\t{s}\t{d:.5}\t{d:.4}\t{d:.4}\n", .{ a.rep_name, a.member_name, a.tm_score, a.rmsd, a.cov });
    }

    const t1 = std.Io.Clock.awake.now(io);
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    printStderr(io, "Clustered {d} entries into {d} clusters (min_tm={d:.2}, cov={d:.2}) in {d:.2} ms\n", .{
        database.entryCount(), res.num_clusters, opts.min_tm, opts.min_cov, ms,
    });
    try writeOutputBytes(io, out_path, out.written());
}

fn runMsta(allocator: Allocator, io: std.Io, environ: *const std.process.Environ.Map, args: []const []const u8) !void {
    var input_paths: std.ArrayList([]const u8) = .empty;
    defer input_paths.deinit(allocator);
    var out_aa: ?[]const u8 = null;
    var out_3di: ?[]const u8 = null;
    var out_pdb: ?[]const u8 = null;
    var out_cif: ?[]const u8 = null;
    var weights_dir: ?[]const u8 = null;
    var opts = z3di.msta.MstaOptions{ .mat3di = undefined };
    var first_chain = false;
    var select_chain: ?[]const u8 = null;
    var mask_x = false;
    var altloc: z3di.structure.AltlocMode = .best;
    var min_len: usize = 5;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--out-aa")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_aa = args[i];
        } else if (std.mem.eql(u8, a, "--out-3di")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_3di = args[i];
        } else if (std.mem.eql(u8, a, "--out-pdb")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_pdb = args[i];
        } else if (std.mem.eql(u8, a, "--out-cif")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            out_cif = args[i];
        } else if (std.mem.eql(u8, a, "--weights-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            weights_dir = args[i];
        } else if (std.mem.eql(u8, a, "--tree")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            if (std.mem.eql(u8, args[i], "mst")) {
                opts.tree = .mst;
            } else if (std.mem.eql(u8, args[i], "upgma")) {
                opts.tree = .upgma;
            } else return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--refine")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.refine_iters = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--first-chain")) {
            first_chain = true;
        } else if (std.mem.eql(u8, a, "--chain")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            select_chain = args[i];
        } else if (std.mem.eql(u8, a, "--mask-x")) {
            mask_x = true;
        } else if (std.mem.eql(u8, a, "--altloc")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            altloc = try parseAltloc(args[i]);
        } else if (std.mem.eql(u8, a, "--min-len")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            min_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--threads")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--w-3di")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.w_3di = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--w-aa")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.w_aa = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--gap-open")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.gap_open = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--gap-extend")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.gap_extend = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.startsWith(u8, a, "-")) {
            printStderr(io, "Unknown msta flag: {s}\n", .{a});
            return error.InvalidArgument;
        } else {
            try input_paths.append(allocator, a);
        }
    }

    if (input_paths.items.len == 0) {
        printStderr(io, "z3di msta: missing input structure files or directory\n", .{});
        return error.MissingArgument;
    }

    const params = try loadModelParams(allocator, io, environ, weights_dir);
    opts.mat3di = &params.sub.mat;
    opts.mat3di_lambda = params.sub.lambda;

    const t0 = std.Io.Clock.awake.now(io);
    var files: std.ArrayList([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    for (input_paths.items) |ip| {
        const collected = try collectStructureFiles(allocator, io, ip);
        defer allocator.free(collected);
        for (collected) |f| try files.append(allocator, f);
    }

    const OwnedMstaChain = struct {
        name: []u8,
        aa: []u8,
        aa_idx: []u8,
        s3di: []u8,
        s3di_idx: []u8,
        ca: []geom.Vec3,
        n_atom: []geom.Vec3,
        c_atom: []geom.Vec3,
        cb_atom: []geom.Vec3,
        res_seq: []i32,
        bfactor: []f32,

        fn deinit(self: *@This(), alloc: Allocator) void {
            alloc.free(self.name);
            alloc.free(self.aa);
            alloc.free(self.aa_idx);
            alloc.free(self.s3di);
            alloc.free(self.s3di_idx);
            alloc.free(self.ca);
            alloc.free(self.n_atom);
            alloc.free(self.c_atom);
            alloc.free(self.cb_atom);
            alloc.free(self.res_seq);
            alloc.free(self.bfactor);
        }
    };

    var owned: std.ArrayList(OwnedMstaChain) = .empty;
    defer {
        for (owned.items) |*oc| oc.deinit(allocator);
        owned.deinit(allocator);
    }

    for (files.items) |fpath| {
        var st = z3di.structure.loadFile(allocator, io, fpath, .{ .altloc = altloc }) catch |err| {
            printStderr(io, "warn: failed to load {s}: {}\n", .{ fpath, err });
            continue;
        };
        defer st.deinit(allocator);

        var added_from_file: usize = 0;
        for (st.chains) |ch| {
            if (ch.len() < min_len) continue;
            if (select_chain) |want_cid| {
                if (!std.mem.eql(u8, ch.chain_id, want_cid)) continue;
            }
            var enc_res = try z3di.encoder.encodeChain(allocator, ch.ca, ch.n, ch.c, ch.cb, ch.ca_bfactor, &params.encoder, .{ .mask_x = mask_x });
            defer enc_res.deinit(allocator);

            const name = try formatEntryName(allocator, st.name, ch.chain_id, st.chains.len);
            errdefer allocator.free(name);
            const aa_dup = try allocator.dupe(u8, ch.aa);
            errdefer allocator.free(aa_dup);
            const aa_idx_dup = try allocator.dupe(u8, ch.aa_idx);
            errdefer allocator.free(aa_idx_dup);
            const s3_dup = try allocator.dupe(u8, enc_res.chars);
            errdefer allocator.free(s3_dup);
            const s3_idx_dup = try allocator.dupe(u8, enc_res.states);
            errdefer allocator.free(s3_idx_dup);

            const ca_buf = try allocator.alloc(geom.Vec3, ch.len());
            errdefer allocator.free(ca_buf);
            const n_buf = try allocator.alloc(geom.Vec3, ch.len());
            errdefer allocator.free(n_buf);
            const c_buf = try allocator.alloc(geom.Vec3, ch.len());
            errdefer allocator.free(c_buf);
            const cb_buf = try allocator.alloc(geom.Vec3, ch.len());
            errdefer allocator.free(cb_buf);
            for (0..ch.len()) |k| {
                ca_buf[k] = .{ .x = ch.ca[k].x, .y = ch.ca[k].y, .z = ch.ca[k].z };
                n_buf[k] = .{ .x = ch.n[k].x, .y = ch.n[k].y, .z = ch.n[k].z };
                c_buf[k] = .{ .x = ch.c[k].x, .y = ch.c[k].y, .z = ch.c[k].z };
                cb_buf[k] = .{ .x = ch.cb[k].x, .y = ch.cb[k].y, .z = ch.cb[k].z };
            }
            const rs_dup = try allocator.dupe(i32, ch.res_seq);
            errdefer allocator.free(rs_dup);
            const bf_dup = try allocator.dupe(f32, ch.ca_bfactor);
            errdefer allocator.free(bf_dup);

            try owned.append(allocator, .{
                .name = name,
                .aa = aa_dup,
                .aa_idx = aa_idx_dup,
                .s3di = s3_dup,
                .s3di_idx = s3_idx_dup,
                .ca = ca_buf,
                .n_atom = n_buf,
                .c_atom = c_buf,
                .cb_atom = cb_buf,
                .res_seq = rs_dup,
                .bfactor = bf_dup,
            });
            added_from_file += 1;
            if (first_chain and added_from_file >= 1) break;
        }
    }

    if (owned.items.len < 2) {
        printStderr(io, "z3di msta: need at least 2 protein chains (found {d})\n", .{owned.items.len});
        return error.InvalidArgument;
    }

    const inputs = try allocator.alloc(z3di.msta.MstaInput, owned.items.len);
    defer allocator.free(inputs);
    for (owned.items, 0..) |oc, idx| {
        inputs[idx] = .{
            .name = oc.name,
            .aa = oc.aa,
            .aa_idx = oc.aa_idx,
            .s3di = oc.s3di,
            .s3di_idx = oc.s3di_idx,
            .ca = oc.ca,
            .n_atom = oc.n_atom,
            .c_atom = oc.c_atom,
            .cb_atom = oc.cb_atom,
            .res_seq = oc.res_seq,
            .bfactor = oc.bfactor,
        };
    }

    var res = try z3di.msta.runMsta(allocator, inputs, opts);
    defer res.deinit(allocator);

    const t1 = std.Io.Clock.awake.now(io);
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    if (out_aa) |p| {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try z3di.msta.writeFasta(&buf.writer, inputs, &res, false);
        try writeOutputBytes(io, p, buf.written());
    }
    if (out_3di) |p| {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try z3di.msta.writeFasta(&buf.writer, inputs, &res, true);
        try writeOutputBytes(io, p, buf.written());
    }
    if (out_pdb) |p| {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try z3di.msta.writeSuperposedPdb(&buf.writer, inputs, &res);
        try writeOutputBytes(io, p, buf.written());
    }
    if (out_cif) |p| {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try z3di.msta.writeSuperposedCif(&buf.writer, inputs, &res);
        try writeOutputBytes(io, p, buf.written());
    }
    if (out_aa == null and out_3di == null and out_pdb == null and out_cif == null) {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try z3di.msta.writeFasta(&buf.writer, inputs, &res, false);
        try writeOutputBytes(io, null, buf.written());
    }

    printStderr(io, "MSTA aligned {d} chains -> {d} cols (core={d}, ref={s}) | col_lddt={d:.4} pair_lddt={d:.4} pair_tm={d:.4} | refine_acc={d}/{d} | tree={s} | {d:.2} ms\n", .{
        res.stats.num_seqs,
        res.stats.aln_cols,
        res.stats.core_cols,
        inputs[res.stats.ref_idx].name,
        res.stats.mean_col_lddt,
        res.stats.mean_pair_lddt,
        res.stats.mean_pair_tm,
        res.stats.refine_accepted,
        opts.refine_iters,
        @tagName(opts.tree),
        ms,
    });
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len < 2) {
        printStderr(io, usage_text, .{build_options.version});
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        var buf: [4096]u8 = undefined;
        var w = std.Io.File.stdout().writer(io, &buf);
        try w.interface.print(usage_text, .{build_options.version});
        try w.interface.flush();
    } else if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version")) {
        var buf: [256]u8 = undefined;
        var w = std.Io.File.stdout().writer(io, &buf);
        try w.interface.print("z3di {s}\n", .{build_options.version});
        try w.interface.flush();
    } else if (std.mem.eql(u8, cmd, "fetch-weights")) {
        try runFetchWeights(alloc, io, init.environ_map, args[2..]);
    } else if (std.mem.eql(u8, cmd, "encode")) {
        try runEncode(alloc, io, init.environ_map, args[2..]);
    } else if (std.mem.eql(u8, cmd, "index")) {
        try runIndex(alloc, io, init.environ_map, args[2..]);
    } else if (std.mem.eql(u8, cmd, "search")) {
        try runSearch(alloc, io, init.environ_map, args[2..]);
    } else if (std.mem.eql(u8, cmd, "cluster")) {
        try runCluster(alloc, io, init.environ_map, args[2..]);
    } else if (std.mem.eql(u8, cmd, "msta")) {
        try runMsta(alloc, io, init.environ_map, args[2..]);
    } else {
        printStderr(io, "Unknown subcommand: {s}\n\n" ++ usage_text, .{ cmd, build_options.version });
        std.process.exit(1);
    }
}
