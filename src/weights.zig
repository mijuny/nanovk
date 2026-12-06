const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const safetensors = @import("safetensors.zig");
const c = @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/stat.h");
    @cInclude("unistd.h");
});

pub const TensorGpu = struct {
    addr: u64,
    bytes: u64,
    dtype: []const u8,
    shape: [4]u64,
    ndim: u8,
};

/// Chunked 512 MiB UMA slab allocator for GPU weights (keeps vkAllocateMemory count ~30
/// even for 15+ GB checkpoints, with 256-byte BDA alignment for every tensor).
pub const WeightStore = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    slabs: std.ArrayList(vk_ctx.GpuBuf),
    cur_offset: u64,
    slab_size: u64,
    total_bytes: u64,
    map: std.StringHashMap(TensorGpu),
    owned_keys: std.ArrayList([]u8),

    pub fn init(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx) WeightStore {
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .slabs = .empty,
            .cur_offset = 0,
            .slab_size = 512 * 1024 * 1024, // 512 MiB slabs (< 2 GiB, clean UMA allocation)
            .total_bytes = 0,
            .map = std.StringHashMap(TensorGpu).init(allocator),
            .owned_keys = .empty,
        };
    }

    pub fn deinit(self: *WeightStore) void {
        for (self.slabs.items) |s| self.ctx.freeBuf(s);
        self.slabs.deinit(self.allocator);
        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.deinit(self.allocator);
        self.map.deinit();
    }

    fn allocBytes(self: *WeightStore, nbytes: u64) !struct { addr: u64, dst: [*]u8 } {
        const aligned = (nbytes + 255) & ~@as(u64, 255);
        if (self.slabs.items.len == 0 or self.cur_offset + aligned > self.slabs.items[self.slabs.items.len - 1].size) {
            const sz = @max(self.slab_size, aligned);
            const slab = try self.ctx.allocBuf(sz);
            try self.slabs.append(self.allocator, slab);
            self.cur_offset = 0;
        }
        const slab = self.slabs.items[self.slabs.items.len - 1];
        const off = self.cur_offset;
        self.cur_offset += aligned;
        self.total_bytes += aligned;
        return .{
            .addr = slab.addr + off,
            .dst = slab.mapped + @as(usize, @intCast(off)),
        };
    }

    pub fn loadSafetensorsFile(
        self: *WeightStore,
        path: []const u8,
        skip_prefix: ?[]const u8,
    ) !usize {
        return self.loadSafetensorsFileFiltered(path, skip_prefix, null);
    }

    pub fn loadSafetensorsFileFiltered(
        self: *WeightStore,
        path: []const u8,
        skip_prefix: ?[]const u8,
        skip_substr: ?[]const u8,
    ) !usize {
        var sf = try safetensors.SafetensorsFile.open(self.allocator, path);
        defer sf.deinit();

        var loaded: usize = 0;
        for (sf.tensors) |t| {
            if (skip_prefix) |pref| {
                if (std.mem.startsWith(u8, t.name, pref)) continue;
            }
            if (skip_substr) |sub| {
                if (std.mem.indexOf(u8, t.name, sub) != null) continue;
            }
            const src = sf.tensorBytes(t);
            const slot = try self.allocBytes(src.len);
            @memcpy(slot.dst[0..src.len], src);

            const key_copy = try self.allocator.dupe(u8, t.name);
            try self.owned_keys.append(self.allocator, key_copy);

            const dt_copy = try self.allocator.dupe(u8, t.dtype);
            try self.owned_keys.append(self.allocator, dt_copy);

            var shape: [4]u64 = .{ 0, 0, 0, 0 };
            const nd: usize = @min(t.shape.len, 4);
            for (0..nd) |i| shape[i] = t.shape[i];

            try self.map.put(key_copy, .{
                .addr = slot.addr,
                .bytes = src.len,
                .dtype = dt_copy,
                .shape = shape,
                .ndim = @intCast(nd),
            });
            loaded += 1;
        }
        return loaded;
    }

    /// Loads all shards listed in `<model_dir>/model.safetensors.index.json`,
    /// skipping tensors matching `skip_prefix` (e.g. "model.vision_tower.").
    pub fn loadShardedDir(
        self: *WeightStore,
        model_dir: []const u8,
        skip_prefix: ?[]const u8,
    ) !usize {
        return self.loadShardedDirMultiFilter(model_dir, if (skip_prefix) |p| &[_][]const u8{p} else &[_][]const u8{}, &[_][]const u8{});
    }

    pub fn loadShardedDirMultiFilter(
        self: *WeightStore,
        model_dir: []const u8,
        skip_prefixes: []const []const u8,
        skip_substrs: []const []const u8,
    ) !usize {
        const idx_path = try std.fmt.allocPrint(self.allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer self.allocator.free(idx_path);

        const idx_bytes = try readAllFile(self.allocator, idx_path);
        defer self.allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, idx_bytes, .{});
        defer parsed.deinit();

        const wmap = parsed.value.object.get("weight_map").?.object;
        var seen = std.StringHashMap(void).init(self.allocator);
        defer seen.deinit();

        var shard_names: std.ArrayList([]const u8) = .empty;
        defer shard_names.deinit(self.allocator);

        var it = wmap.iterator();
        while (it.next()) |e| {
            const sname = e.value_ptr.*.string;
            if (!seen.contains(sname)) {
                try seen.put(sname, {});
                try shard_names.append(self.allocator, sname);
            }
        }
        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        var total: usize = 0;
        for (shard_names.items) |sname| {
            const full = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ model_dir, sname });
            defer self.allocator.free(full);

            var sf = try safetensors.SafetensorsFile.open(self.allocator, full);
            defer sf.deinit();

            for (sf.tensors) |t| {
                var skip = false;
                for (skip_prefixes) |pref| {
                    if (std.mem.startsWith(u8, t.name, pref)) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;
                for (skip_substrs) |sub| {
                    if (std.mem.indexOf(u8, t.name, sub) != null) {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;

                const src = sf.tensorBytes(t);
                const slot = try self.allocBytes(src.len);
                @memcpy(slot.dst[0..src.len], src);

                const key_copy = try self.allocator.dupe(u8, t.name);
                try self.owned_keys.append(self.allocator, key_copy);

                const dt_copy = try self.allocator.dupe(u8, t.dtype);
                try self.owned_keys.append(self.allocator, dt_copy);

                var shape: [4]u64 = .{ 0, 0, 0, 0 };
                const nd: usize = @min(t.shape.len, 4);
                for (0..nd) |i| shape[i] = t.shape[i];

                try self.map.put(key_copy, .{
                    .addr = slot.addr,
                    .bytes = src.len,
                    .dtype = dt_copy,
                    .shape = shape,
                    .ndim = @intCast(nd),
                });
                total += 1;
            }
        }
        return total;
    }

    pub fn hostPtrMut(self: *const WeightStore, t: TensorGpu) ![*]u8 {
        for (self.slabs.items) |slab| {
            if (t.addr >= slab.addr and t.addr < slab.addr + slab.size) {
                const off: usize = @intCast(t.addr - slab.addr);
                return slab.mapped + off;
            }
        }
        return error.MissingWeight;
    }

    pub fn get(self: *const WeightStore, name: []const u8) ?TensorGpu {
        return self.map.get(name);
    }

    pub fn require(self: *const WeightStore, name: []const u8) !TensorGpu {
        return self.map.get(name) orelse {
            std.debug.print("Missing required weight tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
    }

    pub fn requireFmt(self: *const WeightStore, comptime fmt: []const u8, args: anytype) !TensorGpu {
        var buf: [256]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return error.KeyTooLong;
        return self.require(key);
    }

    pub fn hostPtr(self: *const WeightStore, t: TensorGpu) ![*]const u8 {
        for (self.slabs.items) |slab| {
            if (t.addr >= slab.addr and t.addr < slab.addr + slab.size) {
                const off: usize = @intCast(t.addr - slab.addr);
                return slab.mapped + off;
            }
        }
        return error.MissingWeight;
    }
};

fn readAllFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, c.O_RDONLY);
    if (fd < 0) return error.FileOpenFailed;
    defer _ = c.close(fd);
    var st: c.struct_stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.StatFailed;
    const len: usize = @intCast(st.st_size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < len) {
        const n = c.read(fd, buf.ptr + off, len - off);
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}
