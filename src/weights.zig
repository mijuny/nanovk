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
    slab_idx: u16 = 0,
    is_vram: bool = false,
    slab_off: u64 = 0,
};

/// Chunked 512 MiB UMA / hybrid discrete-VRAM + pinned-RAM slab allocator for GPU weights
/// (keeps vkAllocateMemory count ~30 even for 20+ GB checkpoints, with 256-byte BDA alignment).
pub const WeightStore = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    slabs: std.ArrayList(vk_ctx.GpuBuf),
    host_pack_slab: ?usize,
    cur_offset: u64,
    slab_size: u64,
    vram_slabs: std.ArrayList(vk_ctx.GpuBuf),
    vram_pack_slab: ?usize,
    vram_cur_offset: u64,
    vram_slab_size: u64,
    vram_budget_bytes: u64,
    compositor_reserve_bytes: u64,
    explicit_vram_cap_bytes: ?u64,
    vram_alloc_bytes: u64,
    vram_bytes: u64,
    keep_trunk_moe_in_ram: bool,
    host_bytes: u64,
    total_bytes: u64,
    map: std.StringHashMap(TensorGpu),
    owned_keys: std.ArrayList([]u8),

    fn parseEnvU64(name: [*:0]const u8) ?u64 {
        const val_z = std.c.getenv(name) orelse return null;
        const val = std.mem.sliceTo(val_z, 0);
        return std.fmt.parseInt(u64, val, 10) catch null;
    }

    pub fn defaultCompositorReserve(has_display: bool, device_local_bytes: u64, explicit_reserve_mb: ?u64) u64 {
        if (explicit_reserve_mb) |mb| {
            return mb * 1024 * 1024;
        }
        // Keep 1 GiB headroom for Wayland/X11 compositor & 4K lock/swapchain allocations
        // when a display session is active or on <=12 GiB desktop-class discrete GPUs.
        // Set NANOVK_VRAM_RESERVE_MB=0 on dedicated headless hosts for maximum cache size.
        if (has_display or device_local_bytes <= 12 * 1024 * 1024 * 1024) {
            return 1024 * 1024 * 1024;
        }
        return 0;
    }

    pub fn computeVramBudget(avail: u64, reserve: u64, compositor_reserve: u64, explicit_vram_mb: ?u64) u64 {
        const total_reserve = reserve +| compositor_reserve;
        const auto_budget: u64 = if (avail > total_reserve)
            avail - total_reserve
        else if (avail > reserve)
            (avail - reserve) / 2
        else
            0;
        if (explicit_vram_mb) |mb| {
            const cap = mb * 1024 * 1024;
            return @min(cap, auto_budget);
        }
        return auto_budget;
    }

    pub fn init(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx) WeightStore {
        return initWithReserve(allocator, ctx, 1536 * 1024 * 1024);
    }

    pub fn initWithReserve(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, vram_reserve_bytes: u64) WeightStore {
        const has_display = (std.c.getenv("WAYLAND_DISPLAY") != null) or (std.c.getenv("DISPLAY") != null);
        const compositor_reserve = if (ctx.info.is_discrete)
            defaultCompositorReserve(has_display, ctx.info.device_local_bytes, parseEnvU64("NANOVK_VRAM_RESERVE_MB"))
        else
            0;
        const explicit_vram_mb = parseEnvU64("NANOVK_VRAM_MB");
        const budget = if (ctx.info.is_discrete)
            computeVramBudget(ctx.info.device_local_avail_bytes, vram_reserve_bytes, compositor_reserve, explicit_vram_mb)
        else
            0;
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .slabs = .empty,
            .host_pack_slab = null,
            .cur_offset = 0,
            .slab_size = 128 * 1024 * 1024, // 128 MiB pack slabs for small/medium tensors; >= 64 MiB tensors get exact-sized slabs
            .vram_slabs = .empty,
            .vram_pack_slab = null,
            .vram_cur_offset = 0,
            .vram_slab_size = 128 * 1024 * 1024, // 128 MiB pack slabs for small/medium tensors
            .vram_budget_bytes = budget,
            .compositor_reserve_bytes = compositor_reserve,
            .explicit_vram_cap_bytes = if (explicit_vram_mb) |mb| mb * 1024 * 1024 else null,
            .vram_alloc_bytes = 0,
            .vram_bytes = 0,
            .keep_trunk_moe_in_ram = false,
            .host_bytes = 0,
            .total_bytes = 0,
            .map = std.StringHashMap(TensorGpu).init(allocator),
            .owned_keys = .empty,
        };
    }

    pub fn deinit(self: *WeightStore) void {
        for (self.slabs.items) |s| self.ctx.freeBuf(s);
        self.slabs.deinit(self.allocator);
        for (self.vram_slabs.items) |s| self.ctx.freeBuf(s);
        self.vram_slabs.deinit(self.allocator);
        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.deinit(self.allocator);
        self.map.deinit();
    }

    pub fn remainingVramBudget(self: *const WeightStore) u64 {
        return self.vram_budget_bytes -| self.vram_alloc_bytes;
    }

    pub fn bufAndOff(self: *const WeightStore, t: TensorGpu) struct { buf: vk_ctx.GpuBuf, off: u64 } {
        const list = if (t.is_vram) self.vram_slabs.items else self.slabs.items;
        return .{ .buf = list[t.slab_idx], .off = t.slab_off };
    }

    fn allocBytes(self: *WeightStore, nbytes: u64) !struct { addr: u64, dst: [*]u8, slab_idx: u16, slab_off: u64 } {
        const aligned = (nbytes + 255) & ~@as(u64, 255);
        // Large tensors (>= 64 MiB, e.g. MoE expert weights & lm_head) get exact-sized
        // UMA/host slabs so multi-hundred-MiB tensors don't waste gigabytes of slab tail slack.
        if (aligned >= 64 * 1024 * 1024) {
            const slab = try self.ctx.allocBuf(aligned);
            try self.slabs.append(self.allocator, slab);
            const sidx: u16 = @intCast(self.slabs.items.len - 1);
            self.host_bytes += aligned;
            self.total_bytes += aligned;
            return .{
                .addr = slab.addr,
                .dst = slab.mapped,
                .slab_idx = sidx,
                .slab_off = 0,
            };
        }
        const need_new = if (self.host_pack_slab) |idx|
            self.cur_offset + aligned > self.slabs.items[idx].size
        else
            true;
        if (need_new) {
            const sz = @max(self.slab_size, aligned);
            const slab = try self.ctx.allocBuf(sz);
            try self.slabs.append(self.allocator, slab);
            self.host_pack_slab = self.slabs.items.len - 1;
            self.cur_offset = 0;
        }
        const sidx: u16 = @intCast(self.host_pack_slab.?);
        const slab = self.slabs.items[sidx];
        const off = self.cur_offset;
        self.cur_offset += aligned;
        self.host_bytes += aligned;
        self.total_bytes += aligned;
        return .{
            .addr = slab.addr + off,
            .dst = slab.mapped + @as(usize, @intCast(off)),
            .slab_idx = sidx,
            .slab_off = off,
        };
    }

    fn allocVramAndUpload(self: *WeightStore, staging: vk_ctx.GpuBuf, src: []const u8) !?struct { addr: u64, slab_idx: u16, slab_off: u64 } {
        const aligned = (src.len + 255) & ~@as(u64, 255);
        // Large tensors (>= 64 MiB, e.g. lm_head 384 MiB & switch_mlp weights 128 MiB) get exact-sized
        // VRAM allocations so zero tail bytes are wasted inside fixed-size packing slabs!
        if (aligned >= 64 * 1024 * 1024) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            const slab = self.ctx.allocDeviceBuf(aligned) catch {
                self.vram_budget_bytes = self.vram_alloc_bytes;
                return null;
            };
            try self.vram_slabs.append(self.allocator, slab);
            try self.ctx.uploadBufWithStaging(staging, slab, 0, src);
            self.vram_alloc_bytes += slab.size;
            self.vram_bytes += aligned;
            self.total_bytes += aligned;
            return .{ .addr = slab.addr, .slab_idx = @intCast(self.vram_slabs.items.len - 1), .slab_off = 0 };
        }
        const need_new = if (self.vram_pack_slab) |idx|
            self.vram_cur_offset + aligned > self.vram_slabs.items[idx].size
        else
            true;
        if (need_new) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            const remaining = self.vram_budget_bytes - self.vram_alloc_bytes;
            const sz = @max(@min(self.vram_slab_size, remaining), aligned);
            const slab = self.ctx.allocDeviceBuf(sz) catch {
                self.vram_budget_bytes = self.vram_alloc_bytes;
                return null;
            };
            try self.vram_slabs.append(self.allocator, slab);
            self.vram_pack_slab = self.vram_slabs.items.len - 1;
            self.vram_cur_offset = 0;
            self.vram_alloc_bytes += slab.size;
        }
        const sidx = self.vram_pack_slab.?;
        const slab = self.vram_slabs.items[sidx];
        const off = self.vram_cur_offset;
        try self.ctx.uploadBufWithStaging(staging, slab, off, src);
        self.vram_cur_offset += aligned;
        self.vram_bytes += aligned;
        self.total_bytes += aligned;
        return .{ .addr = slab.addr + off, .slab_idx = @intCast(sidx), .slab_off = off };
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

        const use_discrete = self.ctx.info.is_discrete and self.vram_budget_bytes > 0;
        var staging_opt: ?vk_ctx.GpuBuf = null;
        if (use_discrete) {
            staging_opt = try self.ctx.allocBuf(64 * 1024 * 1024);
        }
        defer if (staging_opt) |stg| self.ctx.freeBuf(stg);

        var loaded: usize = 0;
        for (sf.tensors) |t| {
            if (skip_prefix) |pref| {
                if (std.mem.startsWith(u8, t.name, pref)) continue;
            }
            if (skip_substr) |sub| {
                if (std.mem.indexOf(u8, t.name, sub) != null) continue;
            }
            const src = sf.tensorBytes(t);
            const need_host = src.len < 65536 or
                std.mem.indexOf(u8, t.name, "markov_head.rnn_proj.weight") != null or
                std.mem.indexOf(u8, t.name, "markov_head.hidden_out.weight") != null;
            var gpu_addr: u64 = 0;
            var t_slab_idx: u16 = 0;
            var t_slab_off: u64 = 0;
            var t_is_vram: bool = false;
            if (use_discrete and !need_host) {
                if (try self.allocVramAndUpload(staging_opt.?, src)) |vs| {
                    gpu_addr = vs.addr;
                    t_slab_idx = vs.slab_idx;
                    t_slab_off = vs.slab_off;
                    t_is_vram = true;
                }
            }
            if (gpu_addr == 0) {
                const slot = try self.allocBytes(src.len);
                @memcpy(slot.dst[0..src.len], src);
                gpu_addr = slot.addr;
                t_slab_idx = slot.slab_idx;
                t_slab_off = slot.slab_off;
            }
            sf.releaseTensorPages(t);

            const key_copy = try self.allocator.dupe(u8, t.name);
            try self.owned_keys.append(self.allocator, key_copy);

            const dt_copy = try self.allocator.dupe(u8, t.dtype);
            try self.owned_keys.append(self.allocator, dt_copy);

            var shape: [4]u64 = .{ 0, 0, 0, 0 };
            const nd: usize = @min(t.shape.len, 4);
            for (0..nd) |i| shape[i] = t.shape[i];

            try self.map.put(key_copy, .{
                .addr = gpu_addr,
                .bytes = src.len,
                .dtype = dt_copy,
                .shape = shape,
                .ndim = @intCast(nd),
                .slab_idx = t_slab_idx,
                .is_vram = t_is_vram,
                .slab_off = t_slab_off,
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
        const use_discrete = self.ctx.info.is_discrete and self.vram_budget_bytes > 0;
        var staging_opt: ?vk_ctx.GpuBuf = null;
        if (use_discrete) {
            staging_opt = try self.ctx.allocBuf(64 * 1024 * 1024);
        }
        defer if (staging_opt) |stg| self.ctx.freeBuf(stg);

        // On discrete GPUs, run 3 priority passes so VRAM holds the highest-bandwidth weights:
        //   Pass 0: hot non-MoE trunk (LM head, attention, GDN, hyper-connections, shared experts)
        //           (skips embed_tokens: 515 MiB that only reads 2 KiB/token -> pinned RAM!)
        //   Pass 1: MTP routed MoE (mtp.layers.0.mlp.switch_mlp: 432 MiB, hot on every MTP draft!)
        //   Pass 2: trunk routed MoE (switch_mlp) + embed_tokens -> packs remaining VRAM, spills rest to RAM.
        // Tiny tensors (< 64 KiB, e.g. 1D folded norms & PLE lookup metadata read on CPU via
        // hostPtr/hostPtrMut) stay in HOST_VISIBLE RAM (cached in GPU L2).
        const num_passes: usize = if (use_discrete) 3 else 1;
        for (0..num_passes) |pass| {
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

                    const is_switch_moe = std.mem.indexOf(u8, t.name, ".switch_mlp.") != null;
                    const is_inkling_moe = std.mem.indexOf(u8, t.name, ".mlp.experts.") != null;
                    const is_routed_moe = is_switch_moe or is_inkling_moe;
                    const is_embed = std.mem.indexOf(u8, t.name, "embed_tokens") != null;
                    const is_mtp_moe = is_switch_moe and (std.mem.startsWith(u8, t.name, "mtp.") or std.mem.indexOf(u8, t.name, ".mtp.") != null);
                    // For Inkling-2-Mini, core layers 6..17 are looped 3x/token (75% of all MoE visits!) -> Pass 1 VRAM priority!
                    const is_inkling_core_moe = is_inkling_moe and blk: {
                        const marker = ".layers.";
                        if (std.mem.indexOf(u8, t.name, marker)) |pos| {
                            const rest = t.name[pos + marker.len ..];
                            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                                if (std.fmt.parseInt(u32, rest[0..dot], 10)) |lidx| {
                                    break :blk (lidx >= 6 and lidx < 18);
                                } else |_| {}
                            }
                        }
                        break :blk false;
                    };
                    const is_inkling_l23_moe = is_inkling_moe and std.mem.indexOf(u8, t.name, ".layers.23.mlp.experts.") != null;
                    if (use_discrete) {
                        const target_pass: usize = if (!is_routed_moe and !is_embed) 0 else if (is_mtp_moe or is_inkling_l23_moe or is_inkling_core_moe) 1 else 2;
                        if (pass != target_pass) continue;
                    }

                    const src = sf.tensorBytes(t);
                    var gpu_addr: u64 = 0;
                    var t_slab_idx: u16 = 0;
                    var t_slab_off: u64 = 0;
                    var t_is_vram: bool = false;
                    // Pinning all 256 MTP routed experts (~432 MiB) in VRAM helps 12-16+ GB GPUs (0.33 ms draft)
                    // while on 8 GB GPUs those ~230 slots are far more valuable in the 40-layer trunk HotExpertCache.
                    const pin_mtp_vram = self.vram_budget_bytes >= 6 * 1024 * 1024 * 1024;
                    const skip_vram = is_embed or (is_routed_moe and !(is_mtp_moe and pin_mtp_vram) and !is_inkling_l23_moe and self.keep_trunk_moe_in_ram);
                    if (use_discrete and src.len >= 65536 and !skip_vram) {
                        if (try self.allocVramAndUpload(staging_opt.?, src)) |vs| {
                            gpu_addr = vs.addr;
                            t_slab_idx = vs.slab_idx;
                            t_slab_off = vs.slab_off;
                            t_is_vram = true;
                        }
                    }
                    if (gpu_addr == 0) {
                        const slot = try self.allocBytes(src.len);
                        @memcpy(slot.dst[0..src.len], src);
                        gpu_addr = slot.addr;
                        t_slab_idx = slot.slab_idx;
                        t_slab_off = slot.slab_off;
                    }
                    sf.releaseTensorPages(t);

                    const key_copy = try self.allocator.dupe(u8, t.name);
                    try self.owned_keys.append(self.allocator, key_copy);

                    const dt_copy = try self.allocator.dupe(u8, t.dtype);
                    try self.owned_keys.append(self.allocator, dt_copy);

                    var shape: [4]u64 = .{ 0, 0, 0, 0 };
                    const nd: usize = @min(t.shape.len, 4);
                    for (0..nd) |i| shape[i] = t.shape[i];

                    try self.map.put(key_copy, .{
                        .addr = gpu_addr,
                        .bytes = src.len,
                        .dtype = dt_copy,
                        .shape = shape,
                        .ndim = @intCast(nd),
                        .slab_idx = t_slab_idx,
                        .is_vram = t_is_vram,
                        .slab_off = t_slab_off,
                    });
                    total += 1;
                }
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

test "vram budget reserves compositor headroom and honors caps" {
    const MiB: u64 = 1024 * 1024;
    const GiB: u64 = 1024 * MiB;

    // 8 GiB desktop GPU with display: defaults to 1 GiB compositor reserve
    try std.testing.expectEqual(1 * GiB, WeightStore.defaultCompositorReserve(true, 8 * GiB, null));
    // 8 GiB GPU over SSH/TTY (no DISPLAY): still reserves 1 GiB on <=12 GiB cards
    try std.testing.expectEqual(1 * GiB, WeightStore.defaultCompositorReserve(false, 8 * GiB, null));
    // 32 GiB headless GPU: 0 compositor reserve by default
    try std.testing.expectEqual(@as(u64, 0), WeightStore.defaultCompositorReserve(false, 32 * GiB, null));
    // 32 GiB desktop GPU with display: 1 GiB compositor reserve
    try std.testing.expectEqual(1 * GiB, WeightStore.defaultCompositorReserve(true, 32 * GiB, null));
    // Explicit override to 0 disables compositor reserve
    try std.testing.expectEqual(@as(u64, 0), WeightStore.defaultCompositorReserve(true, 8 * GiB, 0));

    // Boot-time scenario: 7000 MiB free, 900 MiB model reserve, 1024 MiB compositor reserve, 3072 MiB cap
    try std.testing.expectEqual(3072 * MiB, WeightStore.computeVramBudget(7000 * MiB, 900 * MiB, 1024 * MiB, 3072));
    // Mid-session scenario: 4800 MiB free -> auto = 2876 MiB < 3072 MiB cap
    try std.testing.expectEqual(2876 * MiB, WeightStore.computeVramBudget(4800 * MiB, 900 * MiB, 1024 * MiB, 3072));
    // Tight VRAM: avail between reserve and total_reserve -> half of remaining above model reserve
    try std.testing.expectEqual(300 * MiB, WeightStore.computeVramBudget(1500 * MiB, 900 * MiB, 1024 * MiB, null));
    // Exhausted VRAM: avail <= model reserve -> 0 (spill weights to host RAM)
    try std.testing.expectEqual(@as(u64, 0), WeightStore.computeVramBudget(800 * MiB, 900 * MiB, 1024 * MiB, 3072));
}
