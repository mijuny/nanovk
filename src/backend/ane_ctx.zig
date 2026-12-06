const std = @import("std");
const c = @cImport({
    @cInclude("dlfcn.h");
    @cInclude("fcntl.h");
    @cInclude("stdlib.h");
    @cInclude("unistd.h");
});

pub const AneDevInfo = extern struct {
    abi_major: c_int,
    chip_family: u32,
    fd: c_int,
};

pub const AneBorrow = extern struct {
    dir: u32,
    pos: u32,
    bo_handle: u32,
};

pub const AneStats = struct {
    busy_ns: u64 = 0,
    jobs: u64 = 0,
};

// Pinned struct ane_nn offsets from omarchy-ane/libane/ane.h
const NN_SRC_COUNT_OFF: usize = 40; // offsetof(anec, src_count) inside nn->data? No, use __ane_src_size/__ane_dst_size!
const NN_CHANS_OFF: usize = 1720;
const BO_STRUCT_SIZE: usize = 32;
const NN_BIND_SRC_OFF: usize = 2776;
const NN_BIND_DST_OFF: usize = 2776 + 32;

const FnAneDeviceInfo = *const fn (c_int, *AneDevInfo) callconv(.c) c_int;
const FnAneInit = *const fn ([*:0]const u8, c_int) callconv(.c) ?*anyopaque;
const FnAneInitOn = *const fn ([*:0]const u8, c_int) callconv(.c) ?*anyopaque;
const FnAneFree = *const fn (?*anyopaque) callconv(.c) void;
const FnAneExec = *const fn (?*anyopaque) callconv(.c) c_int;
const FnAneExecBatch = *const fn (?*anyopaque, u32) callconv(.c) c_int;
const FnAneSize = *const fn (?*anyopaque, u32) callconv(.c) u64;
const FnAneTransfer = *const fn (?*anyopaque, ?*anyopaque, u32) callconv(.c) void;

pub const AneLib = struct {
    handle: *anyopaque,
    device_info: FnAneDeviceInfo,
    init_prog: FnAneInit,
    init_prog_on: FnAneInitOn,
    free_prog: FnAneFree,
    exec_prog: FnAneExec,
    exec_batch: FnAneExecBatch,
    src_size: FnAneSize,
    dst_size: FnAneSize,
    send_buf: FnAneTransfer,
    read_buf: FnAneTransfer,

    pub fn open() !AneLib {
        var handle: ?*anyopaque = null;
        if (c.getenv("ANE_LIBANE")) |env_p| {
            handle = c.dlopen(env_p, c.RTLD_NOW | c.RTLD_LOCAL);
        }
        const candidates = [_][*:0]const u8{
            "/home/mikko/src/omarchy-ane-main/libane/libane.so",
            "/usr/local/lib/libane.so",
            "/usr/lib/libane.so",
            "libane.so",
        };
        for (candidates) |path| {
            if (handle != null) break;
            handle = c.dlopen(path, c.RTLD_NOW | c.RTLD_LOCAL);
        }
        const h = handle orelse return error.LibAneNotFound;
        errdefer _ = c.dlclose(h);

        return .{
            .handle = h,
            .device_info = try sym(FnAneDeviceInfo, h, "ane_device_info"),
            .init_prog = try sym(FnAneInit, h, "__ane_init"),
            .init_prog_on = try sym(FnAneInitOn, h, "__ane_init_on"),
            .free_prog = try sym(FnAneFree, h, "__ane_free"),
            .exec_prog = try sym(FnAneExec, h, "ane_exec"),
            .exec_batch = try sym(FnAneExecBatch, h, "ane_exec_batch"),
            .src_size = try sym(FnAneSize, h, "__ane_src_size"),
            .dst_size = try sym(FnAneSize, h, "__ane_dst_size"),
            .send_buf = try sym(FnAneTransfer, h, "__ane_send"),
            .read_buf = try sym(FnAneTransfer, h, "__ane_read"),
        };
    }

    pub fn close(self: *AneLib) void {
        _ = c.dlclose(self.handle);
    }

    fn sym(comptime T: type, h: *anyopaque, name: [*:0]const u8) !T {
        const p = c.dlsym(h, name) orelse return error.LibAneSymbolMissing;
        return @ptrCast(@alignCast(p));
    }

    pub fn probeDevice(self: *const AneLib, dev_id: c_int) ?AneDevInfo {
        var info: AneDevInfo = .{ .abi_major = 0, .chip_family = 0, .fd = -1 };
        const rc = self.device_info(dev_id, &info);
        if (rc != 0) return null;
        if (info.fd >= 0) {
            _ = c.close(info.fd);
            info.fd = -1;
        }
        return info;
    }
};

pub fn readStats(dev_id: u32) AneStats {
    var path_buf: [128]u8 = undefined;
    const path = std.fmt.bufPrintZ(&path_buf, "/sys/class/accel/accel{d}/device/ane_stats", .{dev_id}) catch return .{};
    const fd = c.open(path.ptr, c.O_RDONLY);
    if (fd < 0) return .{};
    defer _ = c.close(fd);

    var buf: [512]u8 = undefined;
    const n = c.read(fd, &buf, buf.len);
    if (n <= 0) return .{};
    const text = buf[0..@intCast(n)];

    var st = AneStats{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \r\t");
        if (trimmed.len == 0) continue;
        var it = std.mem.tokenizeAny(u8, trimmed, " \t");
        const k = it.next() orelse continue;
        const v_str = it.next() orelse continue;
        const val = std.fmt.parseInt(u64, v_str, 10) catch continue;
        if (std.mem.eql(u8, k, "busy_ns")) st.busy_ns = val;
        if (std.mem.eql(u8, k, "jobs")) st.jobs = val;
    }
    return st;
}

pub const AneProg = struct {
    lib: *const AneLib,
    nn: *anyopaque,
    dev_id: u32,

    pub fn load(allocator: std.mem.Allocator, lib: *const AneLib, anec_path: []const u8, dev_id: u32) !AneProg {
        const path_z = try allocator.dupeZ(u8, anec_path);
        defer allocator.free(path_z);
        const nn = lib.init_prog(path_z.ptr, @intCast(dev_id)) orelse return error.AneInitFailed;
        return .{ .lib = lib, .nn = nn, .dev_id = dev_id };
    }

    pub fn deinit(self: *AneProg) void {
        self.lib.free_prog(self.nn);
    }

    pub fn srcSize(self: *const AneProg, idx: u32) u64 {
        return self.lib.src_size(self.nn, idx);
    }

    pub fn dstSize(self: *const AneProg, idx: u32) u64 {
        return self.lib.dst_size(self.nn, idx);
    }

    pub fn send(self: *const AneProg, idx: u32, data: []const u8) !void {
        const need = self.srcSize(idx);
        if (data.len < need) return error.AneBufferTooSmall;
        self.lib.send_buf(self.nn, @constCast(@ptrCast(data.ptr)), idx);
    }

    pub fn read(self: *const AneProg, idx: u32, out: []u8) !void {
        const need = self.dstSize(idx);
        if (out.len < need) return error.AneBufferTooSmall;
        self.lib.read_buf(self.nn, @ptrCast(out.ptr), idx);
    }

    /// Direct zero-copy pointer into the driver-mapped DMA input surface (skips __ane_send copy).
    pub fn srcMappedSlice(self: *const AneProg, idx: u32) ![]u8 {
        const nbytes: usize = @intCast(self.srcSize(idx));
        const ptr = try self.chanMap(0, idx);
        return ptr[0..nbytes];
    }

    /// Direct zero-copy pointer into the driver-mapped DMA output surface (skips __ane_read copy).
    pub fn dstMappedSlice(self: *const AneProg, idx: u32) ![]const u8 {
        const nbytes: usize = @intCast(self.dstSize(idx));
        const ptr = try self.chanMap(1, idx);
        return ptr[0..nbytes];
    }

    fn chanMap(self: *const AneProg, dir: u32, pos: u32) ![*]u8 {
        const base: [*]const u8 = @ptrCast(self.nn);
        const bind_off = if (dir == 0) NN_BIND_SRC_OFF else NN_BIND_DST_OFF;
        const bdx: usize = base[bind_off + pos];
        if (bdx >= 32) return error.AneBadChannelBind;
        const map_ptr_addr: *const usize = @ptrCast(@alignCast(base + NN_CHANS_OFF + bdx * BO_STRUCT_SIZE));
        if (map_ptr_addr.* == 0) return error.AneChannelUnmapped;
        return @ptrFromInt(map_ptr_addr.*);
    }

    pub fn exec(self: *const AneProg) !void {
        if (self.lib.exec_prog(self.nn) < 0) return error.AneExecFailed;
    }

    pub fn execBatch(self: *const AneProg, batch: u32) !void {
        if (self.lib.exec_batch(self.nn, batch) < 0) return error.AneExecFailed;
    }
};
