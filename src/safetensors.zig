const std = @import("std");
const c = @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/mman.h");
    @cInclude("sys/stat.h");
    @cInclude("unistd.h");
});

pub const TensorMeta = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    data_start: u64,
    data_end: u64,

    pub fn byteLen(self: TensorMeta) u64 {
        return self.data_end - self.data_start;
    }
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    fd: c_int,
    mapped: []align(std.heap.page_size_min) const u8,
    data_base: usize,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: []TensorMeta,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);

        const fd = c.open(path_z.ptr, c.O_RDONLY);
        if (fd < 0) return error.FileOpenFailed;
        errdefer _ = c.close(fd);

        var st: c.struct_stat = undefined;
        if (c.fstat(fd, &st) != 0) return error.StatFailed;
        const file_size: usize = @intCast(st.st_size);
        if (file_size < 8) return error.InvalidSafetensors;

        const ptr = c.mmap(null, file_size, c.PROT_READ, c.MAP_PRIVATE, fd, 0);
        if (ptr == c.MAP_FAILED) return error.MmapFailed;
        const mapped: []align(std.heap.page_size_min) const u8 = @as([*]align(std.heap.page_size_min) const u8, @ptrCast(@alignCast(ptr)))[0..file_size];
        errdefer _ = c.munmap(@constCast(@ptrCast(mapped.ptr)), mapped.len);

        const header_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (8 + header_len > file_size) return error.InvalidSafetensors;

        const header_slice = mapped[8 .. 8 + @as(usize, @intCast(header_len))];
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_slice, .{});
        errdefer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };

        var list: std.ArrayList(TensorMeta) = .empty;
        errdefer {
            for (list.items) |t| allocator.free(t.shape);
            list.deinit(allocator);
        }

        var it = root.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => continue,
            };
            const dtype_val = obj.get("dtype") orelse continue;
            const shape_val = obj.get("shape") orelse continue;
            const offs_val = obj.get("data_offsets") orelse continue;

            const dtype = switch (dtype_val) {
                .string => |s| s,
                else => continue,
            };
            const shape_arr = switch (shape_val) {
                .array => |a| a.items,
                else => continue,
            };
            const offs_arr = switch (offs_val) {
                .array => |a| a.items,
                else => continue,
            };
            if (offs_arr.len != 2) continue;

            const shape = try allocator.alloc(u64, shape_arr.len);
            for (shape_arr, 0..) |sv, idx| {
                shape[idx] = switch (sv) {
                    .integer => |n| @intCast(n),
                    else => 0,
                };
            }
            const start_off: u64 = switch (offs_arr[0]) {
                .integer => |n| @intCast(n),
                else => 0,
            };
            const end_off: u64 = switch (offs_arr[1]) {
                .integer => |n| @intCast(n),
                else => 0,
            };

            try list.append(allocator, .{
                .name = name,
                .dtype = dtype,
                .shape = shape,
                .data_start = start_off,
                .data_end = end_off,
            });
        }

        return SafetensorsFile{
            .allocator = allocator,
            .fd = fd,
            .mapped = mapped,
            .data_base = 8 + @as(usize, @intCast(header_len)),
            .parsed_json = parsed,
            .tensors = try list.toOwnedSlice(allocator),
        };
    }

    pub fn tensorBytes(self: *const SafetensorsFile, meta: TensorMeta) []const u8 {
        const s = self.data_base + @as(usize, @intCast(meta.data_start));
        const e = self.data_base + @as(usize, @intCast(meta.data_end));
        return self.mapped[s..e];
    }

    /// Evicts a copied tensor's clean file pages from the Linux page cache (preserving PLE shards
    /// in the same file!) so loading 20+ GiB checkpoints never doubles RAM footprint or triggers swap.
    pub fn releaseTensorPages(self: *const SafetensorsFile, meta: TensorMeta) void {
        const len = meta.data_end - meta.data_start;
        if (len < 65536) return;
        const off = @as(u64, self.data_base) + meta.data_start;
        _ = c.posix_fadvise(self.fd, @intCast(off), @intCast(len), c.POSIX_FADV_DONTNEED);
    }

    pub fn deinit(self: *SafetensorsFile) void {
        for (self.tensors) |t| self.allocator.free(t.shape);
        self.allocator.free(self.tensors);
        self.parsed_json.deinit();
        _ = c.munmap(@constCast(@ptrCast(self.mapped.ptr)), self.mapped.len);
        _ = c.close(self.fd);
    }
};
