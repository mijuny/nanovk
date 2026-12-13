const std = @import("std");
pub const vk = @cImport({
    @cInclude("vulkan/vulkan.h");
});
const posix_sleep = @cImport({
    @cInclude("unistd.h");
});

pub const VkError = error{
    VkCallFailed,
    NoPhysicalDevice,
    RequestedGpuNotFound,
    NoComputeQueue,
    NoSuitableMemoryType,
    MissingBufferDeviceAddress,
};

fn vkCheck(res: vk.VkResult) VkError!void {
    if (res != vk.VK_SUCCESS) {
        std.debug.print("Vulkan error: VkResult = {d}\n", .{res});
        return VkError.VkCallFailed;
    }
}

pub const GpuBuf = struct {
    buffer: vk.VkBuffer,
    memory: vk.VkDeviceMemory,
    size: u64,
    addr: u64,
    mapped: [*]u8,
    is_host_visible: bool = true,

    pub fn slice(self: GpuBuf) []u8 {
        return self.mapped[0..@intCast(self.size)];
    }

    pub fn asSlice(self: GpuBuf, comptime T: type) []T {
        const count: usize = @intCast(self.size / @sizeOf(T));
        const ptr: [*]T = @ptrCast(@alignCast(self.mapped));
        return ptr[0..count];
    }
};

pub const ComputePipeline = struct {
    layout: vk.VkPipelineLayout,
    pipeline: vk.VkPipeline,
    push_size: u32,
};

pub const DeviceInfo = struct {
    name: [vk.VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
    name_len: usize,
    vendor_id: u32,
    driver_version: u32,
    api_version: u32,
    max_storage_buffer_range: u32,
    max_push_constants_size: u32,
    max_shared_memory_size: u32,
    subgroup_size: u32,
    native_subgroup_size: u32,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    force_subgroup_size_32: bool,
    has_compute_full_subgroups: bool,
    timestamp_period_ns: f32,
    heap0_bytes: u64,
    device_local_bytes: u64,
    device_local_avail_bytes: u64,
    device_local_heap_idx: u32,
    has_mem_budget: bool,
    host_visible_bytes: u64,
    is_discrete: bool,
    has_bda: bool,
    has_fp16: bool,
    has_int8: bool,
    has_storage_16bit: bool,
    has_storage_8bit: bool,
    has_coop_mat: bool,
    has_coop_mat_16x16: bool,
    has_coop_mat_8x16: bool,
    has_coop_mat_bf16: bool,
    has_apple_frag_rc: bool,
    has_pci_bus: bool,
    pci_domain: u32,
    pci_bus: u32,
    pci_device: u32,
    pci_function: u32,

    pub fn nameSlice(self: *const DeviceInfo) []const u8 {
        return self.name[0..self.name_len];
    }

    pub fn formatPciBus(self: *const DeviceInfo, buf: []u8) []const u8 {
        if (!self.has_pci_bus) return "unknown";
        return std.fmt.bufPrint(buf, "{x:0>4}:{x:0>2}:{x:0>2}.{x}", .{
            self.pci_domain,
            self.pci_bus,
            self.pci_device,
            self.pci_function,
        }) catch "unknown";
    }
};

const PciBusInfo = struct {
    valid: bool = false,
    domain: u32 = 0,
    bus: u32 = 0,
    device: u32 = 0,
    function: u32 = 0,
};

fn queryPciBusInfo(phys: vk.VkPhysicalDevice) PciBusInfo {
    var ext_count: u32 = 0;
    if (vk.vkEnumerateDeviceExtensionProperties(phys, null, &ext_count, null) != vk.VK_SUCCESS or ext_count == 0) {
        return .{};
    }
    var ext_buf: [1024]vk.VkExtensionProperties = undefined;
    var n_ext: u32 = @min(ext_count, ext_buf.len);
    const res = vk.vkEnumerateDeviceExtensionProperties(phys, null, &n_ext, &ext_buf);
    if (res != vk.VK_SUCCESS and res != vk.VK_INCOMPLETE) return .{};
    var has_ext = false;
    for (ext_buf[0..n_ext]) |ep| {
        if (std.mem.eql(u8, std.mem.sliceTo(&ep.extensionName, 0), "VK_EXT_pci_bus_info")) {
            has_ext = true;
            break;
        }
    }
    if (!has_ext) return .{};

    var pci_props = std.mem.zeroes(vk.VkPhysicalDevicePCIBusInfoPropertiesEXT);
    pci_props.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    var p2 = std.mem.zeroes(vk.VkPhysicalDeviceProperties2);
    p2.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &pci_props;
    vk.vkGetPhysicalDeviceProperties2(phys, &p2);
    return .{
        .valid = true,
        .domain = pci_props.pciDomain,
        .bus = pci_props.pciBus,
        .device = pci_props.pciDevice,
        .function = pci_props.pciFunction,
    };
}

/// Parses PCI bus strings like "0000:02:00.0", "00000000:02:00.0", or "02:00.0".
fn parsePciBusStr(raw: []const u8) ?PciBusInfo {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    const dot = std.mem.lastIndexOfScalar(u8, s, '.') orelse return null;
    const func = std.fmt.parseInt(u32, s[dot + 1 ..], 16) catch return null;
    const prefix = s[0..dot];
    var it = std.mem.splitScalar(u8, prefix, ':');
    const a = it.next() orelse return null;
    const b = it.next() orelse return null;
    if (it.next()) |c_part| {
        if (it.next() != null) return null;
        return .{
            .valid = true,
            .domain = std.fmt.parseInt(u32, a, 16) catch return null,
            .bus = std.fmt.parseInt(u32, b, 16) catch return null,
            .device = std.fmt.parseInt(u32, c_part, 16) catch return null,
            .function = func,
        };
    }
    return .{
        .valid = true,
        .domain = 0,
        .bus = std.fmt.parseInt(u32, a, 16) catch return null,
        .device = std.fmt.parseInt(u32, b, 16) catch return null,
        .function = func,
    };
}

test "parsePciBusStr parses standard PCI bus formats" {
    const p1 = parsePciBusStr("0000:02:00.0").?;
    try std.testing.expectEqual(@as(u32, 0), p1.domain);
    try std.testing.expectEqual(@as(u32, 2), p1.bus);
    try std.testing.expectEqual(@as(u32, 0), p1.device);
    try std.testing.expectEqual(@as(u32, 0), p1.function);

    const p2 = parsePciBusStr("00000000:63:00.1").?;
    try std.testing.expectEqual(@as(u32, 0), p2.domain);
    try std.testing.expectEqual(@as(u32, 0x63), p2.bus);
    try std.testing.expectEqual(@as(u32, 0), p2.device);
    try std.testing.expectEqual(@as(u32, 1), p2.function);

    const p3 = parsePciBusStr("01:00.0").?;
    try std.testing.expectEqual(@as(u32, 0), p3.domain);
    try std.testing.expectEqual(@as(u32, 1), p3.bus);
    try std.testing.expect(parsePciBusStr("invalid") == null);
}

pub const VkCtx = struct {
    instance: vk.VkInstance,
    phys: vk.VkPhysicalDevice,
    device: vk.VkDevice,
    queue: vk.VkQueue,
    queue_family: u32,
    cmd_pool: vk.VkCommandPool,
    cmd_buf: vk.VkCommandBuffer,
    fence: vk.VkFence,
    query_pool: vk.VkQueryPool,
    mem_props: vk.VkPhysicalDeviceMemoryProperties,
    info: DeviceInfo,

    pub fn init() !VkCtx {
        return initOpts(null);
    }

    pub fn initOpts(gpu_pci_bus: ?[]const u8) !VkCtx {
        const app_info = vk.VkApplicationInfo{
            .sType = vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pNext = null,
            .pApplicationName = "nanovk",
            .applicationVersion = vk.VK_MAKE_VERSION(0, 1, 0),
            .pEngineName = "nanovk",
            .engineVersion = vk.VK_MAKE_VERSION(0, 1, 0),
            .apiVersion = vk.VK_API_VERSION_1_3,
        };

        const inst_ci = vk.VkInstanceCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .pApplicationInfo = &app_info,
            .enabledLayerCount = 0,
            .ppEnabledLayerNames = null,
            .enabledExtensionCount = 0,
            .ppEnabledExtensionNames = null,
        };

        var instance: vk.VkInstance = null;
        try vkCheck(vk.vkCreateInstance(&inst_ci, null, &instance));
        errdefer vk.vkDestroyInstance(instance, null);

        var dev_count: u32 = 0;
        try vkCheck(vk.vkEnumeratePhysicalDevices(instance, &dev_count, null));
        if (dev_count == 0) return VkError.NoPhysicalDevice;

        var devs: [16]vk.VkPhysicalDevice = undefined;
        const n_devs = @min(dev_count, 16);
        var count_inout: u32 = n_devs;
        try vkCheck(vk.vkEnumeratePhysicalDevices(instance, &count_inout, &devs));

        // Collect candidate GPUs with rank & PCI bus info for deterministic multi-GPU selection.
        // Selection priority:
        //   1. NANOVK_GPU_PCI_BUS (e.g. "0000:02:00.0" or "00000000:02:00.0") -> fail closed if unmatched
        //   2. NANOVK_GPU_INDEX (0-based among discrete GPUs sorted by PCI bus ID, matching CUDA_DEVICE_ORDER=PCI_BUS_ID)
        //   3. Default: highest rank (DISCRETE > INTEGRATED > VIRTUAL > CPU), lowest PCI bus ID on tie
        const DevCand = struct {
            phys: vk.VkPhysicalDevice,
            rank: u8,
            pci: PciBusInfo,
            orig_idx: u32,
        };
        var cands: [16]DevCand = undefined;
        for (devs[0..count_inout], 0..) |d, di| {
            var p: vk.VkPhysicalDeviceProperties = undefined;
            vk.vkGetPhysicalDeviceProperties(d, &p);
            const rank: u8 = switch (p.deviceType) {
                vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 3,
                vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 2,
                vk.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 1,
                else => 0,
            };
            cands[di] = .{
                .phys = d,
                .rank = rank,
                .pci = queryPciBusInfo(d),
                .orig_idx = @intCast(di),
            };
        }
        const cand_slice = cands[0..count_inout];
        std.mem.sort(DevCand, cand_slice, {}, struct {
            fn lt(_: void, a: DevCand, b: DevCand) bool {
                if (a.rank != b.rank) return a.rank > b.rank;
                if (a.pci.valid and b.pci.valid) {
                    if (a.pci.domain != b.pci.domain) return a.pci.domain < b.pci.domain;
                    if (a.pci.bus != b.pci.bus) return a.pci.bus < b.pci.bus;
                    if (a.pci.device != b.pci.device) return a.pci.device < b.pci.device;
                    if (a.pci.function != b.pci.function) return a.pci.function < b.pci.function;
                }
                return a.orig_idx < b.orig_idx;
            }
        }.lt);

        var chosen: DevCand = cand_slice[0];
        const req_pci_str: ?[]const u8 = gpu_pci_bus orelse if (std.c.getenv("NANOVK_GPU_PCI_BUS")) |bus_z| std.mem.sliceTo(bus_z, 0) else null;
        if (req_pci_str) |want_str| {
            const want = parsePciBusStr(want_str) orelse {
                std.debug.print("Invalid GPU PCI bus '{s}' (expected e.g. 0000:02:00.0)\n", .{want_str});
                return VkError.RequestedGpuNotFound;
            };
            var matched: ?DevCand = null;
            for (cand_slice) |cand| {
                if (cand.pci.valid and
                    cand.pci.domain == want.domain and
                    cand.pci.bus == want.bus and
                    cand.pci.device == want.device and
                    cand.pci.function == want.function)
                {
                    matched = cand;
                    break;
                }
            }
            chosen = matched orelse {
                std.debug.print("Requested GPU PCI bus '{s}' not found among {d} Vulkan devices\n", .{ want_str, count_inout });
                return VkError.RequestedGpuNotFound;
            };
        } else if (std.c.getenv("NANOVK_GPU_INDEX")) |idx_z| {
            const idx_str = std.mem.sliceTo(idx_z, 0);
            const want_idx = std.fmt.parseInt(usize, std.mem.trim(u8, idx_str, " \t\r\n"), 10) catch {
                std.debug.print("Invalid NANOVK_GPU_INDEX='{s}'\n", .{idx_str});
                return VkError.RequestedGpuNotFound;
            };
            var matched: ?DevCand = null;
            var disc_i: usize = 0;
            for (cand_slice) |cand| {
                if (cand.rank == 3) {
                    if (disc_i == want_idx) {
                        matched = cand;
                        break;
                    }
                    disc_i += 1;
                }
            }
            if (matched == null and disc_i == 0 and want_idx < cand_slice.len) {
                matched = cand_slice[want_idx];
            }
            chosen = matched orelse {
                std.debug.print("Requested NANOVK_GPU_INDEX={d} out of range (found {d} discrete GPUs)\n", .{ want_idx, disc_i });
                return VkError.RequestedGpuNotFound;
            };
        }
        const phys: vk.VkPhysicalDevice = chosen.phys;
        const chosen_pci = chosen.pci;

        // Query properties + subgroup properties + subgroup size control properties (Vulkan 1.3 core)
        var sg_ctrl_props = std.mem.zeroes(vk.VkPhysicalDeviceSubgroupSizeControlProperties);
        sg_ctrl_props.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;

        var subgroup_props = std.mem.zeroes(vk.VkPhysicalDeviceSubgroupProperties);
        subgroup_props.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        subgroup_props.pNext = &sg_ctrl_props;

        var props2 = std.mem.zeroes(vk.VkPhysicalDeviceProperties2);
        props2.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &subgroup_props;
        vk.vkGetPhysicalDeviceProperties2(phys, &props2);

        // Check optional device extensions (VK_KHR_cooperative_matrix, VK_KHR_shader_bfloat16, VK_EXT_memory_budget)
        var ext_count: u32 = 0;
        var has_coop_ext = false;
        var has_bf16_ext = false;
        var has_mem_budget_ext = false;
        if (vk.vkEnumerateDeviceExtensionProperties(phys, null, &ext_count, null) == vk.VK_SUCCESS and ext_count > 0) {
            var ext_buf: [1024]vk.VkExtensionProperties = undefined;
            var n_ext: u32 = @min(ext_count, ext_buf.len);
            const ext_res = vk.vkEnumerateDeviceExtensionProperties(phys, null, &n_ext, &ext_buf);
            if (ext_res == vk.VK_SUCCESS or ext_res == vk.VK_INCOMPLETE) {
                for (ext_buf[0..n_ext]) |ep| {
                    const name_slice = std.mem.sliceTo(&ep.extensionName, 0);
                    if (std.mem.eql(u8, name_slice, "VK_KHR_cooperative_matrix")) {
                        has_coop_ext = true;
                    } else if (std.mem.eql(u8, name_slice, "VK_KHR_shader_bfloat16")) {
                        has_bf16_ext = true;
                    } else if (std.mem.eql(u8, name_slice, "VK_EXT_memory_budget")) {
                        has_mem_budget_ext = true;
                    }
                }
            }
        }

        // Query Vulkan 1.1 / 1.2 / 1.3 + CooperativeMatrix + ShaderBfloat16 features
        var f_bf16 = std.mem.zeroes(vk.VkPhysicalDeviceShaderBfloat16FeaturesKHR);
        f_bf16.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

        var f_coop = std.mem.zeroes(vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR);
        f_coop.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        if (has_bf16_ext) f_coop.pNext = &f_bf16;

        var f13 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan13Features);
        f13.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (has_coop_ext) f13.pNext = &f_coop else if (has_bf16_ext) f13.pNext = &f_bf16;

        var f12 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan12Features);
        f12.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f13;

        var f11 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan11Features);
        f11.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = &f12;

        var f2 = std.mem.zeroes(vk.VkPhysicalDeviceFeatures2);
        f2.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        vk.vkGetPhysicalDeviceFeatures2(phys, &f2);

        if (f12.bufferDeviceAddress != vk.VK_TRUE) {
            return VkError.MissingBufferDeviceAddress;
        }

        var mem_props: vk.VkPhysicalDeviceMemoryProperties = undefined;
        vk.vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        // Find compute queue family
        var qf_count: u32 = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, null);
        var qfs: [16]vk.VkQueueFamilyProperties = undefined;
        const n_qf = @min(qf_count, 16);
        var qf_inout: u32 = n_qf;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_inout, &qfs);

        var queue_family: ?u32 = null;
        for (qfs[0..qf_inout], 0..) |qf, idx| {
            if ((qf.queueFlags & vk.VK_QUEUE_COMPUTE_BIT) != 0) {
                queue_family = @intCast(idx);
                break;
            }
        }
        const qf_idx = queue_family orelse return VkError.NoComputeQueue;

        // Enable exact required Vulkan 1.1 + 1.2 + 1.3 + CooperativeMatrix compute/BDA features
        const enable_coop = has_coop_ext and f_coop.cooperativeMatrix == vk.VK_TRUE and
            f12.vulkanMemoryModel == vk.VK_TRUE and f12.vulkanMemoryModelDeviceScope == vk.VK_TRUE;

        var has_coop_16x16 = false;
        var has_coop_8x16 = false;
        var has_coop_bf16 = false;
        if (enable_coop) {
            const PfnGetCoopProps = *const fn (vk.VkPhysicalDevice, *u32, ?[*]vk.VkCooperativeMatrixPropertiesKHR) callconv(.c) vk.VkResult;
            if (vk.vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")) |raw_fn| {
                const get_coop: PfnGetCoopProps = @ptrCast(raw_fn);
                var n_modes: u32 = 0;
                if (get_coop(phys, &n_modes, null) == vk.VK_SUCCESS and n_modes > 0) {
                    var modes_buf: [64]vk.VkCooperativeMatrixPropertiesKHR = undefined;
                    var count_m: u32 = @min(n_modes, modes_buf.len);
                    for (0..count_m) |mi| {
                        modes_buf[mi] = std.mem.zeroes(vk.VkCooperativeMatrixPropertiesKHR);
                        modes_buf[mi].sType = vk.VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    }
                    const m_res = get_coop(phys, &count_m, &modes_buf);
                    if (m_res == vk.VK_SUCCESS or m_res == vk.VK_INCOMPLETE) {
                        for (modes_buf[0..count_m]) |cm| {
                            if (cm.scope != vk.VK_SCOPE_SUBGROUP_KHR) continue;
                            const is_f16_f32 = (cm.AType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                cm.BType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                cm.CType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR and
                                cm.ResultType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR);
                            const is_bf16_f32 = (@as(u32, @intCast(cm.AType)) == 1000141000 and
                                @as(u32, @intCast(cm.BType)) == 1000141000 and
                                cm.CType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR and
                                cm.ResultType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR);
                            if (is_f16_f32 and cm.MSize == 16 and cm.NSize == 16 and cm.KSize == 16) {
                                has_coop_16x16 = true;
                            }
                            if ((is_f16_f32 or is_bf16_f32) and cm.MSize == 8 and cm.NSize == 16 and cm.KSize == 16) {
                                has_coop_8x16 = true;
                                if (is_bf16_f32) has_coop_bf16 = true;
                            }
                        }
                    }
                }
            }
        }

        const enable_bf16 = enable_coop and has_bf16_ext and has_coop_bf16 and
            f_bf16.shaderBFloat16Type == vk.VK_TRUE and
            f_bf16.shaderBFloat16CooperativeMatrix == vk.VK_TRUE;

        var en_bf16 = std.mem.zeroes(vk.VkPhysicalDeviceShaderBfloat16FeaturesKHR);
        en_bf16.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
        en_bf16.shaderBFloat16Type = if (enable_bf16) vk.VK_TRUE else vk.VK_FALSE;
        en_bf16.shaderBFloat16CooperativeMatrix = if (enable_bf16) vk.VK_TRUE else vk.VK_FALSE;

        var en_coop = std.mem.zeroes(vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR);
        en_coop.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        if (enable_bf16) en_coop.pNext = &en_bf16;
        en_coop.cooperativeMatrix = if (enable_coop) vk.VK_TRUE else vk.VK_FALSE;

        var en13 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan13Features);
        en13.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (enable_coop) en13.pNext = &en_coop;
        en13.synchronization2 = f13.synchronization2;
        en13.maintenance4 = f13.maintenance4;
        en13.subgroupSizeControl = f13.subgroupSizeControl;
        en13.computeFullSubgroups = f13.computeFullSubgroups;

        var en12 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan12Features);
        en12.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.pNext = &en13;
        en12.bufferDeviceAddress = vk.VK_TRUE;
        en12.timelineSemaphore = f12.timelineSemaphore;
        en12.shaderFloat16 = f12.shaderFloat16;
        en12.shaderInt8 = f12.shaderInt8;
        en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        en12.uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;
        en12.vulkanMemoryModel = f12.vulkanMemoryModel;
        en12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;

        var en11 = std.mem.zeroes(vk.VkPhysicalDeviceVulkan11Features);
        en11.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.pNext = &en12;
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        en11.uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess;

        var en_core = std.mem.zeroes(vk.VkPhysicalDeviceFeatures);
        en_core.shaderInt64 = f2.features.shaderInt64;
        en_core.shaderInt16 = f2.features.shaderInt16;

        const q_prio: f32 = 1.0;
        const q_ci = vk.VkDeviceQueueCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .queueFamilyIndex = qf_idx,
            .queueCount = 1,
            .pQueuePriorities = &q_prio,
        };

        var dev_exts: [2][*:0]const u8 = undefined;
        var dev_ext_count: u32 = 0;
        if (enable_coop) {
            dev_exts[dev_ext_count] = "VK_KHR_cooperative_matrix";
            dev_ext_count += 1;
        }
        if (enable_bf16) {
            dev_exts[dev_ext_count] = "VK_KHR_shader_bfloat16";
            dev_ext_count += 1;
        }
        const dev_ci = vk.VkDeviceCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &en11,
            .flags = 0,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &q_ci,
            .enabledLayerCount = 0,
            .ppEnabledLayerNames = null,
            .enabledExtensionCount = dev_ext_count,
            .ppEnabledExtensionNames = if (dev_ext_count > 0) &dev_exts else null,
            .pEnabledFeatures = &en_core,
        };

        var device: vk.VkDevice = null;
        try vkCheck(vk.vkCreateDevice(phys, &dev_ci, null, &device));
        errdefer vk.vkDestroyDevice(device, null);

        var queue: vk.VkQueue = null;
        vk.vkGetDeviceQueue(device, qf_idx, 0, &queue);

        const pool_ci = vk.VkCommandPoolCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = null,
            .flags = vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = qf_idx,
        };
        var cmd_pool: vk.VkCommandPool = null;
        try vkCheck(vk.vkCreateCommandPool(device, &pool_ci, null, &cmd_pool));
        errdefer vk.vkDestroyCommandPool(device, cmd_pool, null);

        const cb_ai = vk.VkCommandBufferAllocateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext = null,
            .commandPool = cmd_pool,
            .level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        var cmd_buf: vk.VkCommandBuffer = null;
        try vkCheck(vk.vkAllocateCommandBuffers(device, &cb_ai, &cmd_buf));

        const fence_ci = vk.VkFenceCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
        };
        var fence: vk.VkFence = null;
        try vkCheck(vk.vkCreateFence(device, &fence_ci, null, &fence));
        errdefer vk.vkDestroyFence(device, fence, null);

        const qp_ci = vk.VkQueryPoolCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
            .pipelineStatistics = 0,
        };
        var query_pool: vk.VkQueryPool = null;
        try vkCheck(vk.vkCreateQueryPool(device, &qp_ci, null, &query_pool));
        errdefer vk.vkDestroyQueryPool(device, query_pool, null);

        const is_discrete = props2.properties.deviceType == vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        var mem_budget = std.mem.zeroes(vk.VkPhysicalDeviceMemoryBudgetPropertiesEXT);
        mem_budget.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        if (has_mem_budget_ext) {
            var mem_props2 = std.mem.zeroes(vk.VkPhysicalDeviceMemoryProperties2);
            mem_props2.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            mem_props2.pNext = &mem_budget;
            vk.vkGetPhysicalDeviceMemoryProperties2(phys, &mem_props2);
            // On amdgpu/RADV, TTM reclaims VRAM asynchronously right after a prior process exits;
            // if available VRAM looks unexpectedly low (< 50%), yield briefly and re-query once.
            if (is_discrete) {
                var low = false;
                for (0..mem_props.memoryHeapCount) |hi| {
                    const h = mem_props.memoryHeaps[hi];
                    if ((h.flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 and h.size >= 4 * 1024 * 1024 * 1024) {
                        const av = if (mem_budget.heapBudget[hi] > mem_budget.heapUsage[hi])
                            mem_budget.heapBudget[hi] - mem_budget.heapUsage[hi]
                        else
                            0;
                        if (av < h.size / 2) low = true;
                    }
                }
                if (low) {
                    _ = posix_sleep.usleep(150_000);
                    vk.vkGetPhysicalDeviceMemoryProperties2(phys, &mem_props2);
                }
            }
        }

        var device_local_bytes: u64 = 0;
        var device_local_avail_bytes: u64 = 0;
        var device_local_heap_idx: u32 = 0;
        var host_visible_bytes: u64 = 0;
        for (0..mem_props.memoryHeapCount) |hi| {
            const h = mem_props.memoryHeaps[hi];
            if ((h.flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                if (h.size > device_local_bytes) {
                    device_local_bytes = h.size;
                    device_local_heap_idx = @intCast(hi);
                    device_local_avail_bytes = if (has_mem_budget_ext and mem_budget.heapBudget[hi] > mem_budget.heapUsage[hi])
                        mem_budget.heapBudget[hi] - mem_budget.heapUsage[hi]
                    else
                        h.size;
                }
            } else {
                if (h.size > host_visible_bytes) host_visible_bytes = h.size;
            }
        }
        if (host_visible_bytes == 0) host_visible_bytes = device_local_bytes;

        const can_force_sg32 = (f13.subgroupSizeControl == vk.VK_TRUE) and
            (sg_ctrl_props.minSubgroupSize <= 32) and
            (sg_ctrl_props.maxSubgroupSize >= 32) and
            ((sg_ctrl_props.requiredSubgroupSizeStages & vk.VK_SHADER_STAGE_COMPUTE_BIT) != 0);
        // Force SIMD32 whenever the driver defaults away from 32 (AMD RDNA Wave64) OR supports
        // variable subgroup sizes (Intel ANV Xe2/Xe3 min=16..max=32), since compute kernels assume 32 lanes.
        const variable_sg = (sg_ctrl_props.minSubgroupSize != 32) or (sg_ctrl_props.maxSubgroupSize != 32);
        const force_sg32 = ((subgroup_props.subgroupSize != 32) or variable_sg) and can_force_sg32;

        var info = DeviceInfo{
            .name = undefined,
            .name_len = 0,
            .vendor_id = props2.properties.vendorID,
            .driver_version = props2.properties.driverVersion,
            .api_version = props2.properties.apiVersion,
            .max_storage_buffer_range = props2.properties.limits.maxStorageBufferRange,
            .max_push_constants_size = props2.properties.limits.maxPushConstantsSize,
            .max_shared_memory_size = props2.properties.limits.maxComputeSharedMemorySize,
            .subgroup_size = if (force_sg32) 32 else subgroup_props.subgroupSize,
            .native_subgroup_size = subgroup_props.subgroupSize,
            .min_subgroup_size = sg_ctrl_props.minSubgroupSize,
            .max_subgroup_size = sg_ctrl_props.maxSubgroupSize,
            .force_subgroup_size_32 = force_sg32,
            .has_compute_full_subgroups = f13.computeFullSubgroups == vk.VK_TRUE,
            .timestamp_period_ns = props2.properties.limits.timestampPeriod,
            .heap0_bytes = if (mem_props.memoryHeapCount > 0) mem_props.memoryHeaps[0].size else 0,
            .device_local_bytes = device_local_bytes,
            .device_local_avail_bytes = device_local_avail_bytes,
            .device_local_heap_idx = device_local_heap_idx,
            .has_mem_budget = has_mem_budget_ext,
            .host_visible_bytes = host_visible_bytes,
            .is_discrete = is_discrete,
            .has_bda = f12.bufferDeviceAddress == vk.VK_TRUE,
            .has_fp16 = f12.shaderFloat16 == vk.VK_TRUE,
            .has_int8 = f12.shaderInt8 == vk.VK_TRUE,
            .has_storage_16bit = f11.storageBuffer16BitAccess == vk.VK_TRUE,
            .has_storage_8bit = f12.storageBuffer8BitAccess == vk.VK_TRUE,
            .has_coop_mat = enable_coop and (std.c.getenv("NANOVK_NO_COOPMAT") == null),
            .has_coop_mat_16x16 = has_coop_16x16 and (std.c.getenv("NANOVK_NO_COOPMAT") == null),
            .has_coop_mat_8x16 = has_coop_8x16 and (std.c.getenv("NANOVK_NO_COOPMAT") == null),
            .has_coop_mat_bf16 = enable_bf16 and (std.c.getenv("NANOVK_NO_COOPMAT") == null),
            .has_apple_frag_rc = (props2.properties.vendorID == 0x106B),
            .has_pci_bus = chosen_pci.valid,
            .pci_domain = chosen_pci.domain,
            .pci_bus = chosen_pci.bus,
            .pci_device = chosen_pci.device,
            .pci_function = chosen_pci.function,
        };
        for (props2.properties.deviceName, 0..) |ch, i| {
            info.name[i] = @bitCast(ch);
            if (ch == 0) {
                info.name_len = i;
                break;
            }
        }
        // Mesa/Asahi Borealis reports VK_VENDOR_ID_MESA (0x10005) with "Apple ..." deviceName!
        if (!info.has_apple_frag_rc and props2.properties.vendorID == 0x10005 and std.mem.indexOf(u8, info.nameSlice(), "Apple") != null) {
            info.has_apple_frag_rc = true;
        }

        return VkCtx{
            .instance = instance,
            .phys = phys,
            .device = device,
            .queue = queue,
            .queue_family = qf_idx,
            .cmd_pool = cmd_pool,
            .cmd_buf = cmd_buf,
            .fence = fence,
            .query_pool = query_pool,
            .mem_props = mem_props,
            .info = info,
        };
    }

    pub fn waitQueueIdle(self: *const VkCtx) void {
        _ = vk.vkQueueWaitIdle(self.queue);
    }

    /// Queries live free device-local VRAM via VK_EXT_memory_budget (< 50 us).
    /// Returns null if VK_EXT_memory_budget is unavailable or on non-discrete GPUs.
    pub fn queryDeviceLocalAvail(self: *const VkCtx) ?u64 {
        if (!self.info.is_discrete or !self.info.has_mem_budget) return null;
        if (self.info.device_local_heap_idx >= self.mem_props.memoryHeapCount) return null;
        var mem_budget = std.mem.zeroes(vk.VkPhysicalDeviceMemoryBudgetPropertiesEXT);
        mem_budget.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        var mem_props2 = std.mem.zeroes(vk.VkPhysicalDeviceMemoryProperties2);
        mem_props2.sType = vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mem_props2.pNext = &mem_budget;
        vk.vkGetPhysicalDeviceMemoryProperties2(self.phys, &mem_props2);
        const hi = self.info.device_local_heap_idx;
        const budget = mem_budget.heapBudget[hi];
        const usage = mem_budget.heapUsage[hi];
        return if (budget > usage) budget - usage else 0;
    }

    pub fn deinit(self: *VkCtx) void {
        _ = vk.vkDeviceWaitIdle(self.device);
        vk.vkDestroyQueryPool(self.device, self.query_pool, null);
        vk.vkDestroyFence(self.device, self.fence, null);
        vk.vkDestroyCommandPool(self.device, self.cmd_pool, null);
        vk.vkDestroyDevice(self.device, null);
        vk.vkDestroyInstance(self.instance, null);
    }

    fn findUmaMemoryType(self: *const VkCtx, type_bits: u32) VkError!u32 {
        const preferred = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const fallback = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        // On discrete GPUs, DEVICE_LOCAL | HOST_VISIBLE is often a tiny 256 MiB BAR1 aperture;
        // prefer pure HOST_VISIBLE | HOST_COHERENT (system RAM heap) so we never exhaust BAR1.
        // On integrated UMA GPUs (Apple / Intel ANV), prefer HOST_CACHED first so CPU reads of
        // mapped buffers (scratch, logits, KV archive) avoid slow uncached WC reads (unless NANOVK_UMA_WC=1).
        if (!self.info.is_discrete) {
            if (std.c.getenv("NANOVK_UMA_WC") == null) {
                const uma_cached = preferred | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                for (0..self.mem_props.memoryTypeCount) |i| {
                    const bit = @as(u32, 1) << @intCast(i);
                    if ((type_bits & bit) != 0 and (self.mem_props.memoryTypes[i].propertyFlags & uma_cached) == uma_cached) {
                        return @intCast(i);
                    }
                }
            }
            for (0..self.mem_props.memoryTypeCount) |i| {
                const bit = @as(u32, 1) << @intCast(i);
                if ((type_bits & bit) != 0 and (self.mem_props.memoryTypes[i].propertyFlags & preferred) == preferred) {
                    return @intCast(i);
                }
            }
        }
        // Prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED without DEVICE_LOCAL
        // (avoids 256 MiB BAR1 on dGPU and avoids slow uncached WC CPU reads on AMD/NVIDIA).
        const cached_host = fallback | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((type_bits & bit) != 0 and (flags & cached_host) == cached_host and (flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
                return @intCast(i);
            }
        }
        // Fallback: HOST_VISIBLE | HOST_COHERENT without DEVICE_LOCAL
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((type_bits & bit) != 0 and (flags & fallback) == fallback and (flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
                return @intCast(i);
            }
        }
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) != 0 and (self.mem_props.memoryTypes[i].propertyFlags & fallback) == fallback) {
                return @intCast(i);
            }
        }
        return VkError.NoSuitableMemoryType;
    }

    fn findDeviceLocalMemoryType(self: *const VkCtx, type_bits: u32) VkError!u32 {
        // Prefer pure DEVICE_LOCAL (full GDDR/HBM VRAM heap, not tiny BAR1)
        var best: ?u32 = null;
        var best_heap_sz: u64 = 0;
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            const mt = self.mem_props.memoryTypes[i];
            if ((type_bits & bit) != 0 and (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                const hsz = self.mem_props.memoryHeaps[mt.heapIndex].size;
                if (best == null or hsz > best_heap_sz) {
                    best = @intCast(i);
                    best_heap_sz = hsz;
                }
            }
        }
        return best orelse VkError.NoSuitableMemoryType;
    }

    pub fn allocBuf(self: *const VkCtx, size: u64) !GpuBuf {
        const alloc_size = @max(size, 16);
        const buf_ci = vk.VkBufferCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .size = alloc_size,
            .usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = null,
        };
        var buffer: vk.VkBuffer = null;
        try vkCheck(vk.vkCreateBuffer(self.device, &buf_ci, null, &buffer));
        errdefer vk.vkDestroyBuffer(self.device, buffer, null);

        var req: vk.VkMemoryRequirements = undefined;
        vk.vkGetBufferMemoryRequirements(self.device, buffer, &req);

        const mem_type = try self.findUmaMemoryType(req.memoryTypeBits);
        var alloc_flags = vk.VkMemoryAllocateFlagsInfo{
            .sType = vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .pNext = null,
            .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            .deviceMask = 0,
        };
        const mem_ai = vk.VkMemoryAllocateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = mem_type,
        };
        var memory: vk.VkDeviceMemory = null;
        try vkCheck(vk.vkAllocateMemory(self.device, &mem_ai, null, &memory));
        errdefer vk.vkFreeMemory(self.device, memory, null);

        try vkCheck(vk.vkBindBufferMemory(self.device, buffer, memory, 0));

        var raw_ptr: ?*anyopaque = null;
        try vkCheck(vk.vkMapMemory(self.device, memory, 0, alloc_size, 0, &raw_ptr));

        const addr_info = vk.VkBufferDeviceAddressInfo{
            .sType = vk.VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .pNext = null,
            .buffer = buffer,
        };
        const addr = vk.vkGetBufferDeviceAddress(self.device, &addr_info);

        return GpuBuf{
            .buffer = buffer,
            .memory = memory,
            .size = alloc_size,
            .addr = addr,
            .mapped = @ptrCast(raw_ptr.?),
            .is_host_visible = true,
        };
    }

    /// Allocates a full-bandwidth DEVICE_LOCAL VRAM buffer on discrete GPUs (or UMA on integrated).
    pub fn allocDeviceBuf(self: *const VkCtx, size: u64) !GpuBuf {
        if (!self.info.is_discrete) return self.allocBuf(size);
        const alloc_size = @max(size, 16);
        const buf_ci = vk.VkBufferCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .size = alloc_size,
            .usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = null,
        };
        var buffer: vk.VkBuffer = null;
        try vkCheck(vk.vkCreateBuffer(self.device, &buf_ci, null, &buffer));
        errdefer vk.vkDestroyBuffer(self.device, buffer, null);

        var req: vk.VkMemoryRequirements = undefined;
        vk.vkGetBufferMemoryRequirements(self.device, buffer, &req);

        const mem_type = try self.findDeviceLocalMemoryType(req.memoryTypeBits);
        var alloc_flags = vk.VkMemoryAllocateFlagsInfo{
            .sType = vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .pNext = null,
            .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            .deviceMask = 0,
        };
        const mem_ai = vk.VkMemoryAllocateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = mem_type,
        };
        var memory: vk.VkDeviceMemory = null;
        try vkCheck(vk.vkAllocateMemory(self.device, &mem_ai, null, &memory));
        errdefer vk.vkFreeMemory(self.device, memory, null);

        try vkCheck(vk.vkBindBufferMemory(self.device, buffer, memory, 0));

        const addr_info = vk.VkBufferDeviceAddressInfo{
            .sType = vk.VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .pNext = null,
            .buffer = buffer,
        };
        const addr = vk.vkGetBufferDeviceAddress(self.device, &addr_info);

        return GpuBuf{
            .buffer = buffer,
            .memory = memory,
            .size = alloc_size,
            .addr = addr,
            .mapped = undefined,
            .is_host_visible = false,
        };
    }

    pub fn zeroBuf(self: *const VkCtx, dst: GpuBuf, dst_off: u64, size: u64) !void {
        if (size == 0) return;
        if (dst.is_host_visible) {
            const off: usize = @intCast(dst_off);
            const len: usize = @intCast(size);
            @memset(dst.mapped[off .. off + len], 0);
            return;
        }
        var b = self.batch();
        try b.begin();
        const aligned_sz = (size + 3) & ~@as(u64, 3);
        vk.vkCmdFillBuffer(self.cmd_buf, dst.buffer, dst_off, @min(aligned_sz, dst.size - dst_off), 0);
        try b.submitAndWait();
    }

    pub fn uploadBufWithStaging(self: *const VkCtx, staging: GpuBuf, dst: GpuBuf, dst_off: u64, src: []const u8) !void {
        if (src.len == 0) return;
        if (dst.is_host_visible) {
            const off: usize = @intCast(dst_off);
            @memcpy(dst.mapped[off .. off + src.len], src);
            return;
        }
        var pos: usize = 0;
        const cap: usize = @intCast(staging.size);
        while (pos < src.len) {
            const n = @min(cap, src.len - pos);
            @memcpy(staging.mapped[0..n], src[pos .. pos + n]);
            var b = self.batch();
            try b.begin();
            b.copyBuf(staging, 0, dst, dst_off + pos, n);
            try b.submitAndWait();
            pos += n;
        }
    }

    pub fn uploadBuf(self: *const VkCtx, dst: GpuBuf, dst_off: u64, src: []const u8) !void {
        if (src.len == 0) return;
        if (dst.is_host_visible) {
            const off: usize = @intCast(dst_off);
            @memcpy(dst.mapped[off .. off + src.len], src);
            return;
        }
        const stg = try self.allocBuf(@min(@as(u64, src.len), 64 * 1024 * 1024));
        defer self.freeBuf(stg);
        try self.uploadBufWithStaging(stg, dst, dst_off, src);
    }

    pub fn downloadBuf(self: *const VkCtx, src: GpuBuf, src_off: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        if (src.is_host_visible) {
            const off: usize = @intCast(src_off);
            @memcpy(dst, src.mapped[off .. off + dst.len]);
            return;
        }
        const stg = try self.allocBuf(@min(@as(u64, dst.len), 64 * 1024 * 1024));
        defer self.freeBuf(stg);
        var pos: usize = 0;
        const cap: usize = @intCast(stg.size);
        while (pos < dst.len) {
            const n = @min(cap, dst.len - pos);
            var b = self.batch();
            try b.begin();
            b.copyBuf(src, src_off + pos, stg, 0, n);
            try b.submitAndWait();
            @memcpy(dst[pos .. pos + n], stg.mapped[0..n]);
            pos += n;
        }
    }

    pub fn freeBuf(self: *const VkCtx, buf: GpuBuf) void {
        if (buf.is_host_visible) {
            vk.vkUnmapMemory(self.device, buf.memory);
        }
        vk.vkDestroyBuffer(self.device, buf.buffer, null);
        vk.vkFreeMemory(self.device, buf.memory, null);
    }

    pub fn createPipeline(self: *const VkCtx, spv_bytes: []const u8, push_size: u32) !ComputePipeline {
        return self.createPipelineWithSubgroupSize(spv_bytes, push_size, if (self.info.force_subgroup_size_32) 32 else 0);
    }

    pub fn createPipelineSubgroup16(self: *const VkCtx, spv_bytes: []const u8, push_size: u32) !ComputePipeline {
        const sg: u32 = if (self.info.min_subgroup_size <= 16 and self.info.max_subgroup_size >= 16) 16 else if (self.info.force_subgroup_size_32) 32 else 0;
        return self.createPipelineWithSubgroupSize(spv_bytes, push_size, sg);
    }

    pub fn createPipelineWithSubgroupSize(self: *const VkCtx, spv_bytes: []const u8, push_size: u32, forced_sg: u32) !ComputePipeline {
        const mod_ci = vk.VkShaderModuleCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .codeSize = spv_bytes.len,
            .pCode = @ptrCast(@alignCast(spv_bytes.ptr)),
        };
        var shader_mod: vk.VkShaderModule = null;
        try vkCheck(vk.vkCreateShaderModule(self.device, &mod_ci, null, &shader_mod));
        defer vk.vkDestroyShaderModule(self.device, shader_mod, null);

        const pc_range = vk.VkPushConstantRange{
            .stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = push_size,
        };
        const layout_ci = vk.VkPipelineLayoutCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .setLayoutCount = 0,
            .pSetLayouts = null,
            .pushConstantRangeCount = if (push_size > 0) 1 else 0,
            .pPushConstantRanges = if (push_size > 0) &pc_range else null,
        };
        var layout: vk.VkPipelineLayout = null;
        try vkCheck(vk.vkCreatePipelineLayout(self.device, &layout_ci, null, &layout));
        errdefer vk.vkDestroyPipelineLayout(self.device, layout, null);

        var req_sg = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .pNext = null,
            .requiredSubgroupSize = forced_sg,
        };
        const use_req = forced_sg != 0;
        const stage_flags: vk.VkPipelineShaderStageCreateFlags = if (use_req and self.info.has_compute_full_subgroups)
            vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
        else
            0;

        const pipe_ci = vk.VkComputePipelineCreateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = null,
            .flags = 0,
            .stage = vk.VkPipelineShaderStageCreateInfo{
                .sType = vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = if (use_req) @ptrCast(&req_sg) else null,
                .flags = stage_flags,
                .stage = vk.VK_SHADER_STAGE_COMPUTE_BIT,
                .module = shader_mod,
                .pName = "main",
                .pSpecializationInfo = null,
            },
            .layout = layout,
            .basePipelineHandle = null,
            .basePipelineIndex = -1,
        };
        var pipeline: vk.VkPipeline = null;
        try vkCheck(vk.vkCreateComputePipelines(self.device, null, 1, &pipe_ci, null, &pipeline));

        return ComputePipeline{
            .layout = layout,
            .pipeline = pipeline,
            .push_size = push_size,
        };
    }

    pub fn destroyPipeline(self: *const VkCtx, pipe: ComputePipeline) void {
        vk.vkDestroyPipeline(self.device, pipe.pipeline, null);
        vk.vkDestroyPipelineLayout(self.device, pipe.layout, null);
    }

    /// Dispatches a BDA compute pipeline `repeat` times inside ONE single command buffer
    /// and returns GPU elapsed time in nanoseconds via hardware timestamp queries.
    pub fn dispatchTimed(
        self: *const VkCtx,
        pipe: ComputePipeline,
        push_data: *const anyopaque,
        gx: u32,
        gy: u32,
        gz: u32,
        repeat: u32,
    ) !f64 {
        try vkCheck(vk.vkResetCommandBuffer(self.cmd_buf, 0));
        try vkCheck(vk.vkResetFences(self.device, 1, &self.fence));

        const begin_info = vk.VkCommandBufferBeginInfo{
            .sType = vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = null,
            .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = null,
        };
        try vkCheck(vk.vkBeginCommandBuffer(self.cmd_buf, &begin_info));
        vk.vkCmdResetQueryPool(self.cmd_buf, self.query_pool, 0, 2);
        vk.vkCmdBindPipeline(self.cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        if (pipe.push_size > 0) {
            vk.vkCmdPushConstants(
                self.cmd_buf,
                pipe.layout,
                vk.VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                pipe.push_size,
                push_data,
            );
        }

        vk.vkCmdWriteTimestamp(self.cmd_buf, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.query_pool, 0);
        const mem_barrier = vk.VkMemoryBarrier{
            .sType = vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = null,
            .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
        };
        for (0..repeat) |i| {
            vk.vkCmdDispatch(self.cmd_buf, gx, gy, gz);
            if (i + 1 < repeat) {
                vk.vkCmdPipelineBarrier(
                    self.cmd_buf,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &mem_barrier,
                    0,
                    null,
                    0,
                    null,
                );
            }
        }
        vk.vkCmdWriteTimestamp(self.cmd_buf, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.query_pool, 1);
        try vkCheck(vk.vkEndCommandBuffer(self.cmd_buf));

        const sub = vk.VkSubmitInfo{
            .sType = vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = null,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = null,
            .pWaitDstStageMask = null,
            .commandBufferCount = 1,
            .pCommandBuffers = &self.cmd_buf,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = null,
        };
        try vkCheck(vk.vkQueueSubmit(self.queue, 1, &sub, self.fence));
        try vkCheck(vk.vkWaitForFences(self.device, 1, &self.fence, vk.VK_TRUE, std.math.maxInt(u64)));

        var ts: [2]u64 = .{ 0, 0 };
        try vkCheck(vk.vkGetQueryPoolResults(
            self.device,
            self.query_pool,
            0,
            2,
            @sizeOf(@TypeOf(ts)),
            &ts,
            @sizeOf(u64),
            vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
        ));
        const delta_ticks: f64 = @floatFromInt(ts[1] -| ts[0]);
        return delta_ticks * @as(f64, self.info.timestamp_period_ns);
    }

    /// Single-submit command buffer recorder for zero-overhead model execution.
    pub const CmdBatch = struct {
        ctx: *const VkCtx,
        cmd_buf: vk.VkCommandBuffer,
        bound_pipe: vk.VkPipeline = null,
        dispatches: u32 = 0,
        barriers: u32 = 0,

        pub fn begin(self: *CmdBatch) !void {
            self.bound_pipe = null;
            self.dispatches = 0;
            self.barriers = 0;
            try vkCheck(vk.vkResetCommandBuffer(self.cmd_buf, 0));
            try vkCheck(vk.vkResetFences(self.ctx.device, 1, &self.ctx.fence));
            const begin_info = vk.VkCommandBufferBeginInfo{
                .sType = vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .pNext = null,
                .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                .pInheritanceInfo = null,
            };
            try vkCheck(vk.vkBeginCommandBuffer(self.cmd_buf, &begin_info));
        }

        pub fn beginReusable(self: *CmdBatch) !void {
            self.bound_pipe = null;
            self.dispatches = 0;
            self.barriers = 0;
            try vkCheck(vk.vkResetCommandBuffer(self.cmd_buf, 0));
            const begin_info = vk.VkCommandBufferBeginInfo{
                .sType = vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .pNext = null,
                .flags = 0,
                .pInheritanceInfo = null,
            };
            try vkCheck(vk.vkBeginCommandBuffer(self.cmd_buf, &begin_info));
        }

        pub fn end(self: *CmdBatch) !void {
            try vkCheck(vk.vkEndCommandBuffer(self.cmd_buf));
        }

        pub fn dispatch(
            self: *CmdBatch,
            pipe: ComputePipeline,
            push_data: *const anyopaque,
            gx: u32,
            gy: u32,
            gz: u32,
        ) void {
            if (self.bound_pipe != pipe.pipeline) {
                vk.vkCmdBindPipeline(self.cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                self.bound_pipe = pipe.pipeline;
            }
            if (pipe.push_size > 0) {
                vk.vkCmdPushConstants(
                    self.cmd_buf,
                    pipe.layout,
                    vk.VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    pipe.push_size,
                    push_data,
                );
            }
            vk.vkCmdDispatch(self.cmd_buf, gx, gy, gz);
            self.dispatches += 1;
        }

        pub fn dispatchIndirect(
            self: *CmdBatch,
            pipe: ComputePipeline,
            push_data: *const anyopaque,
            indirect_buf: GpuBuf,
            indirect_offset: u64,
        ) void {
            if (self.bound_pipe != pipe.pipeline) {
                vk.vkCmdBindPipeline(self.cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                self.bound_pipe = pipe.pipeline;
            }
            if (pipe.push_size > 0) {
                vk.vkCmdPushConstants(
                    self.cmd_buf,
                    pipe.layout,
                    vk.VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    pipe.push_size,
                    push_data,
                );
            }
            vk.vkCmdDispatchIndirect(self.cmd_buf, indirect_buf.buffer, indirect_offset);
            self.dispatches += 1;
        }

        pub fn barrierIndirect(self: *CmdBatch) void {
            const mem_barrier = vk.VkMemoryBarrier{
                .sType = vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = null,
                .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            };
            vk.vkCmdPipelineBarrier(
                self.cmd_buf,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                0,
                1,
                &mem_barrier,
                0,
                null,
                0,
                null,
            );
            self.barriers += 1;
        }

        pub fn copyBuf(
            self: *CmdBatch,
            src: GpuBuf,
            src_off: u64,
            dst: GpuBuf,
            dst_off: u64,
            size: u64,
        ) void {
            const region = vk.VkBufferCopy{
                .srcOffset = src_off,
                .dstOffset = dst_off,
                .size = size,
            };
            vk.vkCmdCopyBuffer(self.cmd_buf, src.buffer, dst.buffer, 1, &region);
        }

        pub fn fillZero(self: *CmdBatch, dst: GpuBuf, off: u64, size: u64) void {
            if (size == 0 or off >= dst.size) return;
            const aligned = (size + 3) & ~@as(u64, 3);
            vk.vkCmdFillBuffer(self.cmd_buf, dst.buffer, off, @min(aligned, dst.size - off), 0);
        }

        pub fn barrierTransferToCompute(self: *CmdBatch) void {
            const mem_barrier = vk.VkMemoryBarrier{
                .sType = vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = null,
                .srcAccessMask = vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
            };
            vk.vkCmdPipelineBarrier(
                self.cmd_buf,
                vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mem_barrier,
                0,
                null,
                0,
                null,
            );
            self.barriers += 1;
        }

        pub fn barrierComputeToTransfer(self: *CmdBatch) void {
            const mem_barrier = vk.VkMemoryBarrier{
                .sType = vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = null,
                .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_TRANSFER_READ_BIT,
            };
            vk.vkCmdPipelineBarrier(
                self.cmd_buf,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &mem_barrier,
                0,
                null,
                0,
                null,
            );
            self.barriers += 1;
        }

        pub fn barrier(self: *CmdBatch) void {
            const mem_barrier = vk.VkMemoryBarrier{
                .sType = vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = null,
                .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
            };
            vk.vkCmdPipelineBarrier(
                self.cmd_buf,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mem_barrier,
                0,
                null,
                0,
                null,
            );
            self.barriers += 1;
        }

        pub fn submitAsync(self: *CmdBatch) !void {
            try vkCheck(vk.vkEndCommandBuffer(self.cmd_buf));
            const sub = vk.VkSubmitInfo{
                .sType = vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .pNext = null,
                .waitSemaphoreCount = 0,
                .pWaitSemaphores = null,
                .pWaitDstStageMask = null,
                .commandBufferCount = 1,
                .pCommandBuffers = &self.cmd_buf,
                .signalSemaphoreCount = 0,
                .pSignalSemaphores = null,
            };
            try vkCheck(vk.vkQueueSubmit(self.ctx.queue, 1, &sub, self.ctx.fence));
        }

        pub fn wait(self: *CmdBatch) !void {
            try vkCheck(vk.vkWaitForFences(self.ctx.device, 1, &self.ctx.fence, vk.VK_TRUE, std.math.maxInt(u64)));
        }

        pub fn submitAndWait(self: *CmdBatch) !void {
            try self.submitAsync();
            try self.wait();
        }
    };

    pub fn batch(self: *const VkCtx) CmdBatch {
        return CmdBatch{ .ctx = self, .cmd_buf = self.cmd_buf };
    }

    pub fn batchFor(self: *const VkCtx, cb: vk.VkCommandBuffer) CmdBatch {
        return CmdBatch{ .ctx = self, .cmd_buf = cb };
    }

    pub fn allocCmdBuf(self: *const VkCtx) !vk.VkCommandBuffer {
        const cb_ai = vk.VkCommandBufferAllocateInfo{
            .sType = vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext = null,
            .commandPool = self.cmd_pool,
            .level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        var cb: vk.VkCommandBuffer = null;
        try vkCheck(vk.vkAllocateCommandBuffers(self.device, &cb_ai, &cb));
        return cb;
    }

    pub fn freeCmdBuf(self: *const VkCtx, cb: vk.VkCommandBuffer) void {
        if (cb == null) return;
        var arr = [_]vk.VkCommandBuffer{cb};
        vk.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, &arr);
    }

    pub fn submitReusableAndWait(self: *const VkCtx, cb: vk.VkCommandBuffer) !void {
        try vkCheck(vk.vkResetFences(self.device, 1, &self.fence));
        var cbs = [_]vk.VkCommandBuffer{cb};
        const sub = vk.VkSubmitInfo{
            .sType = vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = null,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = null,
            .pWaitDstStageMask = null,
            .commandBufferCount = 1,
            .pCommandBuffers = &cbs,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = null,
        };
        try vkCheck(vk.vkQueueSubmit(self.queue, 1, &sub, self.fence));
        try vkCheck(vk.vkWaitForFences(self.device, 1, &self.fence, vk.VK_TRUE, std.math.maxInt(u64)));
    }
};
