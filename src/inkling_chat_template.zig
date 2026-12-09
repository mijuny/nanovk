const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");

pub const TOK_ENDOFTEXT: u32 = 199999;
pub const TOK_MSG_USER: u32 = 200000;
pub const TOK_MSG_MODEL: u32 = 200001;
pub const TOK_MSG_SYSTEM: u32 = 200002;
pub const TOK_MSG_TOOL: u32 = 200003;
pub const TOK_CONTENT_TEXT: u32 = 200004;
pub const TOK_CONTENT_IMAGE: u32 = 200005;
pub const TOK_END_SAMPLING: u32 = 200006;
pub const TOK_CONTENT_THINKING: u32 = 200008;
pub const TOK_END_MESSAGE: u32 = 200010;
pub const TOK_CONTENT_TOOL_ERROR: u32 = 200022;
pub const TOK_CONTENT_XML: u32 = 200024;
pub const TOK_BEGIN_OF_TEXT: u32 = 200028;
pub const TOK_INVOKE_TOOL_JSON: u32 = 200049;
pub const TOK_INVOKE_TOOL_TEXT: u32 = 200057;

pub fn isStopToken(id: u32) bool {
    return id == TOK_END_SAMPLING or id == TOK_ENDOFTEXT;
}

pub fn resolveEffortStr(enable_thinking: ?bool, reasoning_effort: ?[]const u8) ![]const u8 {
    if (enable_thinking) |et| {
        if (!et) return "0";
    }
    const raw = reasoning_effort orelse return "0.9";
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "0.0")) return "0";
    if (std.mem.eql(u8, s, "minimal")) return "0.1";
    if (std.mem.eql(u8, s, "low")) return "0.2";
    if (std.mem.eql(u8, s, "medium")) return "0.7";
    if (std.mem.eql(u8, s, "high")) return "0.9";
    if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return "0.99";
    return "0.9";
}

/// Compact JSON serializer with sorted object keys and separators=(",", ":") matching Inkling 2's Jinja template.
pub fn appendCompactSortedJson(out: *std.ArrayList(u8), allocator: std.mem.Allocator, val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{n});
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{f});
            try out.appendSlice(allocator, s);
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try chat_mod.appendJsonString(out, allocator, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(allocator, ',');
                try appendCompactSortedJson(out, allocator, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            var keys: std.ArrayList([]const u8) = .empty;
            defer keys.deinit(allocator);
            try keys.ensureTotalCapacity(allocator, obj.count());
            var it = obj.iterator();
            while (it.next()) |e| keys.appendAssumeCapacity(e.key_ptr.*);
            std.mem.sort([]const u8, keys.items, {}, struct {
                fn cmp(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.order(u8, a, b) == .lt;
                }
            }.cmp);

            try out.append(allocator, '{');
            for (keys.items, 0..) |k, i| {
                if (i > 0) try out.append(allocator, ',');
                try chat_mod.appendJsonString(out, allocator, k);
                try out.append(allocator, ':');
                try appendCompactSortedJson(out, allocator, obj.get(k).?);
            }
            try out.append(allocator, '}');
        },
    }
}

fn getObjString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    if (obj.get(key)) |v| {
        if (v == .string) return v.string;
    }
    return null;
}

fn extractTextContent(allocator: std.mem.Allocator, content_opt: ?std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const content = content_opt orelse return out.toOwnedSlice(allocator);
    switch (content) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            for (arr.items) |part| {
                switch (part) {
                    .string => |s| try out.appendSlice(allocator, s),
                    .object => |pobj| {
                        const ptype = getObjString(pobj, "type") orelse "text";
                        if (std.mem.eql(u8, ptype, "text") or std.mem.eql(u8, ptype, "input_text")) {
                            if (getObjString(pobj, "text")) |t| {
                                try out.appendSlice(allocator, t);
                            }
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    return out.toOwnedSlice(allocator);
}

const NormToolCall = struct {
    id: []const u8,
    name: []const u8,
    args_val: ?std.json.Value,
    args_str: ?[]const u8,
};

const NormMsg = struct {
    role: []const u8,
    name: ?[]const u8,
    content: []const u8,
    has_string_content: bool,
    reasoning: []const u8,
    tool_call_id: ?[]const u8,
    tool_calls: []NormToolCall,
};

pub const RenderedPrompt = struct {
    ids: []u32,
    sys_end: usize,
};

fn emitThinkingEffort(
    tok: *const tok_mod.Tokenizer,
    allocator: std.mem.Allocator,
    effort_str: []const u8,
    ids: *std.ArrayList(u32),
) !void {
    try ids.append(allocator, TOK_MSG_SYSTEM);
    try ids.append(allocator, TOK_CONTENT_TEXT);
    var buf: [64]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "Thinking effort level: {s}", .{effort_str});
    try tok.encodeAppend(line, false, ids, allocator);
    try ids.append(allocator, TOK_END_MESSAGE);
}

/// Encode OpenAI/Ollama chat messages + optional tools according to Inkling 2 Mini's official chat_template.jinja.
pub fn encodeChatMessages(
    tok: *const tok_mod.Tokenizer,
    allocator: std.mem.Allocator,
    messages_val: std.json.Value,
    tools_val: ?std.json.Value,
    enable_thinking: ?bool,
    reasoning_effort: ?[]const u8,
    preserve_thinking: bool,
) !RenderedPrompt {
    if (messages_val != .array) return error.InvalidMessages;
    const effort_str = try resolveEffortStr(enable_thinking, reasoning_effort);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const raw_msgs = messages_val.array.items;
    var msgs = try aa.alloc(NormMsg, raw_msgs.len);
    var last_user_idx: ?usize = null;

    for (raw_msgs, 0..) |mv, i| {
        if (mv != .object) return error.InvalidMessageObject;
        const obj = mv.object;
        const raw_role = getObjString(obj, "role") orelse return error.MissingRole;
        const role: []const u8 = if (std.mem.eql(u8, raw_role, "developer"))
            "system"
        else if (std.mem.eql(u8, raw_role, "system") or
            std.mem.eql(u8, raw_role, "user") or
            std.mem.eql(u8, raw_role, "assistant") or
            std.mem.eql(u8, raw_role, "tool"))
            raw_role
        else
            return error.InvalidRole;

        if (std.mem.eql(u8, role, "user")) last_user_idx = i;

        const c_val = obj.get("content");
        const content = try extractTextContent(aa, c_val);
        const has_string_content = if (c_val) |cv| (cv == .string) else false;
        const reasoning = getObjString(obj, "reasoning_content") orelse
            getObjString(obj, "reasoning") orelse
            getObjString(obj, "reasoning_text") orelse "";
        const tc_id = getObjString(obj, "tool_call_id") orelse getObjString(obj, "id");
        const msg_name = getObjString(obj, "name");

        var tcs: []NormToolCall = &.{};
        if (obj.get("tool_calls")) |tcv| {
            if (tcv == .array and tcv.array.items.len > 0) {
                var list = try aa.alloc(NormToolCall, tcv.array.items.len);
                var n_tc: usize = 0;
                for (tcv.array.items) |item| {
                    if (item != .object) continue;
                    const tobj = item.object;
                    const id_s = getObjString(tobj, "id") orelse "";
                    const fn_obj = if (tobj.get("function")) |fv| (if (fv == .object) fv.object else tobj) else tobj;
                    const name_s = getObjString(fn_obj, "name") orelse "";
                    const av = fn_obj.get("arguments");
                    var a_val: ?std.json.Value = null;
                    var a_str: ?[]const u8 = null;
                    if (av) |a| {
                        if (a == .string) {
                            a_str = a.string;
                        } else if (a == .object) {
                            a_val = a;
                        }
                    }
                    list[n_tc] = .{ .id = id_s, .name = name_s, .args_val = a_val, .args_str = a_str };
                    n_tc += 1;
                }
                tcs = list[0..n_tc];
            }
        }

        msgs[i] = .{
            .role = role,
            .name = msg_name,
            .content = content,
            .has_string_content = has_string_content,
            .reasoning = reasoning,
            .tool_call_id = tc_id,
            .tool_calls = tcs,
        };
    }

    if (!preserve_thinking) {
        if (last_user_idx) |lu| {
            for (0..lu) |i| {
                if (std.mem.eql(u8, msgs[i].role, "assistant")) {
                    msgs[i].reasoning = "";
                }
            }
        }
    }

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);

    // 1. Optional tool declarations (exact Inkling 2 format: <|message_system|>tool_declare<|content_xml|>[...]<|end_message|>)
    if (tools_val) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            try ids.append(allocator, TOK_MSG_SYSTEM);
            try tok.encodeAppend("tool_declare", false, &ids, allocator);
            try ids.append(allocator, TOK_CONTENT_XML);

            var specs_json: std.ArrayList(u8) = .empty;
            try specs_json.append(aa, '[');
            var n_emitted: usize = 0;
            for (tv.array.items) |tool_item| {
                if (tool_item != .object) continue;
                const tobj = tool_item.object;
                const fn_obj = if (tobj.get("function")) |fv| (if (fv == .object) fv.object else tobj) else tobj;
                const t_desc = getObjString(fn_obj, "description") orelse "";
                const t_name = getObjString(fn_obj, "name") orelse "";
                const t_type = getObjString(tobj, "type") orelse "function";
                const t_params = fn_obj.get("parameters");

                if (n_emitted > 0) try specs_json.append(aa, ',');
                // Sorted keys: description, name, parameters, type
                try specs_json.appendSlice(aa, "{\"description\":");
                try chat_mod.appendJsonString(&specs_json, aa, t_desc);
                try specs_json.appendSlice(aa, ",\"name\":");
                try chat_mod.appendJsonString(&specs_json, aa, t_name);
                try specs_json.appendSlice(aa, ",\"parameters\":");
                if (t_params) |pv| {
                    try appendCompactSortedJson(&specs_json, aa, pv);
                } else {
                    try specs_json.appendSlice(aa, "{}");
                }
                try specs_json.appendSlice(aa, ",\"type\":");
                try chat_mod.appendJsonString(&specs_json, aa, t_type);
                try specs_json.append(aa, '}');
                n_emitted += 1;
            }
            try specs_json.append(aa, ']');
            try tok.encodeAppend(specs_json.items, false, &ids, allocator);
            try ids.append(allocator, TOK_END_MESSAGE);
        }
    }

    var effort_emitted = false;
    var sys_end: usize = ids.items.len;

    // 2. Conversation turns
    var json_buf: std.ArrayList(u8) = .empty;
    for (msgs, 0..) |m, mi| {
        const is_sys = std.mem.eql(u8, m.role, "system");
        if (!effort_emitted and !is_sys) {
            try emitThinkingEffort(tok, allocator, effort_str, &ids);
            effort_emitted = true;
            sys_end = ids.items.len;
        }

        if (is_sys) {
            try ids.append(allocator, TOK_MSG_SYSTEM);
            try ids.append(allocator, TOK_CONTENT_TEXT);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try ids.append(allocator, TOK_END_MESSAGE);
            if (!effort_emitted) sys_end = ids.items.len;
        } else if (std.mem.eql(u8, m.role, "user")) {
            try ids.append(allocator, TOK_MSG_USER);
            try ids.append(allocator, TOK_CONTENT_TEXT);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try ids.append(allocator, TOK_END_MESSAGE);
        } else if (std.mem.eql(u8, m.role, "tool")) {
            try ids.append(allocator, TOK_MSG_TOOL);
            var resolved_name: ?[]const u8 = if (m.name) |nm| (if (nm.len > 0) nm else null) else null;
            if (resolved_name == null) {
                if (m.tool_call_id) |tid| {
                    if (tid.len > 0) {
                        var bi: usize = mi;
                        while (bi > 0) {
                            bi -= 1;
                            if (std.mem.eql(u8, msgs[bi].role, "assistant")) {
                                for (msgs[bi].tool_calls) |tc| {
                                    if (std.mem.eql(u8, tc.id, tid) and tc.name.len > 0) {
                                        resolved_name = tc.name;
                                        break;
                                    }
                                }
                                if (resolved_name != null) break;
                            }
                        }
                    }
                }
            }
            if (resolved_name) |rn| {
                try tok.encodeAppend(rn, false, &ids, allocator);
            }
            try ids.append(allocator, TOK_CONTENT_TEXT);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try ids.append(allocator, TOK_END_MESSAGE);
        } else {
            // Assistant turn
            const has_reason = m.reasoning.len > 0;
            if (has_reason) {
                try ids.append(allocator, TOK_MSG_MODEL);
                if (m.name) |nm| {
                    if (nm.len > 0) try tok.encodeAppend(nm, false, &ids, allocator);
                }
                try ids.append(allocator, TOK_CONTENT_THINKING);
                try tok.encodeAppend(m.reasoning, false, &ids, allocator);
                try ids.append(allocator, TOK_END_MESSAGE);
            }

            if (m.content.len > 0 or (m.has_string_content and m.tool_calls.len == 0 and !has_reason)) {
                try ids.append(allocator, TOK_MSG_MODEL);
                if (m.name) |nm| {
                    if (nm.len > 0) try tok.encodeAppend(nm, false, &ids, allocator);
                }
                try ids.append(allocator, TOK_CONTENT_TEXT);
                try tok.encodeAppend(m.content, false, &ids, allocator);
                try ids.append(allocator, TOK_END_MESSAGE);
            }

            for (m.tool_calls) |tc| {
                try ids.append(allocator, TOK_MSG_MODEL);
                try tok.encodeAppend(tc.name, false, &ids, allocator);
                try ids.append(allocator, TOK_INVOKE_TOOL_JSON);

                json_buf.clearRetainingCapacity();
                try json_buf.appendSlice(aa, "{\"name\":");
                try chat_mod.appendJsonString(&json_buf, aa, tc.name);
                try json_buf.appendSlice(aa, ",\"args\":");

                var parsed_opt: ?std.json.Parsed(std.json.Value) = null;
                defer if (parsed_opt) |p| p.deinit();

                if (tc.args_val) |av| {
                    try appendCompactSortedJson(&json_buf, aa, av);
                } else if (tc.args_str) |as| {
                    const trimmed = std.mem.trim(u8, as, " \t\r\n");
                    if (trimmed.len > 0) {
                        if (std.json.parseFromSlice(std.json.Value, aa, trimmed, .{})) |p| {
                            parsed_opt = p;
                            try appendCompactSortedJson(&json_buf, aa, p.value);
                        } else |_| {
                            try json_buf.appendSlice(aa, "{}");
                        }
                    } else {
                        try json_buf.appendSlice(aa, "{}");
                    }
                } else {
                    try json_buf.appendSlice(aa, "{}");
                }
                try json_buf.append(aa, '}');
                try tok.encodeAppend(json_buf.items, false, &ids, allocator);
                try ids.append(allocator, TOK_END_MESSAGE);
            }

            try ids.append(allocator, TOK_END_SAMPLING);
        }
    }

    if (!effort_emitted) {
        try emitThinkingEffort(tok, allocator, effort_str, &ids);
        sys_end = ids.items.len;
    }

    return .{
        .ids = try ids.toOwnedSlice(allocator),
        .sys_end = sys_end,
    };
}

pub const StreamEvent = union(enum) {
    content: []u8,
    reasoning: []u8,
    tool_call: struct {
        name: []u8,
        arguments_json: []u8,
    },
};

/// Exact token-ID streaming parser for Inkling 2 Mini responses (`<|message_model|>`,
/// `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`).
pub const InklingStreamParser = struct {
    const State = enum {
        idle,
        header,
        thinking,
        text,
        tool_json,
    };

    state: State = .idle,
    utf8_dec: tok_mod.StreamDecoder = .{},
    tool_buf: std.ArrayList(u8) = .empty,
    header_buf: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *InklingStreamParser, allocator: std.mem.Allocator) void {
        self.tool_buf.deinit(allocator);
        self.header_buf.deinit(allocator);
    }

    pub fn inReasoning(self: *const InklingStreamParser) bool {
        return self.state == .thinking;
    }

    fn flushUtf8ToEvent(
        self: *InklingStreamParser,
        allocator: std.mem.Allocator,
        events: *std.ArrayList(StreamEvent),
    ) !void {
        var tmp: std.ArrayList(u8) = .empty;
        errdefer tmp.deinit(allocator);
        try self.utf8_dec.flush(&tmp, allocator);
        if (tmp.items.len > 0) {
            const slice = try tmp.toOwnedSlice(allocator);
            switch (self.state) {
                .thinking => try events.append(allocator, .{ .reasoning = slice }),
                .text => try events.append(allocator, .{ .content = slice }),
                else => allocator.free(slice),
            }
        } else {
            tmp.deinit(allocator);
        }
    }

    fn emitBufferedToolCall(
        self: *InklingStreamParser,
        allocator: std.mem.Allocator,
        events: *std.ArrayList(StreamEvent),
    ) !void {
        const raw = std.mem.trim(u8, self.tool_buf.items, " \t\r\n");
        defer self.tool_buf.clearRetainingCapacity();
        if (raw.len == 0) return;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch {
            // Fallback: emit raw text if tool JSON is malformed
            const fallback = try allocator.dupe(u8, raw);
            try events.append(allocator, .{ .content = fallback });
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            const fallback = try allocator.dupe(u8, raw);
            try events.append(allocator, .{ .content = fallback });
            return;
        }
        const obj = parsed.value.object;
        const fn_name = getObjString(obj, "name") orelse std.mem.trim(u8, self.header_buf.items, " \t\r\n");
        if (fn_name.len == 0) return;

        var args_out: std.ArrayList(u8) = .empty;
        errdefer args_out.deinit(allocator);
        if (obj.get("args") orelse obj.get("arguments")) |av| {
            if (av == .string) {
                try args_out.appendSlice(allocator, av.string);
            } else {
                try appendCompactSortedJson(&args_out, allocator, av);
            }
        } else {
            try args_out.appendSlice(allocator, "{}");
        }

        try events.append(allocator, .{
            .tool_call = .{
                .name = try allocator.dupe(u8, fn_name),
                .arguments_json = try args_out.toOwnedSlice(allocator),
            },
        });
    }

    pub fn pushToken(
        self: *InklingStreamParser,
        tok: *const tok_mod.Tokenizer,
        allocator: std.mem.Allocator,
        id: u32,
        events: *std.ArrayList(StreamEvent),
    ) !void {
        if (id == TOK_MSG_MODEL) {
            try self.flushUtf8ToEvent(allocator, events);
            if (self.state == .tool_json) try self.emitBufferedToolCall(allocator, events);
            self.header_buf.clearRetainingCapacity();
            self.state = .header;
            return;
        }
        if (id == TOK_CONTENT_THINKING) {
            try self.flushUtf8ToEvent(allocator, events);
            self.state = .thinking;
            return;
        }
        if (id == TOK_CONTENT_TEXT or id == TOK_CONTENT_TOOL_ERROR or id == TOK_INVOKE_TOOL_TEXT) {
            try self.flushUtf8ToEvent(allocator, events);
            self.state = .text;
            return;
        }
        if (id == TOK_INVOKE_TOOL_JSON) {
            try self.flushUtf8ToEvent(allocator, events);
            self.tool_buf.clearRetainingCapacity();
            self.state = .tool_json;
            return;
        }
        if (id == TOK_END_MESSAGE or id == TOK_END_SAMPLING or id == TOK_ENDOFTEXT) {
            try self.flushUtf8ToEvent(allocator, events);
            if (self.state == .tool_json) try self.emitBufferedToolCall(allocator, events);
            self.header_buf.clearRetainingCapacity();
            self.state = .idle;
            return;
        }

        // Ignore other special tokens
        if (id >= tok.base_vocab_size) return;

        const raw_bytes = tok.tokenBytes(id);
        if (raw_bytes.len == 0) return;

        switch (self.state) {
            .header => {
                try self.header_buf.appendSlice(allocator, raw_bytes);
            },
            .tool_json => {
                try self.tool_buf.appendSlice(allocator, raw_bytes);
            },
            .thinking, .text => {
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(allocator);
                try self.utf8_dec.pushBytes(raw_bytes, &out, allocator);
                if (out.items.len > 0) {
                    const slice = try out.toOwnedSlice(allocator);
                    if (self.state == .thinking) {
                        try events.append(allocator, .{ .reasoning = slice });
                    } else {
                        try events.append(allocator, .{ .content = slice });
                    }
                } else {
                    out.deinit(allocator);
                }
            },
            .idle => {
                // Fallback if model emits plain text before any <|content_text|> marker
                self.state = .text;
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(allocator);
                try self.utf8_dec.pushBytes(raw_bytes, &out, allocator);
                if (out.items.len > 0) {
                    try events.append(allocator, .{ .content = try out.toOwnedSlice(allocator) });
                } else {
                    out.deinit(allocator);
                }
            },
        }
    }

    pub fn finish(
        self: *InklingStreamParser,
        allocator: std.mem.Allocator,
        events: *std.ArrayList(StreamEvent),
    ) !void {
        try self.flushUtf8ToEvent(allocator, events);
        if (self.state == .tool_json) try self.emitBufferedToolCall(allocator, events);
        self.state = .idle;
    }
};

test "inkling effort resolution" {
    try std.testing.expectEqualStrings("0", try resolveEffortStr(false, null));
    try std.testing.expectEqualStrings("0", try resolveEffortStr(null, "off"));
    try std.testing.expectEqualStrings("0", try resolveEffortStr(null, "none"));
    try std.testing.expectEqualStrings("0.1", try resolveEffortStr(null, "minimal"));
    try std.testing.expectEqualStrings("0.2", try resolveEffortStr(null, "low"));
    try std.testing.expectEqualStrings("0.7", try resolveEffortStr(null, "medium"));
    try std.testing.expectEqualStrings("0.9", try resolveEffortStr(null, "high"));
    try std.testing.expectEqualStrings("0.9", try resolveEffortStr(null, null));
    try std.testing.expectEqualStrings("0.99", try resolveEffortStr(null, "xhigh"));
    try std.testing.expectEqualStrings("0.99", try resolveEffortStr(null, "max"));
}

test "inkling compact sorted json" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"z\":1,\"a\":[true,null,\"hi\"],\"m\":{\"b\":2,\"a\":3}}", .{});
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try appendCompactSortedJson(&out, allocator, parsed.value);
    try std.testing.expectEqualStrings("{\"a\":[true,null,\"hi\"],\"m\":{\"a\":3,\"b\":2},\"z\":1}", out.items);
}
