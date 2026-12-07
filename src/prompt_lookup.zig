const std = @import("std");

/// Fast O(1) Hash-Chained Multi-Length Suffix Matcher for Zero-Cost Prompt-Lookup Speculative Decoding.
/// Indexes the entire prompt + generation history (up to 96K+ tokens) keyed on 4-grams and selects the
/// longest matching suffix (4..32 tokens), breaking ties in favor of the most recent occurrence.
pub const PromptLookupIndex = struct {
    pub const BUCKETS: usize = 16384;
    pub const BUCKET_MASK: u32 = BUCKETS - 1;
    pub const NONE: u32 = 0xFFFFFFFF;
    pub const MAX_CHAIN: usize = 48;
    pub const MAX_SUFFIX: usize = 32;

    head: []u32,
    prev: std.ArrayList(u32),
    indexed_len: usize,

    pub const MatchResult = struct {
        match_len: usize,
        draft_len: usize,
    };

    pub fn init(allocator: std.mem.Allocator) !PromptLookupIndex {
        const head = try allocator.alloc(u32, BUCKETS);
        @memset(head, NONE);
        return .{
            .head = head,
            .prev = .empty,
            .indexed_len = 0,
        };
    }

    pub fn deinit(self: *PromptLookupIndex, allocator: std.mem.Allocator) void {
        std.crypto.secureZero(u32, self.head);
        std.crypto.secureZero(u32, self.prev.items);
        allocator.free(self.head);
        self.prev.deinit(allocator);
    }

    pub fn reset(self: *PromptLookupIndex) void {
        std.crypto.secureZero(u32, self.prev.items);
        @memset(self.head, NONE);
        self.prev.clearRetainingCapacity();
        self.indexed_len = 0;
    }

    inline fn hash4(a: u32, b: u32, c: u32, d: u32) u32 {
        var h: u32 = a *% 0x9e3779b1;
        h = (h ^ b) *% 0x85ebca77;
        h = (h ^ c) *% 0xc2b2ae3d;
        h = (h ^ d) *% 0x27d4eb2f;
        return (h ^ (h >> 15)) & BUCKET_MASK;
    }

    /// Incrementally index `tokens[indexed_len .. tokens.len]`.
    pub fn indexUpTo(self: *PromptLookupIndex, allocator: std.mem.Allocator, tokens: []const u32) !void {
        if (tokens.len <= self.indexed_len) return;
        try self.prev.ensureTotalCapacity(allocator, tokens.len);
        var i = self.indexed_len;
        while (i < tokens.len) : (i += 1) {
            if (i >= 3) {
                const h = hash4(tokens[i - 3], tokens[i - 2], tokens[i - 1], tokens[i]);
                self.prev.appendAssumeCapacity(self.head[h]);
                self.head[h] = @intCast(i);
            } else {
                self.prev.appendAssumeCapacity(NONE);
            }
        }
        self.indexed_len = tokens.len;
    }

    /// Find the longest suffix match for `[..., hist[L-3], hist[L-2], hist[L-1], cur_tok]` across all indexed tokens.
    /// `min_match_len` controls minimum required suffix length (6 normally, 5 on copy streak >= 1, 4 on streak >= 2).
    /// Returns draft tokens in `out_draft[0..res.draft_len]`.
    pub fn match(
        self: *const PromptLookupIndex,
        hist: []const u32,
        cur_tok: u32,
        min_match_len: usize,
        max_draft_short: usize,
        max_draft_long: usize,
        rem_budget: usize,
        out_draft: []u32,
    ) MatchResult {
        const L = hist.len;
        if (L < 8 or rem_budget < 4 or out_draft.len < 4) return .{ .match_len = 0, .draft_len = 0 };

        const t1 = hist[L - 3];
        const t2 = hist[L - 2];
        const t3 = hist[L - 1];
        const h = hash4(t1, t2, t3, cur_tok);

        var p = self.head[h];
        var steps: usize = 0;
        var best_pos: usize = 0;
        var best_len: usize = 0;

        // Require at least 4 continuation tokens after `p` (`p + 4 < L`, i.e., `p + 1 + 4 <= L` -> `avail >= 4`).
        const max_valid_p: usize = if (L >= 5) L - 5 else 0;

        while (p != NONE and steps < MAX_CHAIN) : (steps += 1) {
            const pi: usize = @intCast(p);
            const next_p = if (pi < self.prev.items.len) self.prev.items[pi] else NONE;
            if (pi >= 3 and pi <= max_valid_p) {
                if (hist[pi] == cur_tok and hist[pi - 1] == t3 and hist[pi - 2] == t2 and hist[pi - 3] == t1) {
                    var mlen: usize = 4;
                    const max_ext = @min(MAX_SUFFIX, @min(pi + 1, L + 1));
                    while (mlen < max_ext) : (mlen += 1) {
                        // Suffix element `mlen` steps back from `cur_tok` is `hist[L - mlen]` vs `hist[pi - mlen]`.
                        if (hist[pi - mlen] != hist[L - mlen]) break;
                    }
                    if (mlen > best_len) {
                        best_len = mlen;
                        best_pos = pi;
                        if (best_len >= 16) break;
                    }
                }
            }
            p = next_p;
        }

        if (best_len < min_match_len) return .{ .match_len = best_len, .draft_len = 0 };

        const start = best_pos + 1;
        const avail = L - start;
        if (avail < 4) return .{ .match_len = best_len, .draft_len = 0 };

        const cap_k: usize = if (best_len >= 10)
            max_draft_long
        else if (best_len >= 6)
            max_draft_short
        else if (best_len == 5)
            @min(max_draft_short, 5)
        else
            @min(max_draft_short, 4);

        const k = @min(cap_k, @min(avail, @min(rem_budget - 1, out_draft.len)));
        if (k < 3) return .{ .match_len = best_len, .draft_len = 0 };
        for (0..k) |j| out_draft[j] = hist[start + j];
        return .{ .match_len = best_len, .draft_len = k };
    }
};

test "PromptLookupIndex selects longest suffix over recent short match" {
    const alloc = std.testing.allocator;
    var idx = try PromptLookupIndex.init(alloc);
    defer idx.deinit(alloc);

    // Long 8-token match early (positions 0..7 -> continues with 100..107),
    // shorter 4-token match later (positions 20..23 -> continues with 200..203).
    const hist = [_]u32{
        1,  2,  3,  4,  5,  6,  7,  8,  100, 101, 102, 103, 104, 105, 106, 107,
        99, 98, 97, 96, 5,  6,  7,  8,  200, 201, 202, 203,
        1,  2,  3,  4,  5,  6,  7,
    };
    try idx.indexUpTo(alloc, &hist);
    var out: [12]u32 = undefined;
    const res = idx.match(&hist, 8, 6, 7, 11, 32, &out);
    try std.testing.expectEqual(@as(usize, 8), res.match_len);
    try std.testing.expectEqual(@as(usize, 7), res.draft_len);
    try std.testing.expectEqual(@as(u32, 100), out[0]);
    try std.testing.expectEqual(@as(u32, 106), out[6]);
}
