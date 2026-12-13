pub const Bounds = struct {
    start: usize,
    count: usize,
};

pub const Error = error{
    EmptyDataset,
    InvalidWorldSize,
    InvalidRank,
};

pub fn bounds(total: usize, world_size: usize, rank: usize) Error!Bounds {
    if (total == 0) return Error.EmptyDataset;
    if (world_size == 0) return Error.InvalidWorldSize;
    if (rank >= world_size) return Error.InvalidRank;
    const base = total / world_size;
    const remainder = total % world_size;
    const count = base + @intFromBool(rank < remainder);
    const start = rank * base + @min(rank, remainder);
    return .{ .start = start, .count = count };
}
