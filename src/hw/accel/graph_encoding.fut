let splitmix64 (value: u64) : u64 =
  let z0 = value + 0x9E3779B97F4A7C15u64
  let z1 = (z0 ^ (z0 >> 30u64)) * 0xBF58476D1CE4E5B9u64
  let z2 = (z1 ^ (z1 >> 27u64)) * 0x94D049BB133111EBu64
  in z2 ^ (z2 >> 31u64)

let graph_derive_qubit_states [n] (hashes: [n]u64) : ([n]f32, [n]f32, [n]f32, [n]f32) =
  let pi = 3.14159265358979323846f32
  let two_pi = 2f32 * pi
  let inv_m = 1f32 / 1000000f32
  let secondary = map splitmix64 hashes
  let raw_re_a = map (\h -> f32.cos (two_pi * f32.u64 (h % 1000000u64) * inv_m)) hashes
  let raw_im_a = map (\h -> f32.sin (two_pi * f32.u64 ((h >> 20u64) % 1000000u64) * inv_m)) hashes
  let raw_re_b = map (\h -> f32.cos (two_pi * f32.u64 ((h >> 40u64) % 1000000u64) * inv_m)) hashes
  let raw_im_b = map (\s -> f32.sin (two_pi * f32.u64 (s % 1000000u64) * inv_m)) secondary
  let norms = map4 (\ra ia rb ib ->
    let s = ra * ra + ia * ia + rb * rb + ib * ib
    in if s > 1e-30f32 then f32.sqrt s else 1f32) raw_re_a raw_im_a raw_re_b raw_im_b
  in (map2 (/) raw_re_a norms, map2 (/) raw_im_a norms, map2 (/) raw_re_b norms, map2 (/) raw_im_b norms)

let encode_graph [n] (data_hashes: [n]u64) (seed: u64) : ([]u64, []f32, []f32, []f32, []f32, []i64, []i64) =
  let seed_mix = splitmix64 seed
  let mixed = map (\h -> splitmix64 (h ^ seed_mix)) data_hashes
  let (re_a, im_a, re_b, im_b) = graph_derive_qubit_states mixed
  let ne = n * 3
  let edge_srcs = tabulate ne (\flat_i ->
    let node_i = flat_i / 3
    let pred_k = flat_i % 3
    in if node_i > pred_k then node_i else -1i64)
  let edge_tgts = tabulate ne (\flat_i ->
    let node_i = flat_i / 3
    let pred_k = flat_i % 3
    in if node_i > pred_k then node_i - pred_k - 1 else -1i64)
  in (copy data_hashes, re_a, im_a, re_b, im_b, edge_srcs, edge_tgts)
