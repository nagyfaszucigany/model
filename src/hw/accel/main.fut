let sanitize_f32 (v: f32) : f32 =
  assert (!f32.isnan v && !f32.isinf v) v

let finite32 (v: f64) : f32 =
  let largest = 3.4028234663852886e38f64
  in assert (!f64.isnan v && f64.abs v <= largest) (f32.f64 v)

let to_half (v: f32) : f16 =
  assert (f32.abs v <= 65504) (f16.f32 v)

let wide (x: f32) = f64.f32 (sanitize_f32 x)

let dot64 [n] (x: [n]f32) (y: [n]f32) =
  f64.sum (map2 (\a b -> f64.f32 a * f64.f32 b) x y)

let compensated_add ((a,ra): (f64,f64)) ((b,rb): (f64,f64)) =
  let total = a+b
  let correction = if f64.abs a >= f64.abs b then (a-total)+b else (b-total)+a
  in (total,ra+rb+correction)

entry matmul [m][n][k] (a: [m][k]f32) (b: [k][n]f32): *[m][n]f32 =
  let bt = transpose b
  in map (\row -> map (\col ->
    let (total,correction) = reduce compensated_add (0f64,0f64)
      (map2 (\x y -> (f64.f32 x * f64.f32 y,0f64)) row col)
    in finite32 (total+correction)) bt) a

let oftb_scale = 0.7071067811865475244f64

let butterfly (a: f32) (b: f32) =
  finite32 ((f64.f32 a + f64.f32 b) * oftb_scale)

let fwht_stages [n] (x: [n]f32) (block: i64) (stages: i64) : [n]f32 =
  let span = assert (stages >= 0 && stages < 63) (1i64 << stages)
  let checked = assert (block > 0 && n % block == 0 && block % span == 0) stages
  in loop cur = x for s < checked do
    let h = 1i64 << s
    in tabulate n (\i ->
      if (i & h) == 0 then butterfly cur[i] cur[i+h]
      else butterfly cur[i-h] (-cur[i]))

let mix_radix_blocks [n] (x: [n]f32) (block: i64) (radix: i64) : [n]f32 =
  let width = assert (block > 0 && radix > 0 && n % block == 0 && n / block == radix) block
  let coeff = if radix == 1 then 0f64 else 2f64 / f64.i64 radix
  let offsets = tabulate width (\o ->
    coeff * f64.sum (tabulate radix (\b -> f64.f32 x[b * width + o])))
  in tabulate n (\i -> finite32 (f64.f32 x[i] - offsets[i % width]))

let apply_diffuse [n] (x: [n]f32) (diffusion: bool) (radix: i64) (block: i64) (stages: i64) : [n]f32 =
  if diffusion then mix_radix_blocks (fwht_stages x block stages) block radix else x

let gram_sigma_max_2col [m] (w: [m][2]f32) : f64 =
  let (a,b,c) = reduce (\(a,b,c) (d,e,f) -> (a+d,b+e,c+f)) (0f64,0f64,0f64)
    (map (\row ->
      let x = f64.f32 row[0]
      let y = f64.f32 row[1]
      in (x*x,x*y,y*y)) w)
  let diff = a - c
  in f64.sqrt ((a + c + f64.sqrt (diff*diff + 4*b*b)) / 2)

let rescale [m][n] (w: [m][n]f32) (norm: f64) (target: f32) =
  let bound = f64.max 0 (wide target)
  let factor = if norm > bound then (bound / norm) * (1 - 5.960464477539063e-8f64) else 1
  in map (map (\v -> f32.f64 (f64.f32 v * factor))) w

let spectral_normalize_matrix_exact [m] (w: [m][2]f32) (target: f32) : ([m][2]f32, f32, f32) =
  let safe_w = map (map sanitize_f32) w
  let sigma = gram_sigma_max_2col safe_w
  let normalized = rescale safe_w sigma target
  in (normalized, finite32 (f64.min 3.4028234663852886e38f64 sigma), finite32 (gram_sigma_max_2col normalized))

let splitmix64 (value: u64) : u64 =
  let z0 = value + 0x9E3779B97F4A7C15u64
  let z1 = (z0 ^ (z0 >> 30u64)) * 0xBF58476D1CE4E5B9u64
  let z2 = (z1 ^ (z1 >> 27u64)) * 0x94D049BB133111EBu64
  in z2 ^ (z2 >> 31u64)

entry stack_spectral_normalize_exact [layers][rows]
  (weights: *[layers][rows][2]f32)
  (target: f32)
  : (*[layers][rows][2]f32, f32, f32) =
  let results = map (\weight -> spectral_normalize_matrix_exact weight target) weights
  let normalized = map (\(weight, _, _) -> weight) results
  let before = reduce f32.max 0f32 (map (\(_, sigma, _) -> sigma) results)
  let after = reduce f32.max 0f32 (map (\(_, _, sigma) -> sigma) results)
  in (normalized, before, after)

type optimizer = {lr:f64, beta:f64, gamma:f64, mc:f64, fc:f64, eps:f64, trust:f64, floor:f64}

let coefficients (lr: f32) (beta: f32) (gamma: f32) (step: i64)
                 (eps: f32) (trust: f32) (floor: f32) : optimizer =
  let decay v = f64.f32 (f32.max 0 (f32.min 0.99999994f32 (sanitize_f32 v)))
  let b = decay beta
  let g = decay gamma
  let t = f64.i64 (i64.max 1 step)
  in {lr=f64.max 0 (wide lr), beta=b, gamma=g, mc=1-b f64.** t, fc=1-g f64.** t,
      eps=f64.max 1e-12 (wide eps), trust=f64.max 0 (f64.min 1 (wide trust)),
      floor=f64.max 1e-12 (wide floor)}

let momentum_next (p: optimizer) (m: f32) (g: f32) =
  finite32 (p.beta * wide m + (1-p.beta) * wide g)

let trust_scale (p: optimizer) (w: f32) (delta: f64) =
  let limit = p.trust * f64.max p.floor (f64.abs (wide w))
  in if f64.abs delta > limit then limit / f64.abs delta else 1f64

let apply_step (weight: f32) (delta: f64) (factor: f64) =
  let updated = f32.f64 (wide weight - factor * delta)
  in sanitize_f32 updated

let cap_fisher_diag (v: f64) =
  f32.f64 (f64.min 1e6 (f64.max 0 v))

let fisher_block (a: f64) (b: f64) (c: f64) =
  let aa = cap_fisher_diag a
  let cc = cap_fisher_diag c
  let product = f64.f32 aa * f64.f32 cc
  let bound = f64.sqrt product
  let cross = f32.f64 (f64.max (-bound) (f64.min bound b))
  let bb = if f64.f32 cross * f64.f32 cross > product
           then f32.from_bits (f32.to_bits cross - 1u32) else cross
  in [aa,bb,cc]

let sfd_block_2x2_update [width] (p: optimizer) (w: [2]f32) (sample: [width]f32) (m: [2]f32) (f: [3]f32)
                         : ([2]f32, [2]f32, [3]f32) =
  let g = assert (width==2 || width==5) [sample[0],sample[1]]
  let mn = map2 (momentum_next p) m g
  let prev = fisher_block (wide f[0]) (wide f[1]) (wide f[2])
  let gw = wide g[0]
  let gb = wide g[1]
  let blend i x = p.gamma * f64.f32 prev[i] + (1-p.gamma) * x
  let (aa,ab,bb) = if width==5 then (wide sample[2],wide sample[3],wide sample[4])
                   else (gw*gw,gw*gb,gb*gb)
  let fn = fisher_block (blend 0 aa) (blend 1 ab) (blend 2 bb)
  let a = f64.f32 fn[0]
  let b = f64.f32 fn[1]
  let c = f64.f32 fn[2]
  let lam = p.eps * p.fc
  let det = (a*c - b*b) + lam * (a + c + lam)
  let x = f64.f32 mn[0]
  let y = f64.f32 mn[1]
  let rate = p.lr * p.fc / p.mc
  let dw = rate * ((c*x - b*y) + lam*x) / det
  let db = rate * ((a*y - b*x) + lam*y) / det
  let factor = f64.min (trust_scale p w[0] dw) (trust_scale p w[1] db)
  in ([apply_step w[0] dw factor, apply_step w[1] db factor], mn, fn)

entry master_weights_to_f16_3d [layers][rows][columns] (weights: [layers][rows][columns]f32): *[layers][rows][columns]f16 =
  map (map (map to_half)) weights

entry master_weights_to_f16_2d [rows][columns] (weights: [rows][columns]f32): *[rows][columns]f16 =
  map (map to_half) weights

entry stack_update_sfd_block2x2_master [layers][rows][width]
  (master_weights: [layers][rows][2]f32)
  (gradients: [layers][rows][width]f32)
  (momentum: [layers][rows][2]f32)
  (fisher_blocks: [layers][rows][3]f32)
  (lr: f32) (beta1: f32) (beta2: f32) (step: i64) (eps: f32) (trust_ratio: f32) (weight_floor: f32)
  : (*[layers][rows][2]f32, *[layers][rows][2]f32, *[layers][rows][3]f32) =
  let p = coefficients lr beta1 beta2 step eps trust_ratio weight_floor
  let updates = map4 (map4 (sfd_block_2x2_update p)) master_weights gradients momentum fisher_blocks
  in (map (map (\(w,_,_) -> w)) updates,
      map (map (\(_,m,_) -> m)) updates,
      map (map (\(_,_,f) -> f)) updates)

entry embedding_update_sfd_master [vocab_size][dim]
  (master_weight: [vocab_size][dim]f32) (grad_weight: [vocab_size][dim]f32)
  (momentum_state: [vocab_size][dim]f32) (fisher_state: [vocab_size][dim]f32)
  (learning_rate: f32) (momentum_beta: f32) (fisher_gamma: f32) (optimizer_step: i64) (epsilon: f32)
  (trust_ratio: f32) (weight_floor: f32)
  : ([vocab_size][dim]f32, [vocab_size][dim]f32, [vocab_size][dim]f32) =
  let p = coefficients learning_rate momentum_beta fisher_gamma optimizer_step epsilon trust_ratio weight_floor
  let momentum = map2 (map2 (momentum_next p)) momentum_state grad_weight
  let fisher = map2 (map2 (\f g ->
    let grad = wide g
    in cap_fisher_diag (p.gamma * f64.f32 (cap_fisher_diag (wide f)) + (1-p.gamma)*grad*grad)))
    fisher_state grad_weight
  let weights = map3 (map3 (\w m f ->
    let delta = p.lr * f64.f32 m / (p.mc * (f64.sqrt (f64.f32 f / p.fc) + p.eps))
    in apply_step w delta (trust_scale p w delta))) master_weight momentum fisher
  in (weights, momentum, fisher)

entry zeros_matrix_f32 (rows: i64) (cols: i64) : *[rows][cols]f32 =
  replicate rows (replicate cols 0f32)

entry gradient_factor [l][h][v][d][w] (s:[l][h][w]f32) (t:[l][h][w]f32) (e:[v][d]f32) (limit:f32) : f32 =
  let ss = flatten (map (\row -> row[:2]) (flatten s))
  let tt = flatten (map (\row -> row[:2]) (flatten t))
  let ee = flatten e
  let norm = f64.sqrt (dot64 ss ss + dot64 tt tt + dot64 ee ee)
  in assert (!f64.isnan norm && !f64.isinf norm && limit > 0)
     (if norm > f64.f32 limit then f32.f64 (f64.f32 limit/norm) else 1)

entry scale_stack_f32 [l][h][w] (s:[l][h][w]f32) (factor:f32) : *[l][h][w]f32 =
  map (map (\row -> tabulate w (\j ->
    sanitize_f32 (row[j]*factor*(if j<2 then 1 else factor))))) s

entry scale_matrix_f32 [rows][columns] (values: *[rows][columns]f32) (scale_factor: f32) : *[rows][columns]f32 =
  map (map (\value -> finite32 (wide value * wide scale_factor))) values

entry clip_matrix_global_norm_f32 [rows][columns]
  (values: *[rows][columns]f32) (clip_norm: f32) : *[rows][columns]f32 =
  let clean = map (map sanitize_f32) values
  let flat = flatten clean
  in rescale clean (f64.sqrt (dot64 flat flat)) clip_norm

let embedding_indices [n][batch][seq] (tokens: [n]i64) (lengths: [batch]i64)
                      (positions: [seq]i64) (vocab: i64) =
  let slots = map2 (\pos i -> if pos >= 0 && pos < seq then pos else i) positions (iota seq)
  in map2 (\b len -> map (\j ->
    let i = b*seq + j
    in if j < len && i < n && tokens[i] >= 0 && tokens[i] < vocab
       then tokens[i] else -1i64) slots) (iota batch) lengths

entry embedding_forward_padded [n][batch_size][seq_len][vocab_size][dim]
  (tokens: [n]i64) (lengths: [batch_size]i64) (positions: [seq_len]i64)
  (weight: [vocab_size][dim]f16) : *[batch_size][seq_len][dim]f16 =
  let indices = embedding_indices tokens lengths positions vocab_size
  in map (map (\i -> if i < 0 then replicate dim 0f16 else weight[i])) indices

entry embedding_backward_padded [n][batch_size][seq_len][dim][vocab_size]
  (tokens: [n]i64) (lengths: [batch_size]i64) (positions: [seq_len]i64)
  (grad_output: [batch_size][seq_len][dim]f32)
  (grad_weight: *[vocab_size][dim]f32) : *[vocab_size][dim]f32 =
  let indices = embedding_indices tokens lengths positions vocab_size
  let values = map (map sanitize_f32) (flatten grad_output)
  in reduce_by_index grad_weight (map2 (+)) (replicate dim 0f32) (flatten indices) values

entry embedding_context_forward [n][batch][seq][vocab][dim]
  (tokens: [n]i64) (lengths: [batch]i64) (_positions: [seq]i64)
  (weight: [vocab][dim]f16) : *[batch][seq][dim]f16 =
  let width = assert (dim % 4 == 0 && n == batch*seq*4) (dim/4)
  let blocks = unflatten (flatten weight :> [(vocab*4)*width]f16)
  let ids = embedding_indices tokens (map (*4) lengths) (iota (seq*4)) (vocab*4)
  let result = map (map (\i -> if i < 0 then replicate width 0f16 else blocks[i])) ids
  in unflatten (unflatten (flatten (flatten result) :> [(batch*seq)*dim]f16))

entry embedding_context_backward [n][batch][seq][vocab][dim]
  (tokens: [n]i64) (lengths: [batch]i64) (_positions: [seq]i64)
  (grad_output: [batch][seq][dim]f32)
  (grad_weight: *[vocab][dim]f32) : *[vocab][dim]f32 =
  let width = assert (dim % 4 == 0 && n == batch*seq*4) (dim/4)
  let blocks = unflatten (flatten grad_weight :> [(vocab*4)*width]f32)
  let ids = embedding_indices tokens (map (*4) lengths) (iota (seq*4)) (vocab*4)
  let values = unflatten (map sanitize_f32 (flatten (flatten grad_output)) :> [(batch*(seq*4))*width]f32)
  let result = reduce_by_index blocks (map2 (+)) (replicate width 0f32) (flatten ids) values
  in unflatten (flatten result :> [vocab*dim]f32)

let norm64 [n] (x: [n]f64) = f64.sqrt (f64.sum (map (\v -> v*v) x))

let unit_vector [n] (x: [n]f64) (fallback: [n]f64) =
  let norm = norm64 x
  in if norm > 0 then map (/norm) x else fallback

let matvec [m][n] (w: [m][n]f32) (v: [n]f64) =
  map (\row -> f64.sum (map2 (\a b -> f64.f32 a*b) row v)) w

let max_row_sum [m][n] (w: [m][n]f32) =
  reduce f64.max 0 (map (\row -> f64.sum (map (\x -> f64.abs (f64.f32 x)) row)) w)

let spectral_bound [m][n] (w: [m][n]f32) =
  if n == 2 then gram_sigma_max_2col (w :> [m][2]f32)
  else if m == 2 then gram_sigma_max_2col (transpose w :> [n][2]f32)
  else let flat = flatten w
       in f64.sqrt (f64.min (dot64 flat flat) (max_row_sum w * max_row_sum (transpose w)))

entry embedding_spectral_normalize [vocab_size][dim]
  (weight: *[vocab_size][dim]f32)
  (u: *[vocab_size]f32)
  (v: *[dim]f32)
  (power_iters: i64)
  (target: f32) : (*[vocab_size][dim]f32, *[vocab_size]f32, *[dim]f32, f32, f32) =
  let w = assert (power_iters >= 0) (map (map sanitize_f32) weight)
  let wt = transpose w
  let (largest, idx) = reduce (\(a,i) (b,j) -> if a>b || (a==b && i<j) then (a,i) else (b,j))
    (0f64,0i64) (map2 (\col j -> (dot64 col col,j)) wt (iota dim))
  let axis = tabulate dim (\j -> f64.bool (j==idx))
  let seed = tabulate vocab_size (\i -> f64.bool (i==0))
  let u0 = unit_vector (map wide u) seed
  let v0 = unit_vector (map wide v) axis
  let fallback = if dim == 0 then u0 else unit_vector (map f64.f32 wt[idx]) u0
  let start = if power_iters > 0 then unit_vector (matvec wt u0) v0 else v0
  let (left,right) =
    loop (_a,b) = (u0,start) for _i < power_iters do
      let raw = matvec w b
      let next_u = unit_vector raw fallback
      let next_v = unit_vector (matvec wt next_u) axis
      in (next_u,next_v)
  let projection = matvec w right
  let best = norm64 projection
  let restart = best < f64.sqrt largest
  let final_v = if restart then axis else right
  let final_u = if restart then fallback else left
  let before = f64.max best (f64.sqrt largest)
  let bound = spectral_bound w
  let normalized = rescale w bound target
  let after = norm64 (matvec normalized final_v)
  in (normalized, map f32.f64 final_u, map f32.f64 final_v, finite32 before, finite32 after)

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

entry graph_batch_encode [n] (data_hashes: [n]u64) (seed: u64) : ([]u64, []f32, []f32, []f32, []f32, []i64, []i64) =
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

entry embedding_geometry [vocab][d] (source: [vocab][d]f16) : (f32,f32,f32,f32,f32,f32,f32) =
  let n = i64.min 64 vocab
  let size = f64.i64 (i64.max 1 n)
  let rows = tabulate n (\i -> map (sanitize_f32 <-< f32.f16) source[i*vocab/n])
  let energy = map (\v -> dot64 v v) rows
  let total = f64.sum energy
  let norms = map f64.sqrt energy
  let center = map (\col -> f64.sum (map f64.f32 col)/size) (transpose rows)
  let center_sq = f64.sum (map (\x -> x*x) center)
  let var_mean = f64.max 0 (total/size-center_sq)/f64.i64 (i64.max 1 d)
  let gram = tabulate n (\i -> tabulate n (\j -> dot64 rows[i] rows[j]))
  let energy_sq = f64.sum (map (\x -> x*x) (flatten gram))
  let effective_rank = if energy_sq > 0 then total*total/energy_sq else 0
  let cosine = f64.sum (flatten (tabulate n (\i -> tabulate n (\j ->
    if i == j || norms[i] == 0 || norms[j] == 0 then 0
    else gram[i,j]/(norms[i]*norms[j]))))) / f64.max 1 (size*(size-1))
  let lo = if n > 0 then reduce f64.min f64.inf norms else 0
  in (finite32 lo, finite32 (f64.sum norms/size), finite32 (reduce f64.max 0 norms),
      finite32 cosine, finite32 effective_rank, finite32 var_mean, finite32 (f64.sqrt center_sq))

entry embedding_sum_squares [vocab_size][dim] (source: [vocab_size][dim]f16) : f32 =
  let squared = map (\row ->
    map (\v ->
      let x = sanitize_f32 (f32.f16 v)
      in x * x) row) source
  let total = f32.sum (flatten squared)
  in sanitize_f32 total

type flow = {lo:f32, hi:f32, diffusion:bool, radix:i64, block:i64, stages:i64}

let flow_config (lo: f32) (hi: f32) (diffusion: bool) (radix: i64) (block: i64) (stages: i64) : flow =
  assert (lo >= -20 && lo <= hi && hi <= 20)
    {lo,hi,diffusion,radix,block,stages}

let diffuse [n] (p: flow) (row: [n]f32) =
  apply_diffuse row p.diffusion p.radix p.block p.stages

let rotate [h] (p: flow) (a: [h]f32) (b: [h]f32) =
  let left = map2 (\x y -> butterfly x (-y)) a b
  let right = map2 butterfly a b
  in diffuse p ((left ++ right) :> [h*2]f32)

let unrotate (p: flow) (h: i64) (row: [h*2]f32) =
  let z = diffuse p row
  let left = z[:h] :> [h]f32
  let right = z[h:] :> [h]f32
  in (map2 butterfly left right, map2 (\x y -> butterfly y (-x)) left right)

let activation (x: f64) =
  let result = f32.f64 x
  in assert (!f32.isinf result && !f32.isnan result) result

let activation_half (x: f32) =
  assert (f32.abs x <= 65504) (f16.f32 x)

let affine (w: [2]f16) (x: f32) =
  f64.f16 w[0] * f64.f32 x + f64.f16 w[1]

let log_scale (p: flow) (w: [2]f16) (x: f32) =
  let pre = affine w x
  let lo = f64.f32 p.lo
  let hi = f64.f32 p.hi
  let clipped = f32.f64 (f64.max lo (f64.min hi pre))
  in assert (!f64.isnan pre) (clipped, pre > lo && pre < hi)

let translate (inverse: bool) (w: [2]f16) (a: f32) (b: f32) =
  let t = affine w a
  in activation (f64.f32 b + (if inverse then -t else t))

let dilate (inverse: bool) (x: f32) (s: f32) =
  let y = activation (f64.f32 x * f64.exp (if inverse then -f64.f32 s else f64.f32 s))
  in assert (x == 0 || y != 0) y

let coupling [h] (p: flow) (inverse: bool) (ws: [h][2]f16) (wt: [h][2]f16) (row: [h*2]f32) =
  let (a,b) = if inverse then unrotate p h row
              else (row[:h] :> [h]f32, row[h:] :> [h]f32)
  let x2 = if inverse then map3 (translate true) wt a b else b
  let (s,active) = unzip (map2 (log_scale p) ws x2)
  let scaled = map2 (dilate inverse) a s
  let u = if inverse then a else scaled
  let x1 = if inverse then scaled else a
  let result = if inverse then (x1 ++ x2) :> [h*2]f32
               else rotate p u (map3 (translate false) wt u x2)
  in (result, s, active, x1, x2, u)

let layer_number (inverse: bool) (layers: i64) (i: i64) =
  if inverse then layers-1-i else i

let run_layers [h][layers][n] (p: flow) (inverse: bool) (count: i64)
    (ws: [layers][h][2]f16) (wt: [layers][h][2]f16) (input: [n][h*2]f32) =
  loop (rows,ld) = (input,0f64) for i < count do
    let l = layer_number inverse layers i
    let (result,changes) = unzip (map (\row ->
      let (x,s,_,_,_,_) = coupling p inverse ws[l] wt[l] row
      in (x,f64.sum (map f64.f32 s))) rows)
    let change = f64.sum changes
    in (result,ld + (if inverse then -change else change))

let stack_output [b][n][h][layers] (p: flow) (inverse: bool)
    (ws: [layers][h][2]f16) (wt: [layers][h][2]f16) (x: [b][n][h*2]f16) =
  if layers == 0 then copy x else
    let (out,_) = run_layers p inverse layers ws wt (map (map f32.f16) (flatten x))
    in copy (unflatten (map (map activation_half) out) :> [b][n][h*2]f16)

entry rsf_forward [n][half] (input: [n][half*2]f16)
  (weights_s: [half][2]f16) (weights_t: [half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool) (radix: i64) (block: i64) (stages: i64)
  : *[n][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in map (\row ->
    let (out,_,_,_,_,_) = coupling p false weights_s weights_t (map f32.f16 row)
    in map activation_half out) input

entry rsf_stack_forward [batch_size][seq_len][half][num_layers]
  (inputs: [batch_size][seq_len][half*2]f16)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool) (radix: i64) (block: i64) (stages: i64)
  : *[batch_size][seq_len][half*2]f16 =
  stack_output (flow_config clip_min clip_max diffusion radix block stages) false weights_s weights_t inputs

entry rsf_stack_inverse [batch_size][seq_len][half][num_layers]
  (outputs: [batch_size][seq_len][half*2]f16)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool) (radix: i64) (block: i64) (stages: i64)
  : *[batch_size][seq_len][half*2]f16 =
  stack_output (flow_config clip_min clip_max diffusion radix block stages) true weights_s weights_t outputs

let layer_adjoint [h] (p: flow) (inverse: bool) (shift: f64)
    (ws: [h][2]f16) (wt: [h][2]f16) (row: [h*2]f32) (grad: [h*2]f32) =
  let (_,s,active,x1,x2,u) = coupling p inverse ws wt row
  let (g1,g2) = if inverse then (grad[:h] :> [h]f32, grad[h:] :> [h]f32)
                else unrotate p h grad
  let parts = tabulate h (\j ->
    let a = f64.f32 g1[j]
    let b = f64.f32 g2[j]
    let tw = f64.f16 wt[j,0]
    let sw = f64.f16 ws[j,0]
    let du = if inverse then a else a + b*tw
    let scale = f64.exp (f64.f32 s[j])
    let raw = if inverse then shift - a * f64.f32 x1[j] else du * f64.f32 u[j] - shift
    let ds = if active[j] then raw else 0
    let dx2 = b + ds*sw
    let dt = if inverse then -dx2 else b
    let dx1 = if inverse then a/scale - dx2*tw else du*scale
    in (ds*f64.f32 x2[j],ds,dt*f64.f32 u[j],dt,finite32 dx1,finite32 dx2))
  let left = map (\(_,_,_,_,x,_) -> x) parts
  let right = map (\(_,_,_,_,_,y) -> y) parts
  let next = if inverse then rotate p left right else (left ++ right) :> [h*2]f32
  in (map (\(a,b,c,d,_,_) -> (a,b,c,d)) parts, next)

let backprop [n][layers][h] (p: flow) (inverse: bool) (shift: f64)
    (ws: [layers][h][2]f16) (wt: [layers][h][2]f16)
    (inputs: [n][h*2]f32) (outputs: [n][h*2]f32) (gradient: [n][h*2]f32)
    (initial_s: *[layers][h][2]f64) (initial_t: *[layers][h][2]f64) =
  let (gs,gt,g,_) = loop (sg,tg,delta,state) = (initial_s,initial_t,gradient,outputs) for j < layers do
    let l = layer_number inverse layers (layers-1-j)
    let previous = (if j+1 == layers then inputs else map (\row ->
      let (x,_,_,_,_,_) = coupling p (!inverse) ws[l] wt[l] row
      in x) state) :> [n][h*2]f32
    let (terms,dx) = unzip (map2 (layer_adjoint p inverse shift ws[l] wt[l]) previous delta)
    let sums = map (reduce (\(a,b,c,d) (e,f,k,r) -> (a+e,b+f,c+k,d+r))
      (0f64,0f64,0f64,0f64)) (transpose terms)
    let ds = map2 (\prev (a,b,_,_) -> [prev[0]+a,prev[1]+b]) sg[l] sums
    let dt = map2 (\prev (_,_,c,d) -> [prev[0]+c,prev[1]+d]) tg[l] sums
    in (sg with [l] = ds,tg with [l] = dt,dx,previous)
  in (gs,gt,g)

let active_slots [batch] (seq: i64) (lengths: [batch]i64) =
  filter (\i -> i % seq < lengths[i/seq]) (iota (batch*seq))

let select_rows [b][n][width][k] (indices: [k]i64) (input: [b][n][width]f16) =
  let flat = flatten input
  in map (\i -> map (\v -> sanitize_f32 (f32.f16 v)) flat[i]) indices

let residual [n][d] (mean: bool) (scale: f32) (x: [n][d]f32) (y: [n][d]f32) =
  let divisor = if mean then f64.max 1 (f64.i64 n * f64.i64 d) else 1
  let diff = map2 (map2 (\a b -> f64.f32 a - f64.f32 b)) x y
  let loss = f64.sum (map (\e -> if f64.abs e <= 100 then e*e else 200*f64.abs e - 10000) (flatten diff)) / divisor
  let grad = map (map (\e ->
    finite32 (2*f64.max (-100) (f64.min 100 e)*f64.f32 scale/divisor))) diff
  in (loss,grad)

let scale_gradients [l][h] (factor: f32) (values: [l][h][2]f64) =
  map (map (map (\v -> finite32 (v * f64.f32 factor)))) values

let padded_delta [k][d] (batch: i64) (seq: i64) (indices: [k]i64) (values: [k][d]f32) =
  let dest = replicate (batch*seq) (replicate d 0f32)
  in unflatten (scatter dest indices values) :> [batch][seq][d]f32

entry rsf_stack_backward_gradients_fused [batch_size][seq_len][half][num_layers]
  (final_outputs: [batch_size][seq_len][half*2]f16)
  (targets: [batch_size][seq_len][half*2]f16)
  (originals: [batch_size][seq_len][half*2]f16)
  (lengths: [batch_size]i64)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (grad_mean: bool)
  (gradient_scale: f32)
  (clip_min: f32)
  (clip_max: f32)
  (reconstruction_alpha: f32)
  (forward_scale: f32)
  (logdet_weight: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : (*[num_layers][half][2]f32, *[num_layers][half][2]f32,
     *[batch_size][seq_len][half*2]f32,
     f32, f32, f32) =
  let p = assert (reconstruction_alpha >= 0 && forward_scale >= 0 && gradient_scale >= 0)
          (flow_config clip_min clip_max diffusion radix block stages)
  let indices = active_slots seq_len lengths
  let divisor = if grad_mean then f64.i64 (i64.max 1 (length indices)) else 1
  let y = select_rows indices final_outputs
  let target = select_rows indices targets
  let x = select_rows indices originals
  let (loss,prediction) = residual grad_mean forward_scale y target
  let (reconstructed,_) = run_layers p true num_layers weights_s weights_t y
  let (recon_loss,dr) = residual grad_mean reconstruction_alpha reconstructed x
  let zeros = replicate num_layers (replicate half [0f64,0f64])
  let (rs,rt,dy) = if reconstruction_alpha > 0 then
    backprop p true 0 weights_s weights_t y reconstructed dr (copy zeros) (copy zeros)
    else (copy zeros,copy zeros,dr)
  let upstream = map2 (map2 (\a b -> finite32 (f64.f32 a + f64.f32 b))) prediction dy
  let (_,ld_total) = run_layers p false num_layers weights_s weights_t x
  let width = f64.i64 (i64.max 1 (num_layers*half))
  let shift = (if grad_mean then 1 else f64.i64 (2*half)) * (-2)*f64.f32 logdet_weight*ld_total/(divisor*width*width*f64.i64 (i64.max 1 (length indices)))
  let (gs,gt,dx) = backprop p false shift weights_s weights_t
                     x y upstream (copy rs) (copy rt)
  let delta = map2 (map2 (\a b -> finite32 (f64.f32 a - f64.f32 b))) dx dr
  let ld = ld_total / divisor
  in (scale_gradients gradient_scale gs, scale_gradients gradient_scale gt,
      copy (padded_delta batch_size seq_len indices delta),
      finite32 (loss * f64.f32 forward_scale + recon_loss*f64.f32 reconstruction_alpha - shift*ld_total/2), finite32 recon_loss, finite32 ld)

let angular [n][d] (mean: bool) (scale: f32) (rows: [n][d]f32) (targets: [n][d]f32) =
  let divisor = if mean then f64.i64 (i64.max 1 n) else 1 / f64.i64 d
  let (loss,grads) = unzip (tabulate n (\i ->
    let x = rows[i]
    let t = targets[i]
    let neg = targets[(i+1)%i64.max 1 n]
    let xx = 1e-12 + dot64 x x
    let tx = f64.sqrt (xx*(1e-12 + dot64 t t))
    let nx = f64.sqrt (xx*(1e-12 + dot64 neg neg))
    let pos = dot64 x t / tx
    let other = dot64 x neg / nx
    let valid = dot64 t t > 0
    let gap = if valid && t != neg then f64.max 0 (0.2+other-pos) else 0
    let g = tabulate d (\j ->
      let dp = f64.f32 t[j]/tx - pos*f64.f32 x[j]/xx
      let dn = f64.f32 neg[j]/nx - other*f64.f32 x[j]/xx
      in if valid then finite32 ((gap*(dn-dp)-dp)*f64.f32 scale/divisor) else 0)
    in (if valid then 1-pos+gap*gap/2 else 0,g)))
  in (f64.sum loss/divisor,grads)

entry rsf_train_prediction [batch_size][seq_len][half][num_layers]
  (targets: [batch_size][seq_len][half*2]f16)
  (originals: [batch_size][seq_len][half*2]f16)
  (lengths: [batch_size]i64)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (grad_mean: bool)
  (gradient_scale: f32)
  (clip_min: f32)
  (clip_max: f32)
  (reconstruction_alpha: f32)
  (forward_scale: f32)
  (logdet_weight: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : (*[num_layers][half][2]f32, *[num_layers][half][2]f32,
     *[batch_size][seq_len][half*2]f32,
     f32, f32, f32) =
  let p = assert (reconstruction_alpha >= 0 && forward_scale >= 0 && gradient_scale >= 0)
          (flow_config clip_min clip_max diffusion radix block stages)
  let indices = active_slots seq_len lengths
  let divisor = if grad_mean then f64.i64 (i64.max 1 (length indices)) else 1
  let target = select_rows indices targets
  let x = select_rows indices originals
  let (y,total) = run_layers p false num_layers weights_s weights_t x
  let (prediction,g) = angular grad_mean forward_scale y target
  let (radial,gr) = residual grad_mean forward_scale y target
  let upstream = map2 (map2 (+)) g gr
  let zeros = replicate num_layers (replicate half [0f64,0f64])
  let (rs,rt,direct,reverse) = if reconstruction_alpha > 0 then
    let (back,_) = run_layers p true num_layers weights_s weights_t target
    let (err,dr) = residual grad_mean reconstruction_alpha back x
    let (s,t,_) = backprop p true 0 weights_s weights_t target back dr (copy zeros) (copy zeros)
    in (s,t,dr,err)
    else (copy zeros,copy zeros,map (map (\_ -> 0f32)) x,0f64)
  let width = f64.i64 (i64.max 1 (num_layers*half))
  let shift = (if grad_mean then 1 else f64.i64 (2*half)) * (-2)*f64.f32 logdet_weight*total/(divisor*width*width*f64.i64 (i64.max 1 (length indices)))
  let (gs,gt,dx) = backprop p false shift weights_s weights_t x y upstream (copy rs) (copy rt)
  let delta = map2 (map2 (-)) dx direct
  let loss = (prediction+radial)*f64.f32 forward_scale + reverse*f64.f32 reconstruction_alpha - shift*total/2
  in (scale_gradients gradient_scale gs, scale_gradients gradient_scale gt,
      copy (padded_delta batch_size seq_len indices delta),
      finite32 loss, finite32 reverse, finite32 (total/divisor))

entry rsf_stack_midpoint_fused [batch_size][seq_len][half][num_layers]
  (inputs: [batch_size][seq_len][half*2]f16)
  (targets: [batch_size][seq_len][half*2]f16)
  (lengths: [batch_size]i64)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (logdet_weight: f32)
  (diffusion: bool)
  (grad_mean: bool)
  (gradient_scale: f32)
  (radix: i64) (block: i64) (stages: i64)
  : (*[num_layers][half][2]f32, *[num_layers][half][2]f32,
     *[batch_size][seq_len][half*2]f32,
     f32, f32, f32) =
  let p = flow_config clip_min clip_max diffusion radix block stages
  let split = num_layers/2
  let indices = active_slots seq_len lengths
  let divisor = if grad_mean then f64.i64 (i64.max 1 (length indices)) else 1
  let x = select_rows indices inputs
  let target = select_rows indices targets
  let (z,ld_fwd) = run_layers p false split weights_s weights_t x
  let (w,ld_inv) = run_layers p true (num_layers-split) weights_s weights_t target
  let volume_size = f64.i64 (i64.max 1 (num_layers*half))
  let shift = (if grad_mean then 1 else f64.i64 (2*half)) * (-2) * f64.f32 logdet_weight * (ld_fwd+ld_inv) / (divisor*volume_size*volume_size*f64.i64 (i64.max 1 (length indices)))
  let (loss,gz) = residual grad_mean 1 z w
  let gw = map (map (\v -> -v)) gz
  let zeros n = replicate n (replicate half [0f64,0f64])
  let (fs,ft,delta) = backprop p false shift weights_s[:split] weights_t[:split] x z gz
                        (zeros split) (zeros split)
  let (bs,bt,_) = backprop p true shift weights_s[split:] weights_t[split:] target w gw
                    (zeros (num_layers-split)) (zeros (num_layers-split))
  in (scale_gradients gradient_scale ((fs ++ bs) :> [num_layers][half][2]f64),
      scale_gradients gradient_scale ((ft ++ bt) :> [num_layers][half][2]f64),
      copy (padded_delta batch_size seq_len indices delta),
      finite32 loss, finite32 (ld_fwd / divisor), finite32 (ld_inv / divisor))

let strict_keys [n][h] (x: [n][h]f32) =
  transpose (map (\col ->
    let inclusive = scan (+) 0f64 (map f64.f32 col)
    in tabulate n (\i -> if i==0 then 0f32 else activation inclusive[i-1])) (transpose x))

let masked_keys [n][h][k] (offsets: [n]i64) (sources: [k]i64) (x: [n][h]f32) =
  tabulate n (\i ->
    let start = if i==0 then 0 else offsets[i-1]
    in tabulate h (\j ->
      activation (f64.sum (map (\src -> f64.f32 x[src,j]) sources[start:offsets[i]]))))

let full_mask [n] (mask: [n][n]u8) =
  let flags = tabulate n (\i ->
    tabulate n (\j -> (mask[i,j] <= 1 && (j<i || mask[i,j]==0), mask[i,j] == u8.bool (j<i))))
  let (valid,full) = reduce (\(a,b) (c,d) -> (a&&c,b&&d)) (true,true) (flatten flags)
  in assert valid full

let causal_layer [n][h] (keys: [n][h]f32 -> [n][h]f32) (p: flow) (inverse: bool)
    (ws: [h][2]f16) (wt: [h][2]f16) (x: [n][h*2]f32) =
  let (a,b) = unzip (map (\row -> if inverse then unrotate p h row
                        else (row[:h] :> [h]f32,row[h:] :> [h]f32)) x)
  let x2 = if inverse then map2 (map3 (translate true) wt) a b else b
  in map3 (\row key other ->
    let (s,_) = unzip (map2 (log_scale p) ws key)
    let scaled = map2 (dilate inverse) row s
    in if inverse then (scaled ++ other) :> [h*2]f32
       else rotate p scaled (map3 (translate false) wt scaled other)) a (keys x2) x2

let causal_stack [batch][n][h][layers] (keys: [n][h]f32 -> [n][h]f32) (p: flow) (inverse: bool)
    (ws: [layers][h][2]f16) (wt: [layers][h][2]f16) (x: [batch][n][h*2]f16) =
  if layers==0 then copy x else
    map (\seq ->
      let result = loop cur = map (map f32.f16) seq for i < layers do
        let l = layer_number inverse layers i
        in causal_layer keys p inverse ws[l] wt[l] cur
      in map (map activation_half) result) x

let masked_stack [batch][n][h][layers] (p: flow) (inverse: bool) (mask: [n][n]u8)
    (ws: [layers][h][2]f16) (wt: [layers][h][2]f16) (x: [batch][n][h*2]f16) =
  let full = full_mask mask
  let offsets = scan (+) 0i64 (map (\row -> i64.sum (map i64.u8 row)) mask)
  let flat = flatten mask
  let sources = if full then [] else map (\k -> k % n) (filter (\k -> flat[k] == 1) (iota (length flat)))
  in causal_stack (\rows -> if full then strict_keys rows else masked_keys offsets sources rows)
      p inverse ws wt x

entry rsf_causal_bitmask_forward [batch][seq_len][half]
  (x: [batch][seq_len][half*2]f16)
  (bitmask: [seq_len][seq_len]u8)
  (weights_s: [half][2]f16)
  (weights_t: [half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : *[batch][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in masked_stack p false bitmask [weights_s] [weights_t] x

entry rsf_causal_bitmask_forward_stack [batch][seq_len][half][num_layers]
  (x: [batch][seq_len][half*2]f16)
  (bitmask: [seq_len][seq_len]u8)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : *[batch][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in masked_stack p false bitmask weights_s weights_t x

entry rsf_stack_forward_causal [batch_size][seq_len][half][num_layers]
  (inputs: [batch_size][seq_len][half*2]f16)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool) (radix: i64) (block: i64) (stages: i64)
  : *[batch_size][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in causal_stack strict_keys p false weights_s weights_t inputs

entry rsf_causal_bitmask_inverse [batch][seq_len][half]
  (y: [batch][seq_len][half*2]f16)
  (bitmask: [seq_len][seq_len]u8)
  (weights_s: [half][2]f16)
  (weights_t: [half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : *[batch][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in masked_stack p true bitmask [weights_s] [weights_t] y

entry rsf_causal_bitmask_inverse_stack [batch][seq_len][half][num_layers]
  (y: [batch][seq_len][half*2]f16)
  (bitmask: [seq_len][seq_len]u8)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool)
  (radix: i64) (block: i64) (stages: i64)
  : *[batch][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in masked_stack p true bitmask weights_s weights_t y

entry rsf_stack_inverse_causal [batch_size][seq_len][half][num_layers]
  (outputs: [batch_size][seq_len][half*2]f16)
  (weights_s: [num_layers][half][2]f16)
  (weights_t: [num_layers][half][2]f16)
  (clip_min: f32) (clip_max: f32)
  (diffusion: bool) (radix: i64) (block: i64) (stages: i64)
  : *[batch_size][seq_len][half*2]f16 =
  let p = flow_config clip_min clip_max diffusion radix block stages
  in causal_stack strict_keys p true weights_s weights_t outputs

let permute_row [width] (distance:i64) (row:[width]f32) =
  tabulate width (\j -> row[(j+distance)%width])

let causal_keys [n][h] (x:[n][h]f32) =
  map2 (\i row -> map (\v -> v / f32.sqrt (f32.i64 (i64.max 1 i))) row)
    (iota n) (strict_keys x)

let sequence_layer [n][h] (p:flow) (layer:i64) (ws:[h][2]f16) (wt:[h][2]f16)
                   (x:[n][h*2]f32) =
  let rows = map (permute_row (layer+1)) x
  let second = map (\row -> row[h:] :> [h]f32) rows
  let keys = causal_keys second
  in unzip (map3 (\row key b ->
    let (s,_) = unzip (map2 (log_scale p) ws key)
    let u = map2 (dilate false) (row[:h] :> [h]f32) s
    in (rotate p u (map3 (translate false) wt u b), f64.sum (map f64.f32 s)))
    rows keys second)

let sequence_adjoint [n][h] (p:flow) (layer:i64) (volume:f64)
                     (ws:[h][2]f16) (wt:[h][2]f16)
                     (x:[n][h*2]f32) (grad:[n][h*2]f32) (length_n:i64) =
  let (u,v) = unzip (map (unrotate p h) x)
  let (du,dv) = unzip (map (unrotate p h) grad)
  let second = map2 (map3 (translate true) wt) u v
  let keys = causal_keys second
  let terms = tabulate n (\i -> tabulate h (\j ->
    let (s,active) = log_scale p ws[j] keys[i,j]
    let a = dilate true u[i,j] s
    let db = f64.f32 dv[i,j]
    let mixed = f64.f32 du[i,j] + f64.f16 wt[j,0]*db
    let ds = if active && i<length_n then mixed*f64.f32 u[i,j]+volume else 0
    let dk = ds*f64.f16 ws[j,0]/f64.sqrt (f64.i64 (i64.max 1 i))
    in (a,finite32 (mixed*f64.exp (f64.f32 s)),finite32 dk,
        (ds*f64.f32 keys[i,j],ds,db*f64.f32 u[i,j],db))))
  let first = map (map (\(a,_,_,_) -> a)) terms
  let da = map (map (\(_,a,_,_) -> a)) terms
  let dk = map (map (\(_,_,k,_) -> k)) terms
  let db = map2 (map2 (+)) dv (reverse (strict_keys (reverse dk)))
  let join a b = permute_row (-layer-1) ((a ++ b) :> [h*2]f32)
  in (map2 join first second, map2 join da db,map (map (\(_,_,_,t) -> t)) terms)

entry rsf_train_causal [b][n][h][layers]
  (targets:[b][n][h*2]f16) (inputs:[b][n][h*2]f16) (lengths:[b]i64)
  (ws:[layers][h][2]f16) (wt:[layers][h][2]f16)
  (mean:bool) (factor:f32) (lo:f32) (hi:f32) (inverse_weight:f32)
  (forward_weight:f32) (volume_weight:f32) (diffusion:bool)
  (radix:i64) (block:i64) (stages:i64)
  : (*[layers][h][5]f32,*[layers][h][5]f32,*[b][n][h*2]f32,f32,f32,f32) =
  let p = assert (inverse_weight==0 && forward_weight>=0 && volume_weight>=0)
          (flow_config lo hi diffusion radix block stages)
  let indices = active_slots n lengths
  let start = map (map (map f32.f16)) inputs
  let (y,total) = loop (x,ld) = (start,0f64) for l < layers do
    let (out,volumes) = unzip (map (sequence_layer p l ws[l] wt[l]) x)
    let flat = flatten volumes
    in (out,ld+f64.sum (map (\i -> flat[i]) indices))
  let target = select_rows indices targets
  let flat = flatten y
  let active = map (\i -> flat[i]) indices
  let (angular_loss,g) = angular mean forward_weight active target
  let (radial,gr) = residual mean forward_weight active target
  let upstream = padded_delta b n indices (map2 (map2 (+)) g gr)
  let count = f64.i64 (i64.max 1 (length indices))
  let divisor = if mean then count else 1
  let width = f64.i64 (i64.max 1 (layers*h))
  let volume = (if mean then 1 else f64.i64 (2*h)) * 2*f64.f32 volume_weight*total/(width*width*count*divisor)
  let zeros = replicate layers (replicate h (replicate 5 0f64))
  let (gs,gt,delta,reconstructed) =
    loop (sg,tg,grad,state) = (copy zeros,copy zeros,upstream,y) for step < layers do
      let l = layers-1-step
      let result = map3 (sequence_adjoint p l volume ws[l] wt[l]) state grad lengths
      let previous = map (\(x,_,_) -> x) result
      let dx = map (\(_,x,_) -> x) result
      let sample_sums = map (\(_,_,terms) -> map (reduce
        (\(a1,b1,c1,d1) (a2,b2,c2,d2) -> (a1+a2,b1+b2,c1+c2,d1+d2))
        (0f64,0f64,0f64,0f64)) (transpose terms)) result
      let moments len a b1 =
        let weight = if len==0 then 0 else if mean then count/f64.i64 len else 1
        in [a,b1,a*a*weight,a*b1*weight,b1*b1*weight]
      let sums samples = reduce (map2 (+)) (replicate 5 0f64) samples
      let ds = map (\col -> sums (map2 (\len (a1,b1,_,_) -> moments len a1 b1) lengths col)) (transpose sample_sums)
      let dt = map (\col -> sums (map2 (\len (_,_,c1,d1) -> moments len c1 d1) lengths col)) (transpose sample_sums)
      in (sg with [l] = ds,tg with [l] = dt,dx,previous)
  let (drift,_) = residual mean 0 (flatten reconstructed) (flatten start)
  let loss = (angular_loss+radial)*f64.f32 forward_weight+volume*total/2
  let scale = map (map (map (\x -> finite32 (f64.f32 factor*x))))
  in (scale gs,scale gt,copy delta,
      finite32 loss,finite32 drift,finite32 (total/divisor))

entry zeros_tensor_f32 (rows:i64) (cols:i64) (width:i64) : *[rows][cols][width]f32 =
  replicate rows (replicate cols (replicate width 0f32))
