import "sfd_common"

entry dense_blocks [n] (w: [n*2]f32) (grad: [n*2]f32) (mom: [n*2]f32)
                   (diag: [n*2]f32) (off: [n]f32)
                   (rate: f32) (beta: f32) (gamma: f32) (step: i64)
                   (eps: f32) (trust: f32) (floor: f32) (clip: f32) =
  let p = coefficients rate beta gamma step eps trust floor
  let next = tabulate n (\i ->
    let j = 2*i
    let (a,b,c) = sfd_block_2x2_update p [w[j],w[j+1]]
                  [grad[j]*clip,grad[j+1]*clip] [mom[j],mom[j+1]]
                  [diag[j],off[i],diag[j+1]]
    in (a,b,[c[0],c[2]],c[1]))
  in (flatten (map (\(a,_,_,_) -> a) next),
      flatten (map (\(_,b,_,_) -> b) next),
      flatten (map (\(_,_,c,_) -> c) next),
      map (\(_,_,_,d) -> d) next)

entry dense_diagonal [n] (w: [n]f32) (grad: [n]f32) (mom: [n]f32) (diag: [n]f32)
                     (rate: f32) (beta: f32) (gamma: f32) (step: i64)
                     (eps: f32) (trust: f32) (floor: f32) (clip: f32) =
  let p = coefficients rate beta gamma step eps trust floor
  let next = map4 (\weight g m f ->
    let v = g*clip
    let mn = momentum_next p m v
    let fn = cap_fisher_diag (p.gamma * wide f + (1-p.gamma)*wide v*wide v)
    let delta = p.lr * wide mn / (p.mc * (f64.sqrt (wide fn / p.fc) + p.eps))
    in (apply_step weight delta (trust_scale p weight delta),mn,fn)) w grad mom diag
  in (map (\(a,_,_) -> a) next, map (\(_,b,_) -> b) next, map (\(_,_,c) -> c) next)
