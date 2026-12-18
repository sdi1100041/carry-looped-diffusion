"""Discrete-diffusion training objectives.

Lives in `parcae_lm` (pure torch, no lightning/torchdata) so that BOTH the
training venv and the eval venv can import it. The eval scorer
(eval/run_parcae_eval.py --arch uniform) and scripts/train.py must use the SAME
function: a divergence between the training objective and the eval scorer would
be invisible and would corrupt every eval number.
"""

import math

import torch


def uniform_forward_process(x0, vocab_size, eps_lo, eps_hi, generator=None, antithetic=True):
    """UNIFORM-state forward process (UDLM / 'D3PM-uniform'), continuous time.

        alpha_t = 1 - t ;  q(z_t | x0) = Cat(z_t ; alpha_t*onehot(x0) + (1-alpha_t)/N)

    With prob t, resample the token uniformly from ALL N ids. The resample MAY
    land back on x0 -- that is REQUIRED for the marginal above to be correct; do
    NOT sample from the N-1 "other" ids.

    Differences from mdm_forward_process that matter:
      * no mask token, so N = the REAL vocab (32768), not vocab_size+1;
      * targets are x0 at EVERY position and there is no ignore_index -- under
        uniform noise no position has a degenerate reverse posterior, so the ELBO
        sums over all L positions (contrast masked, where q(z_s|z_t,x)=Cat(z_s;z_t)
        at uncorrupted positions makes their KL exactly 0);
      * t must be handed to the model (see TimestepEmbedding) because it is not
        recoverable from z_t.
    t is clamped to [eps_lo, 1-eps_hi]: at t->0, log(1-alpha_t) -> -inf (mirror of
    the masked 1/p_mask blowup); at t->1 the finite limit is computed as 0/0 and
    goes NaN once (1-t) rounds to 0 in fp32.
    Per-SEQUENCE t, stratified across the batch (UDLM antithetic_sampling=True).
    Returns (noisy, targets, t)."""
    b, l = x0.shape
    u = torch.rand(b, device=x0.device, generator=generator)
    if antithetic:  # one uniform draw per 1/b stratum
        u = (u / b + torch.arange(b, device=x0.device, dtype=u.dtype) / b) % 1.0
    t = eps_lo + (1.0 - eps_lo - eps_hi) * u
    move = torch.rand(b, l, device=x0.device, generator=generator) < t[:, None]
    unif = torch.randint(0, vocab_size, x0.shape, device=x0.device, generator=generator)
    noisy = torch.where(move, unif, x0)
    return noisy, x0, t


def uniform_loss(logits, noisy, targets, t, vocab_size):
    """Mean over ALL positions of uniform_token_loss -> per-token nats, on the
    same scale as an AR NLL/token and as mdm_loss. See uniform_token_loss."""
    b, l = targets.shape
    return uniform_token_loss(logits, noisy, targets, t, vocab_size).sum() / (b * l)


def uniform_token_loss(logits, noisy, targets, t, vocab_size):
    """UDLM continuous-time uniform NELBO (Schiff et al., ICLR 2025, eq. 18/19),
    PER POSITION -> [B, L] in nats.

    Training reduces this over all positions (uniform_loss); conditional scoring
    for multiple choice sums it over CONTINUATION positions only, with the prompt
    held clean. Both paths must use this one function -- a divergence between the
    training objective and the eval scorer would be invisible and would corrupt
    every eval number.

    Algebraically identical to the reference implementation
    (kuleshov-group/discrete-diffusion-guidance, diffusion.py) but written to
    avoid materializing three extra [B,L,V] tensors and to be far more accurate at
    small t, where their `term1 - term2` cancels two O(N/t) quantities.

    MUST run in fp32: at N=32768 and t=0.5 a bf16 evaluation errs by ~0.2
    nats/token, which is larger than the whole masked-vs-uniform effect.

    Exact invariants (used by tests/test_uniform_objective.py):
      * logits == 0 (uniform predictor)  -> loss == log(N)
      * x_theta a constant distribution c -> loss == -sum_x p(x) log c(x)
      * x_theta == onehot(x0)            -> loss == 0 ; loss >= 0 pointwise
    """
    b, l = targets.shape
    tt = t.reshape(b, 1).expand(b, l).reshape(-1)
    return uniform_pos_loss(logits[..., :vocab_size].reshape(b * l, -1),
                            noisy.reshape(-1), targets.reshape(-1),
                            tt, vocab_size).reshape(b, l)


def uniform_pos_loss(logits, noisy, targets, t, vocab_size):
    """FLAT per-position kernel: logits [M, V], noisy/targets/t [M] -> loss [M].

    Exposed so callers can score ONLY the positions they need. Materializing full
    [B, L, V] fp32 logits OOMs at CORE prompt lengths (384 rows x ~700 tokens x
    32768 x 4B = 35 GiB); gathering hidden states first and applying the head at
    the continuation positions makes it ~1 MB/row. Same trick the masked scorer
    uses (see mdm_trunk_masked_logprobs).
    """
    N = float(vocab_size)
    logp = logits[:, :vocab_size].float().log_softmax(-1)      # [M, V], fp32
    a = (1.0 - t).float().unsqueeze(-1)                        # alpha_t   [M,1]
    m = t.float().unsqueeze(-1)                                # 1-alpha_t [M,1]
    A = N * a + m
    log_u = torch.logaddexp(math.log(N) + a.log() + logp, m.log())
    S = log_u.sum(-1)
    log_u_zt = log_u.gather(-1, noisy.unsqueeze(-1)).squeeze(-1)
    log_u_x0 = log_u.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    u_zt = log_u_zt.exp()
    a, m, A = a.squeeze(-1), m.squeeze(-1), A.squeeze(-1)
    xbar_zt = torch.where(noisy == targets, A, m)
    term2 = (N * log_u_zt - N * xbar_zt.log() - N * a * log_u_x0 - m * S
             + A * A.log() + (N - 1.0) * m * m.log()) / xbar_zt
    term1 = N / xbar_zt - N / u_zt
    return (term2 - term1) / (N * a)
