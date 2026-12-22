"""First-layer causal recurrence, specialized for the 32-wide R5 trainer.

Only the GRU state feeds the next query, never the evidence-mixed output.
Keep this small serial part on the host. Transfer a packed window, rather
than synchronizing the GPU for each token. Cross-window history and hidden
state are separate inputs because their gradients follow separate paths.
"""

import math

import numpy as np
import torch
from torch.autograd.function import once_differentiable


def _views(buf, n, prefix):
    shapes = (
        (n, 32), (prefix, 32), (32,), (1,),  # input, history, initial, gain
        (96, 32), (96, 32), (96,), (96,),    # GRUCell
        (96, 32), (96,), (32, 32), (32,),    # multi-head attention
    )
    start = 0
    for shape in shapes:
        end = start + math.prod(shape)
        yield buf[start:end].reshape(shape)
        start = end
    if start != len(buf):
        raise ValueError("Unexpected recurrent parameter layout")


def _softmax(logits):
    logits -= logits.max(axis=0)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=0)
    return logits


def _forward(buf, n, m):
    x, past, initial, gain, wi, wh, bi, bh, proj, bias, wo, bo = _views(buf, n, m)
    all_h = np.empty((m + n, 32), dtype=x.dtype)
    all_h[:m] = past
    hidden = all_h[m:]
    kv = np.empty((m + n, 64), dtype=x.dtype)
    kv[:m] = past @ proj[32:].T + bias[32:]
    keys, vals = kv.reshape(m+n, 2, 4, 8).transpose(1, 0, 2, 3)
    y, words = np.empty_like(x), np.empty_like(x)
    gates = np.empty((n, 4, 32), dtype=x.dtype)
    prev = initial
    cache = []
    for i in range(n):
        t = m + i
        if t:
            history = all_h[:t]
            a = _softmax((history @ x[i]) * (32 ** -0.5))
            recall = a @ history
            y[i] = x[i] + gain * recall
            q = (proj[:32] @ y[i] + bias[:32]).reshape(4, 8)
            p = _softmax(np.einsum("thd,hd->th", keys[:t], q) * (8 ** -0.5))
            read = np.einsum("th,thd->hd", p, vals[:t]).reshape(32)
            words[i] = y[i] + (wo @ read + bo)
            cache.append((a, recall, q, p, read))
        else:
            words[i] = x[i]
            cache.append(None)
        xi = wi @ words[i] + bi
        hh = wh @ prev + bh
        gates[i, :2] = (1 / (1 + np.exp(-(xi[:64] + hh[:64])))).reshape(2, 32)
        reset, update, candidate, recurrent = gates[i]
        recurrent[:] = hh[64:]
        candidate[:] = np.tanh(xi[64:] + reset * recurrent)
        hidden[i] = candidate + update * (prev - candidate)
        prev = hidden[i]
        if i + 1 < n:
            kv[t] = proj[32:] @ prev + bias[32:]
    return np.stack((words, hidden)), (all_h, kv, y, words, gates, cache)


def _backward(buf, n, m, saved, grad):
    """Reverse the causal scan, accumulating shared matrix gradients in bulk."""
    all_h, kv, y, words, gates, cache = saved
    keys, vals = kv.reshape(m+n, 2, 4, 8).transpose(1, 0, 2, 3)
    x, _, initial, gain, wi, wh, _, _, proj, _, wo, _ = _views(buf, n, m)
    result = np.zeros_like(buf)
    dx, dpast, dh0, dg, dwi, dwh, dbi, dbh, dw, db, dwo, dbo = _views(result, n, m)
    dh = np.zeros_like(all_h)
    dh[m:] = grad[1]
    dkv = np.zeros_like(kv)
    dk, dv = dkv.reshape(m+n, 2, 4, 8).transpose(1, 0, 2, 3)
    di = np.empty((n, 96), dtype=x.dtype)
    dr = np.empty_like(di)
    dq, dout, reads = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    for i in reversed(range(n)):
        t = m + i
        prev = all_h[t-1] if i else initial
        state_grad = dh[t] + dkv[t] @ proj[32:]
        reset, update, candidate, recurrent = gates[i]
        dnew = state_grad * (1 - update) * (1 - candidate * candidate)
        di[i, :32] = dnew * recurrent * reset * (1 - reset)
        di[i, 32:64] = state_grad * (prev - candidate) * update * (1 - update)
        di[i, 64:] = dnew
        dr[i, :64] = di[i, :64]
        dr[i, 64:] = dnew * reset
        previous_grad = state_grad * update + dr[i] @ wh
        if i:
            dh[t-1] += previous_grad
        else:
            dh0[:] = previous_grad
        upstream = grad[0, i] + di[i] @ wi
        if not t:
            dx[i] = upstream
            continue
        a, recall, q, p, read = cache[i]
        dout[i], reads[i] = upstream, read
        dc = (upstream @ wo).reshape(4, 8)
        ds = np.einsum("thd,hd->th", vals[:t], dc)
        ds = p * (ds - (ds * p).sum(axis=0)) * (8 ** -0.5)
        dq[i] = np.einsum("th,thd->hd", ds, keys[:t]).reshape(32)
        dk[:t] += ds[:, :, None] * q
        dv[:t] += p[:, :, None] * dc
        dy = upstream + dq[i] @ proj[:32]
        dg[0] += dy @ recall
        drecall = gain * dy
        da = all_h[:t] @ drecall
        da = a * (da - da @ a) * (32 ** -0.5)
        dx[i] = dy + da @ all_h[:t]
        dh[:t] += a[:, None] * drecall + da[:, None] * x[i]
    dpast[:] = dh[:m] + dkv[:m] @ proj[32:]
    dwi[:] = di.T @ words
    dwh[:] = dr.T @ np.vstack((initial, all_h[m:-1]))
    dbi[:], dbh[:] = di.sum(0), dr.sum(0)
    first = 0 if m else 1
    dw[:32] = dq[first:].T @ y[first:]
    dw[32:] = dkv.T @ all_h
    db[:32], db[32:] = dq.sum(0), dkv.sum(0)
    dwo[:], dbo[:] = dout.T @ reads, dout.sum(0)
    return result


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, n, m):
        ctx.save_for_backward(packed)
        ctx.shape = n, m
        with np.errstate(over="ignore"):
            out, ctx.intermediates = _forward(packed.detach().numpy(), n, m)
        return torch.from_numpy(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (packed,) = ctx.saved_tensors
        n, m = ctx.shape
        out = _backward(packed.detach().numpy(), n, m, ctx.intermediates, grad.numpy())
        return torch.from_numpy(out), None, None


def scan(model, inputs, past, initial):
    """Return the attention-adjusted inputs and all first-layer hidden states."""
    cell = model.blocks[0].sequence
    attn = model.reasoner.context
    parts = (inputs, past, initial, model.history_gain,
             cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh,
             attn.in_proj_weight, attn.in_proj_bias,
             attn.out_proj.weight, attn.out_proj.bias)
    packed = torch.cat([p.reshape(-1) for p in parts])
    result = _Scan.apply(packed.cpu(), len(inputs), len(past))
    return result.to(inputs.device).unbind(0)
