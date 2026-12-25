"""torch.compile(backend="lggpu") -- FX graph fusion backend for LG200 (G9).

Fuses the three primitive chains that dominate non-GEMV eager overhead on
LG200 decode (34 ms/token in Qwen2.5-1.5B, ~644 cpu_fallback round-trips):

  1. RMSNorm: w * (x * rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
              -> torch.ops.lggpu.rms_norm(x, w, eps)
  2. SwiGLU:  (gate * sigmoid(gate)) * up  |  F.silu(gate) * up
              -> torch.ops.lggpu.swiglu(gate, up)
  3. RoPE:    q * cos + cat([-q[..., half:], q[..., :half]], dim=-1) * sin
              -> torch.ops.lggpu.rope(q, cos, sin)

Each fused op runs in one C++ pass directly over UMA host pointers (no new GPU
kernel images, no cpu_fallback boxing or intermediate BO churn).

Diagnostics:
    LGGPU_TORCH_COMPILE_TRACE=1   prints fusion counts per compiled graph.
"""

import math
import operator
import os
import torch
import torch.fx as fx


def _is_mul(n: fx.Node) -> bool:
    return (
        (n.op == "call_function" and n.target in (operator.mul, torch.mul))
        or (n.op == "call_method" and n.target == "mul")
    )


def _is_add(n: fx.Node) -> bool:
    return (
        (n.op == "call_function" and n.target in (operator.add, torch.add))
        or (n.op == "call_method" and n.target == "add")
    )


def _is_pow2(n: fx.Node):
    """Return input Node `x` if `n` computes x^2, else None."""
    if n.op == "call_method" and n.target == "pow" and len(n.args) == 2:
        if n.args[1] == 2 or n.args[1] == 2.0:
            return n.args[0]
    if n.op == "call_function" and n.target in (torch.pow, operator.pow) and len(n.args) == 2:
        if n.args[1] == 2 or n.args[1] == 2.0:
            return n.args[0]
    if _is_mul(n) and len(n.args) == 2 and n.args[0] is n.args[1]:
        return n.args[0]
    return None


def _is_lastdim_mean_keepdim(n: fx.Node):
    """Return input Node if `n` is `.mean(-1, keepdim=True)`."""
    is_mean = (
        (n.op == "call_method" and n.target == "mean")
        or (n.op == "call_function" and n.target == torch.mean)
    )
    if not is_mean or not n.args:
        return None
    dim = n.kwargs.get("dim", n.args[1] if len(n.args) > 1 else None)
    keepdim = n.kwargs.get("keepdim", n.args[2] if len(n.args) > 2 else False)
    if (dim == -1 or dim == (-1,)) and bool(keepdim):
        return n.args[0]
    return None


def _is_rsqrt(n: fx.Node):
    if (
        (n.op == "call_function" and n.target == torch.rsqrt)
        or (n.op == "call_method" and n.target == "rsqrt")
    ) and len(n.args) == 1:
        return n.args[0]
    return None


def _is_sigmoid(n: fx.Node):
    if (
        (n.op == "call_function" and n.target in (torch.sigmoid, torch.nn.functional.sigmoid))
        or (n.op == "call_method" and n.target == "sigmoid")
    ) and len(n.args) == 1:
        return n.args[0]
    return None


def _unwrap_to_fp32(n: fx.Node) -> fx.Node:
    """Unwrap a `.float()` / `.to(torch.float32)` cast common in HF RMSNorm.

    Only an unambiguous fp32 cast is unwrapped: `.to(device)`, `.to(other)`
    (adopts the other tensor's dtype/device) and `.to(torch.float16)` all change
    the values or the placement, and fusing through them silently changed the
    numbers.
    """
    if n.op != "call_method" or n.target not in ("to", "float"):
        return n
    if n.target == "float":
        return n.args[0] if n.args else n
    kwargs = n.kwargs or {}
    if kwargs.get("device") is not None or kwargs.get("copy") is True:
        return n
    # FX keeps the receiver in args[0]: `x.to(torch.float32)` is
    # args == (x, torch.float32), so the dtype sits in args[1].  Reading args[0]
    # and requiring len(args) <= 1 meant the most common HF cast never matched.
    # A positional args[1] may also be a device or another tensor
    # (`to(device)`, `to(other)`), so only a literal torch.float32 there counts;
    # a keyword dtype must not be accompanied by a positional argument at all
    # (`to(device, dtype=...)`).
    if "dtype" in kwargs:
        if len(n.args) != 1 or kwargs["dtype"] is not torch.float32:
            return n
    elif not (len(n.args) == 2 and n.args[1] is torch.float32):
        return n
    return n.args[0]


def _is_silu(n: fx.Node, gm: fx.GraphModule | None = None):
    if (
        n.op == "call_function"
        and n.target in (torch.nn.functional.silu, torch.ops.aten.silu.default)
        and len(n.args) >= 1
    ):
        return n.args[0]
    if n.op == "call_module" and gm is not None and len(n.args) >= 1:
        sub = gm.get_submodule(str(n.target))
        if isinstance(sub, torch.nn.SiLU):
            return n.args[0]
    return None


def _is_neg(n: fx.Node):
    if (
        (n.op == "call_function" and n.target in (operator.neg, torch.neg))
        or (n.op == "call_method" and n.target == "neg")
    ) and len(n.args) == 1:
        return n.args[0]
    return None


def _extract_last_slice(n: fx.Node):
    """If `n` is `q[..., slice(a, b, None)]`, return (q, a, b), else None."""
    if n.op != "call_function" or n.target is not operator.getitem or len(n.args) != 2:
        return None
    q, idx = n.args
    if not isinstance(q, fx.Node) or not isinstance(idx, tuple) or len(idx) < 2:
        return None
    # Match (Ellipsis, slice(...)).  Without the Ellipsis the last entry is not
    # guaranteed to be the last dimension: `q[:, :, a:b]` on a 4-D q slices dim
    # 2, and treating that as dim -1 made the RoPE split read the wrong axis.
    if not any(elem is Ellipsis for elem in idx[:-1]):
        return None
    last = idx[-1]
    if not isinstance(last, slice) or last.step not in (None, 1):
        return None
    for elem in idx[:-1]:
        if elem is Ellipsis:
            continue
        if isinstance(elem, slice) and elem.start is None and elem.stop is None and elem.step is None:
            continue
        return None
    return q, last.start, last.stop


def _match_rotate_half(n: fx.Node):
    """If `n` is `cat([-q[..., half:], q[..., :half]], dim=-1)`, return `q`."""
    if n.op != "call_function" or n.target is not torch.cat or not n.args:
        return None
    dim = n.kwargs.get("dim", n.args[1] if len(n.args) > 1 else 0)
    if dim != -1:
        return None
    seq = n.args[0]
    if not isinstance(seq, (list, tuple)) or len(seq) != 2:
        return None
    a, b = seq
    if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
        return None
    neg_in = _is_neg(a)
    if not isinstance(neg_in, fx.Node):
        return None
    s1 = _extract_last_slice(neg_in)
    s2 = _extract_last_slice(b)
    if s1 is None or s2 is None:
        return None
    q1, start1, stop1 = s1
    q2, start2, stop2 = s2
    if q1 is not q2:
        return None
    if start1 is not None and stop1 is None and start2 is None and stop2 == start1:
        return q1
    return None


def _is_scalar_float(x) -> bool:
    if isinstance(x, (int, float)):
        return True
    if isinstance(x, fx.Node) and x.op == "call_method" and x.target == "item":
        return True
    return False


def _is_div(n: fx.Node) -> bool:
    return (
        (n.op == "call_function" and n.target in (operator.truediv, torch.div))
        or (n.op == "call_method" and n.target == "div")
    )


def _match_rmsnorm(node: fx.Node):
    """Match w * (x * rsqrt(mean(x^2) + eps)) or HF Qwen2/Llama .to(float32) variant."""
    if not _is_mul(node) or len(node.args) != 2:
        return None
    a, b = node.args
    for w_cand, inner_raw in ((a, b), (b, a)):
        if not (isinstance(w_cand, fx.Node) and isinstance(inner_raw, fx.Node)):
            continue
        inner = _unwrap_to_fp32(inner_raw)
        if not _is_mul(inner) or len(inner.args) != 2:
            continue
        ia, ib = inner.args
        for x_cand, rsq_cand in ((ia, ib), (ib, ia)):
            if not (isinstance(x_cand, fx.Node) and isinstance(rsq_cand, fx.Node)):
                continue
            add_node = _is_rsqrt(rsq_cand)
            if not isinstance(add_node, fx.Node) or not _is_add(add_node) or len(add_node.args) != 2:
                continue
            aa, ab = add_node.args
            for mean_cand, eps_cand in ((aa, ab), (ab, aa)):
                if not isinstance(mean_cand, fx.Node) or not _is_scalar_float(eps_cand):
                    continue
                pow_cand = _is_lastdim_mean_keepdim(mean_cand)
                if not isinstance(pow_cand, fx.Node):
                    continue
                x2 = _is_pow2(pow_cand)
                if x2 is x_cand:
                    eps_arg = float(eps_cand) if isinstance(eps_cand, (int, float)) else eps_cand
                    return (_unwrap_to_fp32(x_cand), w_cand, eps_arg)
    return None


def _match_swiglu(node: fx.Node, gm: fx.GraphModule | None = None):
    """Match (gate * sigmoid(gate)) * up or F.silu(gate) * up / nn.SiLU(gate) * up."""
    if not _is_mul(node) or len(node.args) != 2:
        return None
    a, b = node.args
    for silu_cand, up_cand in ((a, b), (b, a)):
        if not (isinstance(silu_cand, fx.Node) and isinstance(up_cand, fx.Node)):
            continue
        gate = _is_silu(silu_cand, gm)
        if isinstance(gate, fx.Node):
            return (gate, up_cand)
        if _is_mul(silu_cand) and len(silu_cand.args) == 2:
            sa, sb = silu_cand.args
            for g_cand, sig_cand in ((sa, sb), (sb, sa)):
                if isinstance(g_cand, fx.Node) and isinstance(sig_cand, fx.Node):
                    if _is_sigmoid(sig_cand) is g_cand:
                        return (g_cand, up_cand)
    return None


def _match_rope(node: fx.Node):
    """Match (q * cos) + (rotate_half(q) * sin) in any operand order."""
    if not _is_add(node) or len(node.args) != 2:
        return None
    a, b = node.args
    if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
        return None
    if not (_is_mul(a) and _is_mul(b) and len(a.args) == 2 and len(b.args) == 2):
        return None
    for term_rot, term_q in ((a, b), (b, a)):
        ra, rb = term_rot.args
        for rot_cand, sin_cand in ((ra, rb), (rb, ra)):
            if not (isinstance(rot_cand, fx.Node) and isinstance(sin_cand, fx.Node)):
                continue
            q = _match_rotate_half(rot_cand)
            if q is None:
                continue
            qa, qb = term_q.args
            if qa is q and isinstance(qb, fx.Node):
                return (q, qb, sin_cand)
            if qb is q and isinstance(qa, fx.Node):
                return (q, qa, sin_cand)
    return None


def _unwrap_repeat_kv(n: fx.Node) -> fx.Node:
    """If `n` is HF repeat_kv (`x[:, :, None, :, :].expand(...).reshape(...)`), return `x`, else `n`."""
    if n.op == "call_method" and n.target == "reshape" and n.args:
        exp = n.args[0]
        if isinstance(exp, fx.Node) and exp.op == "call_method" and exp.target == "expand" and exp.args:
            gi = exp.args[0]
            if (
                isinstance(gi, fx.Node)
                and gi.op == "call_function"
                and gi.target is operator.getitem
                and len(gi.args) == 2
                and isinstance(gi.args[0], fx.Node)
                and isinstance(gi.args[1], tuple)
                and len(gi.args[1]) == 5
                and gi.args[1][2] is None
            ):
                return gi.args[0]
    return n


def _is_matmul(n: fx.Node) -> bool:
    return (
        (n.op == "call_function" and n.target in (torch.matmul, operator.matmul))
        or (n.op == "call_method" and n.target == "matmul")
    )


def _match_layernorm(node: fx.Node, gm: fx.GraphModule):
    """Match F.layer_norm / torch.layer_norm / nn.LayerNorm over the last dimension."""
    if node.op == "call_function" and node.target in (
        torch.nn.functional.layer_norm,
        torch.layer_norm,
        torch.ops.aten.layer_norm.default,
    ):
        if len(node.args) < 2 or not isinstance(node.args[0], fx.Node):
            return None
        x = node.args[0]
        norm_shape = node.args[1]
        if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
            return None
        weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
        bias = node.kwargs.get("bias", node.args[3] if len(node.args) > 3 else None)
        eps = node.kwargs.get("eps", node.args[4] if len(node.args) > 4 else 1e-5)
        if not _is_scalar_float(eps):
            return None
        eps_arg = float(eps) if isinstance(eps, (int, float)) else eps
        return (x, weight, bias, eps_arg, False)
    if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
        sub = gm.get_submodule(str(node.target))
        if isinstance(sub, torch.nn.LayerNorm) and len(sub.normalized_shape) == 1:
            w_path = f"{node.target}.weight" if sub.weight is not None else None
            b_path = f"{node.target}.bias" if sub.bias is not None else None
            return (node.args[0], w_path, b_path, float(sub.eps), True)
    return None


def _match_gelu(node: fx.Node, gm: fx.GraphModule):
    """Match F.gelu / nn.GELU / HF NewGELUActivation (0.5 * x * (1 + tanh(c * (x + 0.044715 * x^3))))."""
    if node.op == "call_function" and node.target in (
        torch.nn.functional.gelu,
        torch.ops.aten.gelu.default,
    ):
        if not node.args or not isinstance(node.args[0], fx.Node):
            return None
        approx = node.kwargs.get("approximate", node.args[1] if len(node.args) > 1 else "none")
        return (node.args[0], approx == "tanh")
    if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
        sub = gm.get_submodule(str(node.target))
        if isinstance(sub, torch.nn.GELU):
            return (node.args[0], getattr(sub, "approximate", "none") == "tanh")
        cname = type(sub).__name__
        if cname in ("NewGELUActivation", "GELUTanh", "FastGELUActivation"):
            return (node.args[0], True)
        if cname == "GELUActivation":
            return (node.args[0], False)
    # Match traced HF NewGELUActivation: (0.5 * x) * (1.0 + tanh(c * (x + 0.044715 * pow(x, 3.0))))
    if _is_mul(node) and len(node.args) == 2:
        a, b = node.args
        for half_x, one_plus in ((a, b), (b, a)):
            if not (isinstance(half_x, fx.Node) and isinstance(one_plus, fx.Node)):
                continue
            if not (_is_mul(half_x) and len(half_x.args) == 2 and _is_add(one_plus) and len(one_plus.args) == 2):
                continue
            # Check 0.5 * x
            hx_a, hx_b = half_x.args
            x_node = None
            if isinstance(hx_a, fx.Node) and hx_b == 0.5:
                x_node = hx_a
            elif isinstance(hx_b, fx.Node) and hx_a == 0.5:
                x_node = hx_b
            if x_node is None:
                continue
            # Check 1.0 + tanh(...)
            op_a, op_b = one_plus.args
            tanh_node = None
            if isinstance(op_a, fx.Node) and op_b in (1, 1.0):
                tanh_node = op_a
            elif isinstance(op_b, fx.Node) and op_a in (1, 1.0):
                tanh_node = op_b
            if tanh_node is None:
                continue
            is_tanh = (
                (tanh_node.op == "call_function" and tanh_node.target is torch.tanh)
                or (tanh_node.op == "call_method" and tanh_node.target == "tanh")
            )
            if not is_tanh or len(tanh_node.args) != 1 or not isinstance(tanh_node.args[0], fx.Node):
                continue
            scaled = tanh_node.args[0]
            if not _is_mul(scaled) or len(scaled.args) != 2:
                continue
            sa, sb = scaled.args
            def _is_sqrt2pi(v):
                if isinstance(v, float) and abs(v - 0.7978845608) < 1e-4:
                    return True
                # Under dynamic=True, Dynamo lifts math.sqrt(2.0 / math.pi) into
                # sqrt(truediv(2.0, 3.141592653589793)).  The callee and the
                # denominator used to go unchecked, so any sqrt(2.0 / k)
                # matched this GELU constant.
                if (
                    isinstance(v, fx.Node)
                    and v.op == "call_function"
                    and v.target is math.sqrt
                    and len(v.args) == 1
                ):
                    arg0 = v.args[0]
                    if (
                        isinstance(arg0, fx.Node)
                        and _is_div(arg0)
                        and len(arg0.args) == 2
                        and arg0.args[0] in (2, 2.0)
                        and isinstance(arg0.args[1], float)
                        and abs(arg0.args[1] - math.pi) < 1e-6
                    ):
                        return True
                return False
            inner_add = None
            if isinstance(sa, fx.Node) and _is_sqrt2pi(sb):
                inner_add = sa
            elif isinstance(sb, fx.Node) and _is_sqrt2pi(sa):
                inner_add = sb
            if inner_add is None or not _is_add(inner_add) or len(inner_add.args) != 2:
                continue
            ia, ib = inner_add.args
            cubic = ib if ia is x_node else (ia if ib is x_node else None)
            if not isinstance(cubic, fx.Node) or not _is_mul(cubic) or len(cubic.args) != 2:
                continue
            ca, cb = cubic.args
            pow_node = None
            if isinstance(ca, fx.Node) and isinstance(cb, float) and abs(cb - 0.044715) < 1e-6:
                pow_node = ca
            elif isinstance(cb, fx.Node) and isinstance(ca, float) and abs(ca - 0.044715) < 1e-6:
                pow_node = cb
            if pow_node is None:
                continue
            is_pow3 = (
                (pow_node.op == "call_function" and pow_node.target in (torch.pow, operator.pow))
                or (pow_node.op == "call_method" and pow_node.target == "pow")
            )
            if is_pow3 and len(pow_node.args) == 2 and pow_node.args[0] is x_node and pow_node.args[1] in (3, 3.0):
                return (x_node, True)
    return None


def _extract_full_scalar(n: fx.Node):
    """If `n` is `torch.full([], val, ...)` return `val`, else None."""
    if n.op == "call_function" and n.target is torch.full and len(n.args) >= 2:
        shape = n.args[0]
        if isinstance(shape, (list, tuple)) and len(shape) == 0:
            return n.args[1]
    return None


def _match_eager_gqa_attention(node: fx.Node, gm: fx.GraphModule | None = None):
    """Match HF eager attention (Qwen2/Llama/Mistral/GPT-2/BERT/ViT)."""
    if not _is_matmul(node) or len(node.args) != 2:
        return None
    w_node, vs_node = node.args
    if not (isinstance(w_node, fx.Node) and isinstance(vs_node, fx.Node)):
        return None
    # If attention weights / probabilities escape (e.g. BertLayer returns
    # `(hidden_states, attention_probs)` even when `output_attentions=False`),
    # replacing only the final `probs @ V` cannot DCE Q@K^T + div + softmax and
    # would run the entire attention computation twice.
    if len(w_node.users) != 1:
        return None
    # Unwrap optional no-op dropout (F.dropout(..., p=0.0, training=False) or nn.Dropout in eval)
    sm = w_node
    if sm.op == "call_function" and sm.target is torch.nn.functional.dropout and sm.args:
        p = sm.kwargs.get("p", sm.args[1] if len(sm.args) > 1 else 0.5)
        training = sm.kwargs.get("training", sm.args[2] if len(sm.args) > 2 else True)
        if (p == 0 or p == 0.0 or not training) and isinstance(sm.args[0], fx.Node):
            sm = sm.args[0]
        else:
            return None
    elif sm.op == "call_module" and gm is not None and len(sm.args) == 1 and isinstance(sm.args[0], fx.Node):
        sub = gm.get_submodule(str(sm.target))
        if isinstance(sub, torch.nn.Dropout) and (not sub.training or sub.p == 0.0):
            sm = sm.args[0]
    if sm is not w_node and len(sm.users) != 1:
        return None
    # Unwrap optional `.to(dtype)` or `.type(dtype)` after softmax
    if sm.op == "call_method" and sm.target in ("to", "type") and sm.args and isinstance(sm.args[0], fx.Node):
        sm = sm.args[0]
        if len(sm.users) != 1:
            return None
    is_sm = (
        (sm.op == "call_function" and sm.target in (torch.nn.functional.softmax, torch.softmax))
        or (sm.op == "call_method" and sm.target == "softmax")
    )
    if not is_sm or not sm.args or not isinstance(sm.args[0], fx.Node):
        return None
    dim = sm.kwargs.get("dim", sm.args[1] if len(sm.args) > 1 else None)
    if dim != -1:
        return None
    scores = sm.args[0]

    # Build candidate (scaled_node, add_mask_node, bool_mask_node) tuples:
    # Supports direct, additive mask, boolean where-mask, AND GPT-2's where-mask + additive mask!
    step1 = [(scores, None)]
    if _is_add(scores) and len(scores.args) == 2:
        aa, ab = scores.args
        if isinstance(aa, fx.Node) and isinstance(ab, fx.Node):
            step1 = [(aa, ab), (ab, aa)]

    cands = []
    for s1, add_m in step1:
        if s1.op == "call_function" and s1.target is torch.where and len(s1.args) == 3:
            cond, x_true, _ = s1.args
            if isinstance(cond, fx.Node) and isinstance(x_true, fx.Node):
                cands.append((_unwrap_to_fp32(x_true), add_m, cond))
        cands.append((s1, add_m, None))

    for scaled, m_add, m_bool in cands:
        scale = 1.0
        inv_denom_node = None
        mm1 = scaled
        if _is_mul(scaled) and len(scaled.args) == 2:
            sa, sb = scaled.args
            if isinstance(sa, fx.Node) and _is_scalar_float(sb):
                mm1 = sa
                scale = float(sb) if isinstance(sb, (int, float)) else sb
            elif isinstance(sb, fx.Node) and _is_scalar_float(sa):
                mm1 = sb
                scale = float(sa) if isinstance(sa, (int, float)) else sa
        elif _is_div(scaled) and len(scaled.args) == 2:
            sa, sb = scaled.args
            if isinstance(sa, fx.Node):
                if isinstance(sb, (int, float)) and sb != 0:
                    mm1 = sa
                    scale = 1.0 / float(sb)
                elif _is_scalar_float(sb):
                    mm1 = sa
                    inv_denom_node = sb
                elif isinstance(sb, fx.Node):
                    fval = _extract_full_scalar(sb)
                    if isinstance(fval, (int, float)) and fval != 0:
                        mm1 = sa
                        scale = 1.0 / float(fval)
                    elif fval is not None:
                        # GPT-2 scales by a `torch.full([], value.size(-1) ** 0.5)`
                        # node: leave it to the kernel's 1/sqrt(D) default.  The
                        # old 0.0 sentinel meant "default", but an explicit 0.0
                        # is a real scale now and zeroed every score.
                        mm1 = sa
                        scale = None
        if not _is_matmul(mm1) or len(mm1.args) != 2:
            continue
        q_node, kt_node = mm1.args
        if not (isinstance(q_node, fx.Node) and isinstance(kt_node, fx.Node)):
            continue
        is_tr = (
            (kt_node.op == "call_method" and kt_node.target == "transpose")
            or (kt_node.op == "call_function" and kt_node.target is torch.transpose)
        )
        if not is_tr or len(kt_node.args) < 3 or not isinstance(kt_node.args[0], fx.Node):
            continue
        d0, d1 = kt_node.args[1], kt_node.args[2]
        if not ({d0, d1} == {2, 3} or {d0, d1} == {-1, -2}):
            continue
        k_raw = _unwrap_repeat_kv(kt_node.args[0])
        v_raw = _unwrap_repeat_kv(vs_node)
        return (q_node, k_raw, v_raw, scale, inv_denom_node, m_add, m_bool, False)
    return None


def _match_sdpa(node: fx.Node):
    """Match F.scaled_dot_product_attention(q, k, v, ...) including causal and masked prefill."""
    if node.op != "call_function" or node.target is not torch.nn.functional.scaled_dot_product_attention:
        return None
    if len(node.args) < 3:
        return None
    q_node, k_node, v_node = node.args[0], node.args[1], node.args[2]
    if not (isinstance(q_node, fx.Node) and isinstance(k_node, fx.Node) and isinstance(v_node, fx.Node)):
        return None
    attn_mask = node.kwargs.get("attn_mask", node.args[3] if len(node.args) > 3 else None)
    dropout_p = node.kwargs.get("dropout_p", node.args[4] if len(node.args) > 4 else 0.0)
    is_causal = node.kwargs.get("is_causal", node.args[5] if len(node.args) > 5 else False)
    if dropout_p != 0.0:
        return None
    if not isinstance(is_causal, bool):
        return None
    scale = node.kwargs.get("scale", None)
    # Only None or a literal number can be forwarded to the fused op: a symbolic
    # scale would not convert to the schema's `float?`.
    if scale is not None and not isinstance(scale, (int, float)):
        return None
    # None means "kernel default 1/sqrt(D)"; 0.0 is a real scale now, so the old
    # 0.0 sentinel silently zeroed every score of an un-scaled sdpa.
    scale_f = float(scale) if scale is not None else None
    k_raw = _unwrap_repeat_kv(k_node)
    v_raw = _unwrap_repeat_kv(v_node)
    return (q_node, k_raw, v_raw, scale_f, None, attn_mask, None, is_causal)


class _FusedHorizontalProj(torch.nn.Module):
    """Horizontally fused sibling quantized projections sharing the same 2-D input.

    Concatenates (weight, scale, optional bias) along dim=0 once on first execution
    and dispatches a single wider GEMV / MMA GEMM (e.g. q/k/v -> qkv, gate/up -> gate_up),
    cutting KCD dispatches per layer from 7 -> 4 and lifting narrow K/V projections onto
    the GPU without modifying user or HuggingFace model code.
    """

    def __init__(self, kind: str, n_proj: int, has_bias: bool, group_size: int = 128):
        super().__init__()
        self.kind = kind
        self.n_proj = int(n_proj)
        self.has_bias = bool(has_bias)
        self.group_size = int(group_size)
        self._cache = None

    def forward(self, x2d: torch.Tensor, *args: torch.Tensor):
        n = self.n_proj
        ws = args[:n]
        ss = args[n : 2 * n]
        bs = args[2 * n : 3 * n] if self.has_bias else None
        # Horizontal fusion shines on decode (m == 1): cuts KCD dispatches 7->4, lifts
        # narrow K/V projections onto GPU, and torch.split(dim=1) yields contiguous views
        # with zero copy. For prefill (m > 1), dim=1 split creates strided views that force
        # costly GTT .contiguous() copies downstream, so dispatch each projection directly.
        if x2d.shape[0] > 1:
            outs = []
            for i in range(n):
                if self.kind == "int8":
                    if bs is not None:
                        o = torch.ops.lggpu.weight_int8pack_mm_bias(x2d, ws[i], ss[i], bs[i])
                    else:
                        o = torch._weight_int8pack_mm(x2d, ws[i], ss[i])
                else:
                    if bs is not None:
                        o = torch.ops.lggpu.weight_int4pack_mm_bias(x2d, ws[i], ss[i], bs[i], self.group_size)
                    else:
                        o = torch.ops.lggpu.weight_int4pack_mm(x2d, ws[i], ss[i], self.group_size)
                outs.append(o)
            return tuple(outs)
        key = (
            tuple((t.data_ptr(), t.device, t._version) for t in ws)
            + tuple((t.data_ptr(), t.device, t._version) for t in ss)
            + (tuple((t.data_ptr(), t.device, t._version) for t in bs) if bs is not None else ())
        )
        c = self._cache
        if c is None or c[0] != key:
            w_cat = torch.cat(ws, dim=0).contiguous()
            s_cat = torch.cat(ss, dim=0).contiguous()
            b_cat = torch.cat(bs, dim=0).contiguous() if bs is not None else None
            splits = tuple(int(w.shape[0]) for w in ws)
            self._cache = (key, w_cat, s_cat, b_cat, splits)
        else:
            _, w_cat, s_cat, b_cat, splits = c
        if self.kind == "int8":
            if b_cat is not None:
                out = torch.ops.lggpu.weight_int8pack_mm_bias(x2d, w_cat, s_cat, b_cat)
            else:
                out = torch._weight_int8pack_mm(x2d, w_cat, s_cat)
        else:
            if b_cat is not None:
                out = torch.ops.lggpu.weight_int4pack_mm_bias(x2d, w_cat, s_cat, b_cat, self.group_size)
            else:
                out = torch.ops.lggpu.weight_int4pack_mm(x2d, w_cat, s_cat, self.group_size)
        return torch.split(out, splits, dim=1)


def _unwrap_2d_input(node: fx.Node):
    """Unwrap `.contiguous()` and `.reshape(-1, k)` / `.view(-1, k)` -> (root_node, k_spec)."""
    cur = node
    k_spec = None
    for _ in range(4):
        if cur.op == "call_method" and cur.target == "contiguous" and cur.args and isinstance(cur.args[0], fx.Node):
            cur = cur.args[0]
            continue
        if cur.op == "call_method" and cur.target in ("reshape", "view") and len(cur.args) >= 2:
            src = cur.args[0]
            shape = cur.args[1] if (len(cur.args) == 2 and isinstance(cur.args[1], (tuple, list))) else cur.args[1:]
            if isinstance(src, fx.Node) and len(shape) == 2 and shape[0] == -1 and isinstance(shape[1], int):
                k_spec = shape[1]
                cur = src
                continue
        break
    return (cur, k_spec)


def _is_const_weight_node(n: fx.Node) -> bool:
    return isinstance(n, fx.Node) and n.op in ("placeholder", "get_attr")


def _fuse_horizontal_projections(gm: fx.GraphModule) -> int:
    """Fuse sibling `_weight_int8pack_mm` / `weight_int4pack_mm` sharing the same input."""
    if os.environ.get("LGGPU_TORCH_FUSE_PROJ", "1") == "0":
        return 0
    graph = gm.graph
    node_order = {n: idx for idx, n in enumerate(graph.nodes)}
    groups: dict[tuple, list[tuple]] = {}

    w4_targets = (torch.ops.lggpu.weight_int4pack_mm, torch.ops.lggpu.weight_int4pack_mm.default)
    w4_bias_targets = (
        torch.ops.lggpu.weight_int4pack_mm_bias,
        torch.ops.lggpu.weight_int4pack_mm_bias.default,
    )
    w8_targets = (torch._weight_int8pack_mm, torch.ops.aten._weight_int8pack_mm.default)
    w8_bias_targets = (
        torch.ops.lggpu.weight_int8pack_mm_bias,
        torch.ops.lggpu.weight_int8pack_mm_bias.default,
    )

    for node in list(graph.nodes):
        if node.op != "call_function" or len(node.users) == 0:
            continue
        kind = None
        group_size = 0
        bias_add_node = None
        bias_node = None
        if node.target in w8_targets and len(node.args) == 3:
            kind = "int8"
            x_node, w_node, s_node = node.args
        elif node.target in w8_bias_targets and len(node.args) >= 3:
            kind = "int8"
            x_node, w_node, s_node = node.args[0], node.args[1], node.args[2]
            b_arg = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias", None)
            if _is_const_weight_node(b_arg):
                bias_add_node = node
                bias_node = b_arg
            elif b_arg is not None:
                continue
        elif node.target in w4_targets and len(node.args) >= 3:
            kind = "int4"
            x_node, w_node, s_node = node.args[0], node.args[1], node.args[2]
            gs = node.args[3] if len(node.args) > 3 else node.kwargs.get("group_size", 128)
            if not isinstance(gs, int):
                continue
            group_size = gs
        elif node.target in w4_bias_targets and len(node.args) >= 3:
            kind = "int4"
            x_node, w_node, s_node = node.args[0], node.args[1], node.args[2]
            b_arg = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias", None)
            gs = node.args[4] if len(node.args) > 4 else node.kwargs.get("group_size", 128)
            if not isinstance(gs, int):
                continue
            group_size = gs
            if _is_const_weight_node(b_arg):
                bias_add_node = node
                bias_node = b_arg
            elif b_arg is not None:
                continue
        else:
            continue

        if not (isinstance(x_node, fx.Node) and _is_const_weight_node(w_node) and _is_const_weight_node(s_node)):
            continue

        x_root, k_spec = _unwrap_2d_input(x_node)
        has_inline_bias = bias_add_node is node
        key = (kind, x_root, k_spec, group_size, has_inline_bias)

        # Optional single-user bias add: `out + bias` where bias is a graph placeholder/attr.
        if bias_add_node is None and len(node.users) == 1:
            u = next(iter(node.users))
            if _is_add(u) and len(u.args) == 2:
                a, b = u.args
                other = b if a is node else (a if b is node else None)
                if _is_const_weight_node(other):
                    bias_add_node = u
                    bias_node = other

        groups.setdefault(key, []).append((node, x_node, w_node, s_node, bias_add_node, bias_node))

    fused_groups = 0
    for (kind, _x_root, _k_spec, group_size, _inline_bias), items in groups.items():
        if len(items) < 2:
            continue
        anchor_node = items[0][0]
        anchor_x2d = items[0][1]
        fuse_bias = all(
            ba is not None and bn is not None for _, _, _, _, ba, bn in items
        )
        ws = [w for _, _, w, _, _, _ in items]
        ss = [s for _, _, _, s, _, _ in items]
        bs = [bn for _, _, _, _, _, bn in items] if fuse_bias else []
        deps = [anchor_x2d, *ws, *ss, *bs]
        # `fused_call` uses only `(anchor_x2d, *ws, *ss, *bs)` and must appear
        # before any user of any replaced projection (e.g. `silu(gate_proj(x))`
        # before `up_proj`'s own `reshape(x)`).  Relocate any trailing `get_attr`
        # weights before `anchor_node` and insert `fused_call` right before
        # `anchor_node` so topological order holds for interleaved MLP/QKV graphs.
        anchor_pos = node_order[anchor_node]
        moved = False
        bad_order = False
        for dep in deps:
            if node_order[dep] >= anchor_pos:
                if dep.op == "get_attr":
                    anchor_node.prepend(dep)
                    moved = True
                else:
                    bad_order = True
                    break
        if bad_order:
            continue

        mod_name = f"_lggpu_hproj_{fused_groups}"
        while hasattr(gm, mod_name):
            fused_groups += 1
            mod_name = f"_lggpu_hproj_{fused_groups}"
        gm.add_module(mod_name, _FusedHorizontalProj(kind, len(items), fuse_bias, group_size))

        with graph.inserting_before(anchor_node):
            fused_call = graph.call_module(mod_name, args=(anchor_x2d, *ws, *ss, *bs))
        with graph.inserting_after(fused_call):
            for i, (mm_node, _, _, _, bias_add_node, _) in enumerate(items):
                part = graph.call_function(operator.getitem, args=(fused_call, i))
                target_replace = bias_add_node if fuse_bias else mm_node
                target_replace.replace_all_uses_with(part)
        if moved:
            node_order = {n: idx for idx, n in enumerate(graph.nodes)}
        fused_groups += 1

    return fused_groups


def fuse_lggpu_graph(gm: fx.GraphModule) -> fx.GraphModule:
    """In-place FX rewrite fusing RMSNorm, LayerNorm, GELU, SwiGLU, RoPE, GQA/MHA, and sibling projections."""
    graph = gm.graph
    n_before = len(list(graph.nodes))
    c_rms = c_ln = c_gelu = c_swiglu = c_rope = c_attn = 0

    for node in list(graph.nodes):
        if node.op not in ("call_function", "call_method", "call_module"):
            continue
        if len(node.users) == 0:
            continue

        m = _match_rmsnorm(node)
        if m is not None:
            x, w, eps = m
            with graph.inserting_after(node):
                fused = graph.call_function(torch.ops.lggpu.rms_norm, args=(x, w, eps))
            node.replace_all_uses_with(fused)
            c_rms += 1
            continue

        m = _match_layernorm(node, gm)
        if m is not None:
            x, w, b, eps, is_mod = m
            with graph.inserting_after(node):
                w_arg = graph.get_attr(w) if (is_mod and w is not None) else w
                b_arg = graph.get_attr(b) if (is_mod and b is not None) else b
                fused = graph.call_function(
                    torch.ops.lggpu.layer_norm, args=(x, w_arg, b_arg, eps)
                )
            node.replace_all_uses_with(fused)
            c_ln += 1
            continue

        m = _match_gelu(node, gm)
        if m is not None:
            x, approx_tanh = m
            with graph.inserting_after(node):
                fused = graph.call_function(
                    torch.ops.lggpu.gelu, args=(x, approx_tanh)
                )
            node.replace_all_uses_with(fused)
            c_gelu += 1
            continue

        m = _match_swiglu(node, gm)
        if m is not None:
            gate, up = m
            with graph.inserting_after(node):
                fused = graph.call_function(torch.ops.lggpu.swiglu, args=(gate, up))
            node.replace_all_uses_with(fused)
            c_swiglu += 1
            continue

        m = _match_rope(node)
        if m is not None:
            q, cos, sin = m
            with graph.inserting_after(node):
                fused = graph.call_function(torch.ops.lggpu.rope, args=(q, cos, sin))
            node.replace_all_uses_with(fused)
            c_rope += 1
            continue

        m = _match_eager_gqa_attention(node, gm)
        if m is None:
            m = _match_sdpa(node)
        if m is not None:
            q, k, v, scale, inv_denom_node, mask_add, mask_bool, is_causal = m
            with graph.inserting_after(node):
                scale_arg = (
                    graph.call_function(operator.truediv, args=(1.0, inv_denom_node))
                    if inv_denom_node is not None
                    else scale
                )
                if mask_add is None and mask_bool is None and not is_causal:
                    fused = graph.call_function(
                        torch.ops.lggpu.gqa_attention, args=(q, k, v, scale_arg)
                    )
                else:
                    fused = graph.call_function(
                        torch.ops.lggpu.gqa_attention,
                        args=(q, k, v, scale_arg, mask_add, mask_bool, is_causal),
                    )
            node.replace_all_uses_with(fused)
            c_attn += 1
            continue

    c_hproj = _fuse_horizontal_projections(gm)

    if c_rms or c_ln or c_gelu or c_swiglu or c_rope or c_attn or c_hproj:
        graph.eliminate_dead_code()
        gm.recompile()

    if os.environ.get("LGGPU_TORCH_COMPILE_TRACE"):
        n_after = len(list(graph.nodes))
        print(
            f"lggpu.compile: fused rms_norm={c_rms} layer_norm={c_ln} gelu={c_gelu} "
            f"swiglu={c_swiglu} rope={c_rope} gqa_attn={c_attn} hproj={c_hproj} "
            f"(nodes {n_before} -> {n_after}, removed {n_before - n_after})",
            flush=True,
        )
    return gm


def _ensure_dynamo_cache_limit() -> None:
    try:
        import torch._dynamo as dynamo

        # Raise per-code-object cache limit so per-layer torch.compile on 28-80L models
        # does not silently fall back to uncompiled eager after layer 7 (default limit=8).
        if dynamo.config.cache_size_limit < 256:
            dynamo.config.cache_size_limit = 256
        if getattr(dynamo.config, "accumulated_cache_size_limit", 0) < 512:
            dynamo.config.accumulated_cache_size_limit = 512
    except Exception:
        pass


def lggpu_backend(gm: fx.GraphModule, example_inputs):
    """TorchDynamo backend registered under name 'lggpu'."""
    del example_inputs
    # torch.ops.lggpu.* has no autograd kernel, so fusing a graph that is
    # being differentiated would silently drop or corrupt gradients.  Under
    # grad the eager graph is correct and simply stays unfused.
    if torch.is_grad_enabled():
        return gm.forward
    _ensure_dynamo_cache_limit()
    return fuse_lggpu_graph(gm).forward


def register_compile_backend() -> bool:
    """Register 'lggpu' with torch._dynamo if available; never fails import."""
    if getattr(torch._C, "_lggpu", None) is None:
        return False
    try:
        import torch._dynamo as dynamo

        _ensure_dynamo_cache_limit()
        if "lggpu" not in dynamo.list_backends(exclude_tags=()):
            dynamo.register_backend(name="lggpu", compiler_fn=lggpu_backend)
        return True
    except Exception:
        return False
