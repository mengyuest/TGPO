import time
import jax
from functools import partial
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import jax.lax as lax
from typing import List, Optional, Callable, Union, Sequence, Tuple, Dict
from jax.tree_util import register_pytree_node_class


MAX_VAL = 1e5
@register_pytree_node_class
class JaxSTLFormula:
    def __init__(self, ts=None, te=None, T=None, children=None, operator=None):
        if ts is not None:
            self.ts = int(ts)
            self.te = int(te)
        else:
            self.ts = ts
            self.te = te
        self.T = T
        self.children = children
        self.operator = operator
        self.format = "symbol"
    
    def compute(self, trace, hard, tau):
        raise NotImplementedError

    def __str__(self):
        ops = self.operator[self.format]
        is_temporal = False
        if self.ts is not None:
            is_temporal = True
            if self.format=="latex":
                ops = "%s_{[%d:%d]}"%(ops, self.ts, self.te)
            else:
                ops = "%s[%d:%d]"%(ops, self.ts, self.te)
        children_all_aps = len(self.children)>0 and all([len(child.children)==0 for child in self.children])
        if children_all_aps:
            if self.format=="latex":
                if is_temporal:
                    if len(self.children)==1:
                        return "%s (%s)"%(ops, self.children[0])
                    elif len(self.children)>=2:
                        # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                        return "%s"%(ops.join(["(%s)"%x for x in self.children]))
                    else:
                        raise NotImplementedError
                else:
                    if len(self.children)==1:
                        return "%s %s"%(ops, self.children[0])
                    elif len(self.children)>=2:
                        # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                        return "%s"%(ops.join([" %s "%x for x in self.children]))
                    else:
                        raise NotImplementedError
            else:
                if len(self.children)==1:
                    return "%s %s"%(ops, self.children[0])
                elif len(self.children)==2:
                    return "%s %s %s"%(self.children[0], ops, self.children[1])
                elif len(self.children)>2:
                    # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                    return "%s"%(ops.join([" %s "%x for x in self.children]))
                else:
                    raise NotImplementedError
        else:
            if self.format=="latex":
                if is_temporal:
                    if len(self.children)==1:
                        return "%s (%s)"%(ops, self.children[0])
                    elif len(self.children)>=2:
                        # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                        return "%s"%(ops.join(["(%s)"%x for x in self.children]))
                    else:
                        raise NotImplementedError
                else:
                    if len(self.children)==1:
                        return "%s %s "%(ops, self.children[0])
                    elif len(self.children)>=2:
                        # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                        return "%s"%(ops.join([" %s "%x for x in self.children]))
                    else:
                        raise NotImplementedError
            else:
                if len(self.children)==1:
                    return "%s(%s)"%(ops, self.children[0])
                elif len(self.children)==2:
                    return "(%s) %s (%s)"%(self.children[0], ops, self.children[1])
                elif len(self.children)>2:
                    # return "%s {%s}"%(ops, ",".join(["|%s|"%x for x in self.children]))
                    return "%s"%(ops.join([" (%s) "%x for x in self.children]))
                else:
                    raise NotImplementedError
            

    def update_format(self, format):
        self.format = format
        for child in self.children:
            if hasattr(child, "update_format"):
                child.update_format(format)

    # --- PyTree Methods ---
    def tree_flatten(self):
        """Specifies how to flatten the object for JAX transformations."""
        # Children are dynamic JAX arrays (leaves). We have none stored directly.
        children = ()
        # Auxiliary data contains everything else needed to reconstruct the object.
        # We treat all instance attributes as static auxiliary data.
        aux_data = vars(self) # Get dictionary of instance attributes
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Specifies how to unflatten the object."""
        # `cls` will be the specific subclass (e.g., AP, And)
        # Recreate the instance using the auxiliary data (attribute dict).
        instance = cls.__new__(cls) # Create instance without calling __init__
        vars(instance).update(aux_data) # Restore attributes
        return instance
    
@register_pytree_node_class
class JaxAP(JaxSTLFormula):
    n_aps = 0
    def __init__(self, expression, comment=None):
        super(JaxAP, self).__init__(children=[], operator={})
        self.expression = expression
        self.comment = comment
        self.apid = JaxAP.n_aps
        JaxAP.n_aps += 1
        self.jitted_call = jax.jit(self.compute)
        
    def compute(self, trace, hard, tau):
        def vmap_step(x):
            score = self.expression(x)
            return score
        score = jax.vmap(vmap_step)(trace)
        return score

    def __str__(self):
        if self.format=="latex":
            if self.comment is None:
                return "AP%d"%(self.apid)
            else:
                obj_name = self.comment
                for key in ["Avoid", "Reach"]:
                    if key in obj_name:
                        obj_name = self.comment.split(key+"(")[1].split(")")[0]
                        if key=="Avoid":
                            obj_name = r"\neg " + obj_name
                        break
                if obj_name[-1].isnumeric():
                    new_name = "%s_%s"%(obj_name[:-1], obj_name[-1])
                else:
                    new_name = obj_name
                return new_name
        else:
            return "AP%d"%(self.apid) if self.comment is None else self.comment 
        

@register_pytree_node_class
class JaxListAnd(JaxSTLFormula):
    def __init__(self, children):
        super(JaxListAnd, self).__init__(children=children, operator={"symbol": "&", "word": "AND", "latex": r"\land"})
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        
        # Use tree_map to call each object
        # outputs_traces = jax.tree.map(lambda obj: obj.jitted_call(trace, hard, tau), self.children)
        outputs_traces = [obj.jitted_call(trace, hard, tau) for obj in self.children]

        # Now stack the outputs
        outputs_traces = jnp.stack(outputs_traces)
        if hard:
            score = jnp.min(outputs_traces, axis=0)
        else:
            score = -jax.vmap(jax.scipy.special.logsumexp, in_axes=(1,))(-outputs_traces * tau) / tau        
        return score

@register_pytree_node_class
class JaxAnd(JaxSTLFormula):
    def __init__(self, lhs, rhs):
        super(JaxAnd, self).__init__(children=[lhs, rhs], operator={"symbol": "&", "word": "AND", "latex": r"\land"})
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        # Use tree_map to call each object
        # outputs_traces = jax.tree.map(lambda obj: obj.jitted_call(trace, hard, tau), self.children)
        outputs_traces = [obj.jitted_call(trace, hard, tau) for obj in self.children]

        # Now stack the outputs
        outputs_traces = jnp.stack(outputs_traces)
        if hard:
            score = jnp.min(outputs_traces, axis=0)
        else:
            score = -jax.vmap(jax.scipy.special.logsumexp, in_axes=(1,))(-outputs_traces * tau) / tau        
        return score

@register_pytree_node_class
class JaxListOr(JaxSTLFormula):
    def __init__(self, children):
        super(JaxListOr, self).__init__(children=children, operator={"symbol": "|", "word": "OR", "latex": r"\lor"})
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        # Use tree_map to call each object
        # outputs_traces = jax.tree.map(lambda obj: obj.jitted_call(trace, hard, tau), self.children)
        outputs_traces = [obj.jitted_call(trace, hard, tau) for obj in self.children]

        # Now stack the outputs
        outputs_traces = jnp.stack(outputs_traces)
        if hard:
            score = jnp.max(outputs_traces, axis=0)
        else:
            score = jax.vmap(jax.scipy.special.logsumexp, in_axes=(1,))(outputs_traces * tau) / tau        
        return score

@register_pytree_node_class
class JaxOr(JaxSTLFormula):
    def __init__(self, lhs, rhs):
        super(JaxOr, self).__init__(children=[lhs, rhs], operator={"symbol": "|", "word": "OR", "latex": r"\lor"})
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        # Use tree_map to call each object
        # outputs_traces = jax.tree.map(lambda obj: obj.jitted_call(trace, hard, tau), self.children)
        outputs_traces = [obj.jitted_call(trace, hard, tau) for obj in self.children]

        # Now stack the outputs
        outputs_traces = jnp.stack(outputs_traces)
        if hard:
            score = jnp.max(outputs_traces, axis=0)
        else:
            score = jax.vmap(jax.scipy.special.logsumexp, in_axes=(1,))(outputs_traces * tau) / tau        
        return score

@register_pytree_node_class
class JaxNot(JaxSTLFormula):
    def __init__(self, node):
        super(JaxNot, self).__init__(children=[node], operator={"symbol": "¬", "word": "NOT", "latex": r"\neg"})
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        outputs_traces = self.children[0].jitted_call(trace, hard, tau)
        return -outputs_traces

@register_pytree_node_class
class JaxImply(JaxSTLFormula):
    def __init__(self, lhs, rhs):
        super(JaxImply, self).__init__(children=[lhs, rhs], operator={"symbol": "->", "word": "IMPLY", "latex": r"\to"})
        self.eval = JaxOr(JaxNot(lhs), rhs)
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        outputs_traces = self.eval.jitted_call(trace, hard, tau)
        return outputs_traces

@register_pytree_node_class
class JaxEventually(JaxSTLFormula):
    def __init__(self, ts, te, T, node):
        super(JaxEventually, self).__init__(ts=ts, te=te, children=[node], operator={"symbol": "♢", "word": "EVENTUALLY", "latex": "F"})
        self.T = T
        self.idx_vec = jnp.arange(self.T)
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
        
    def compute(self, trace, hard, tau):
        output_trace = self.children[0].jitted_call(trace, hard, tau)
        def scan_step(carry, _):
            t = carry
            tmp_ts = t + self.ts
            tmp_te = t + self.te
            mask = (self.idx_vec>=tmp_ts) & (self.idx_vec<tmp_te)
            s_masked = jnp.where(mask, output_trace, -MAX_VAL)
            def score_if_valid(unused):
                if hard:
                    _s = jnp.max(s_masked)
                else:
                    _s = jax.scipy.special.logsumexp(s_masked * tau) / tau
                return _s
            def score_if_invalid(unused):
                return -MAX_VAL
            valid = jnp.any(mask)
            s = jax.lax.cond(valid, score_if_valid, score_if_invalid, mask)
            return t+1, s
        _, score = jax.lax.scan(scan_step, 0, None, length=self.T)
        return score

@register_pytree_node_class
class JaxAlways(JaxSTLFormula):
    def __init__(self, ts, te, T, node):
        super(JaxAlways, self).__init__(ts=ts, te=te, children=[node], operator={"symbol": "◻", "word": "ALWAYS", "latex": "G"})
        self.T = T
        self.idx_vec = jnp.arange(self.T)
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
        
    def compute(self, trace, hard, tau):
        output_trace = self.children[0].jitted_call(trace, hard, tau)
        def scan_step(carry, _):
            t = carry
            tmp_ts = t + self.ts
            tmp_te = t + self.te
            mask = (self.idx_vec>=tmp_ts) & (self.idx_vec<tmp_te)
            s_masked = jnp.where(mask, output_trace, MAX_VAL)
            def score_if_valid(unused):
                if hard:
                    _s = jnp.min(s_masked)
                else:
                    _s = -jax.scipy.special.logsumexp(-s_masked * tau) / tau
                return _s
            def score_if_invalid(unused):
                return -MAX_VAL
            valid = jnp.any(mask)
            s = jax.lax.cond(valid, score_if_valid, score_if_invalid, mask)
            return t+1, s
        _, score = jax.lax.scan(scan_step, 0, None, length=self.T)
        return score


def logcumsumexp(x, axis=-1):
    """Manual logcumsumexp using scan because JAX has no native logcumsumexp."""
    def scan_fn(carry, x):
        new_carry = jnp.logaddexp(carry, x)
        return new_carry, new_carry
    init = -jnp.inf * jnp.ones_like(x.take(0, axis=axis))
    _, result = jax.lax.scan(scan_fn, init, jnp.moveaxis(x, axis, 0))
    return jnp.moveaxis(result, 0, axis)

@register_pytree_node_class
class JaxUntimedUntil(JaxSTLFormula):
    def __init__(self, T, lhs, rhs):
        super(JaxUntimedUntil, self).__init__(children=[lhs,rhs], operator={"symbol": "U", "word": "UNTIL", "latex": "U"})
        self.T = T
        self.idx_vec = jnp.arange(self.T)
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        ls = self.children[0].jitted_call(trace, hard, tau)
        rs = self.children[1].jitted_call(trace, hard, tau)

        inf_ls = -logcumsumexp(-ls * tau, axis=0) / tau
        
        combined_traces = jnp.stack([rs, inf_ls])
        if hard:
            min_rs_inf_ls = jnp.min(combined_traces, axis=0)
        else:
            min_rs_inf_ls = -jax.vmap(jax.scipy.special.logsumexp, in_axes=(1,))(-combined_traces * tau) / tau                        
        
        flipped = jnp.flip(min_rs_inf_ls * tau, axis=0)
        scores = logcumsumexp(flipped, axis=0) / tau
        scores = jnp.flip(scores, axis=0)

        return scores

@register_pytree_node_class
class JaxUntil(JaxSTLFormula):
    def __init__(self, ts, te, T, lhs, rhs):
        super(JaxUntil, self).__init__(ts=ts, te=te, children=[lhs, rhs], operator={"symbol": "U", "word": "UNTIL", "latex": "U"})
        self.T = T
        self.idx_vec = jnp.arange(self.T)
        if ts==0:
            self.eval = JaxUntimedUntil(T, lhs, rhs)
        else:
            self.eval = JaxAnd(JaxEventually(ts, te, T, rhs), JaxAlways(0, ts, T, JaxUntimedUntil(T, lhs, rhs)))
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])

    def compute(self, trace, hard, tau):
        return self.eval.compute(trace, hard, tau)

@register_pytree_node_class
class JaxUntil1(JaxSTLFormula):
    def __init__(self, ts, te, T, lhs, rhs):
        super(JaxUntil1, self).__init__(ts=ts, te=te, children=[lhs, rhs], operator={"symbol": "U1", "word": "UNTIL1", "latex": "U"})
        self.T = T
        self.idx_vec = jnp.arange(self.T)
        self.eval = JaxOr(JaxUntimedUntil(T, lhs, rhs), JaxAlways(ts,te, T,lhs))
        self.jitted_call = jax.jit(self.compute, static_argnames=["hard"])
    
    def compute(self, trace, hard, tau):
        return self.eval.compute(trace, hard, tau)


def compute_robustness_trace(formula: JaxSTLFormula, signal: jax.Array, hard: bool, tau: float) -> jax.Array:
    return formula.jitted_call(signal, hard, tau)

batched_robustness = jax.vmap(compute_robustness_trace, in_axes=(None, 0, None, None), out_axes=0)

# Jit the vmapped function for performance
# @jax.jit(static_argnames=['hard'])
@partial(jax.jit, static_argnames=['hard'])
def compute_robustness_batch(formula: JaxSTLFormula, trace: jax.Array, hard: bool, tau: float) -> jax.Array:
    """
    Computes robustness traces for a batch of signals using vmap and jit.
    Args:
        formula: The compiled STLFormula object.
        trace: Input signal batch, shape (B, T, K).
        tau: Temperature (for soft robustness).
        hard: Boolean flag for hard/soft semantics.
    Returns:
        Robustness trace batch, shape (B, T).
    """
    return batched_robustness(formula, trace, hard, tau)


def compute_all_subformula_scores(
    formula: JaxSTLFormula, 
    trace: jnp.ndarray,     # shape (T, K)
    hard: bool,
    tau: float
) -> Dict[str, jnp.ndarray]:
    """
    Returns a dict mapping each sub‐formula’s path in the AST to its robustness trace.
    e.g. {
       "φ":        ρ_full,            # shape (T,)
       "φ.left":   ρ_left,            # the left child
       "φ.left.ap":ρ_reachA,          # if it was an atomic prop
       "φ.right":  ρ_right,           # etc.
       ...
    }
    """
    results = {}
    def recurse(node: JaxSTLFormula, path: str):
        # compute this node’s robustness trace
        rho = node.jitted_call(trace, hard, tau)
        results[path] = rho
        # then recurse into children
        for i, child in enumerate(node.children):
            # child_path = f"{path}.child{i}"
            child_path = str(child)
            recurse(child, child_path)

    recurse(formula, str(formula))
    return results


if __name__ == "__main__":
    ts = 1
    te = 5
    T = 10
    TAU = 32
    
    rng = jax.random.PRNGKey(1007)
    
    trace = jax.random.uniform(rng, shape=(10, 1)) - 0.5
    print(trace)
    
    ap = JaxAP(lambda x: x[0]-1)
    ap2 = JaxAP(lambda x: x[0]-2)
    # trace = ap.jitted_call(trace, hard=True, tau=TAU)
    # print(trace)
    
    # trace = jnp.array([1.0, 2.0])
    jax_always = JaxAlways(ts=ts, te=te, T=T, node=ap)
    jax_always2 = JaxAlways(ts=ts, te=te, T=T, node=ap2)
    jax_and = JaxListAnd([jax_always, jax_always, jax_always2])
    jax_and2 = JaxAnd(jax_always, jax_always2)
    
    jax_total = JaxNot(jax_and)
    jax_eventually = JaxEventually(ts=3, te=4, T=T, node=jax_and)
    jax_until = JaxUntimedUntil(T, lhs=jax_total, rhs=jax_eventually)
    jax_until1 = JaxUntil(ts=2, te=6, T=T, lhs=jax_total, rhs=jax_eventually)
    
    # score = jax_always.compute(trace)
    t1=time.time()
    score = jax_always.jitted_call(trace, hard=True, tau=TAU)
    t2=time.time()
    score1 = jax_always.jitted_call(trace, hard=False, tau=TAU)
    t3=time.time()
    score2 = jax_and.jitted_call(trace, hard=True, tau=TAU)
    t4=time.time()
    score3 = jax_total.jitted_call(trace, hard=True, tau=TAU)
    t5=time.time()
    score4 = jax_eventually.jitted_call(trace, hard=True, tau=TAU)
    t6=time.time()
    score5 = jax_until.jitted_call(trace, hard=True, tau=TAU)
    t7=time.time()
    score6 = jax_until1.jitted_call(trace, hard=True, tau=TAU)
    t8=time.time()
    
    print(score)
    print(score1)
    print(score2)
    print(score3)
    print(score4)
    print(score5)
    print(score6)
    
    print(t2-t1, t3-t2, t4-t3, t5-t4, t6-t5, t7-t6, t8-t7)
    
    score44 = jax_and2.jitted_call(trace, hard=True, tau=TAU)
    print(score44)

# import torch
# import numpy as np

# def clip(x, a, b):
#     return max(min(x, b), a)

# def softmax(x, tau, d, dim=1):  # assume x (n, t)
#     if x.shape[1]==0:
#         return torch.ones(x.shape[0], 1).to(x.device) * -100000 #-float('inf')  # TODO(debug)
#     else:
#         if d is not None and "hard" in d and d["hard"]:
#             return torch.max(x, dim=dim, keepdim=True)[0]
#         else:
#             return torch.logsumexp(x * tau, dim=dim, keepdim=True) / tau
        
# class STLFormula():
#     def __init__(self, ts=None, te=None, node=None, lhs=None, rhs=None, lists=None, operator=None):
#         self.ts = ts
#         self.te = te
#         self.node = node
#         self.lhs = lhs
#         self.rhs = rhs
#         self.lists = lists
#         self.operator = operator  # {"symbol": "dbg", "word": "DEBUG"}
#         self.format = "symbol"   # ["symbol", "word"]

#     def __call__(self, x, tau):  # compute the robustness score (based on the upstream up_ts, up_te, and self.ts, self.te)
#         raise NotImplementedError
    
#     def __str__(self):
#         raise NotImplementedError

#     def children(self):
#         if self.node is not None:
#             return [self.node]
#         elif self.lists is not None:
#             return self.lists
#         else:
#             return [self.lhs, self.rhs]

# class AP:
#     n_aps = 0
#     def __init__(self, expression, comment=None):
#         self.expression = expression
#         self.comment = comment
#         self.apid = AP.n_aps
#         AP.n_aps += 1
    
#     def __call__(self, x, tau, d=None):  # compute the robustness score
#         s = self.expression(x)
#         if d is not None and "idx" in d:
#             print(self.__str__(), "input", x[d["idx"]], "out", s[d["idx"]])
#         return s
    
#     def __str__(self):
#         return "AP%d"%(self.apid) if self.comment is None else self.comment 

# class Eventually(STLFormula):
#     def __init__(self, ts, te, node):
#         super(Eventually, self).__init__(ts=ts, te=te, node=node, operator={"symbol":"♢", "word":"EVENTUALLY"})
#         # assert ts>=0 and te>=ts
    
#     def __call__(self, x, tau, d=None):
#         s = self.node(x, tau, d)
#         T = s.shape[1]
#         # print("scores", [(clip(t+self.ts, 0, T),clip(t+self.te, 0, T)) for t in range(T)])
#         scores = [softmax(s[:, clip(t+self.ts, 0, T): clip(t+self.te, 0, T)], tau, d) for t in range(T)]
#         scores = torch.cat(scores, dim=-1)
#         if d is not None and "idx" in d:
#             print("Eventually", self.ts, self.te, "input", x[d["idx"], :], "output", scores[d["idx"]])
#         return scores
    
# TAU = 32
# signal_np = np.random.randn(1, 10, 1).astype(np.float32)
# signal_torch = torch.from_numpy(signal_np)

# ap_pt = AP(lambda x: x[:, :, 0] - 1.0, comment="x0 > 1") # PT expects (B, T, K)
# fg_pt = Eventually(0, 2, ap_pt)
# robustness_pt_soft = fg_pt(signal_torch, TAU).detach().numpy()