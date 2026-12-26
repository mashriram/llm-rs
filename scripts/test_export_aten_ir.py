#!/usr/bin/env python3
"""Tests of `export_aten_ir.py` on small modules: python scripts/test_export_aten_ir.py
(needs torch; no model and no `llm` program)."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_aten_ir as x  # noqa: E402

LONGEST = 512


class Tiny(torch.nn.Module):
    """Embedding, `mix` over the tokens, head."""

    def __init__(self, mix):
        super().__init__()
        torch.manual_seed(0)
        self.table, self.head, self.mix = torch.nn.Embedding(300, 16), torch.nn.Linear(16, 300), mix

    def forward(self, input_ids, position_ids):
        h = self.table(input_ids)
        return self.head(h + self.mix(h, position_ids))


def attention(h, scores):
    """Four heads written out; `scores(q @ k^T, T)` makes the softmax's input."""
    q = h.view(1, -1, 4, 4).transpose(1, 2)
    p = F.softmax(scores(q @ q.transpose(-1, -2), h.shape[1]), dim=-1)
    return (p @ q).transpose(1, 2).reshape(1, -1, 16)


def causal(s, t, window=None):
    at = torch.arange(t)
    seen = at[None] <= at[:, None]
    if window:
        seen = seen & (at[None] > at[:, None] - window)
    return s.masked_fill(~seen, torch.finfo(s.dtype).min)


def described(mix):
    """What the exporter says of the attentions of `Tiny(mix)`; raises
    SystemExit, with the reason, when it refuses the model."""
    ids = torch.tensor([[1, 2, 3, 4]])
    dims = {"input_ids": {1: torch.export.Dim.DYNAMIC}, "position_ids": {1: torch.export.Dim.DYNAMIC}}
    ep = torch.export.export(Tiny(mix).eval(), (ids, torch.arange(4)[None]), dynamic_shapes=dims, strict=False).run_decompositions()
    length = next(str(n.meta["val"].shape[1]) for n in ep.graph.nodes if n.name == ep.graph_signature.user_inputs[0])
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            found = x.written_out_attention(ep, length, LONGEST)
            infos = {k: i for k, (i, _) in found.items()}
            nodes = {k: n for k, (_, n) in found.items()}
            x.check_tokens_stay_apart(ep, infos, x.absolute_positions(ep, length), length, nodes)
    except SystemExit:
        raise SystemExit(said.getvalue()) from None
    return list(infos.values())


class Tests(unittest.TestCase):
    def refused(self, mix, why="relates tokens to each other"):
        with self.assertRaises(SystemExit) as e:
            described(mix)
        self.assertIn(why, str(e.exception))

    def test_tokens_may_only_meet_in_known_ops(self):
        self.assertEqual(described(lambda h, p: torch.tanh(h) * p[..., None]), [])
        self.refused(lambda h, p: F.pad(h, (0, 0, 1, 0))[:, :-1])  # a shift by one
        self.refused(lambda h, p: h.cumsum(1) / (p[..., None] + 1))  # a cumulative mean
        self.refused(lambda h, p: h.mean(1, keepdim=True).expand_as(h))
        self.refused(lambda h, p: h.softmax(1))
        self.refused(lambda h, p: h.amax(1, keepdim=True) + h)
        self.refused(lambda h, p: torch.roll(h, 1, 1))
        weight = torch.randn(16, 1, 3, generator=torch.Generator().manual_seed(0))
        self.refused(lambda h, p: F.conv1d(F.pad(h.transpose(1, 2), (2, 0)), weight, groups=16).transpose(1, 2))

    def test_attention_that_a_model_writes_out(self):
        slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625])
        distance = lambda t: torch.arange(t)[None] - torch.arange(t)[:, None]
        (plain,) = described(lambda h, p: attention(h, lambda s, t: causal(s / 2, t)))
        self.assertAlmostEqual(plain["scale"], 0.5, places=5)
        self.assertEqual((plain["kv_heads"], plain["head_dim"], "window" in plain, "slopes" in plain), (4, 4, False, False))
        (alibi,) = described(lambda h, p: attention(h, lambda s, t: causal(s + slopes[:, None, None] * distance(t), t)))
        self.assertTrue(torch.allclose(torch.tensor(alibi["slopes"]), slopes, atol=1e-4))
        (sliding,) = described(lambda h, p: attention(h, lambda s, t: causal(s, t, 100)))
        self.assertEqual(sliding["window"], 100)
        part = lambda t: torch.arange(t) // 100
        chunk = lambda s, t: causal(s, t).masked_fill(part(t)[None] != part(t)[:, None], -1e30)
        (chunked,) = described(lambda h, p: attention(h, chunk))
        self.assertEqual((chunked["chunk"], "window" in chunked), (100, False))

    def test_a_window_inside_a_stored_mask(self):
        n = torch.arange(LONGEST)
        stored = (n[None] <= n[:, None]) & (n[None] > n[:, None] - 200)
        (info,) = described(lambda h, p: attention(h, lambda s, t: s.masked_fill(~stored[:t, :t], -1e9)))
        self.assertEqual(info["window"], 200)

    def test_masks_computed_from_the_tokens(self):
        """What picks its keys by content; `see(scores)` is the model's mask."""
        def exported(see):
            def mix(h, p):
                t = h.shape[1]
                past = p[:, None] <= p[:, :, None]
                q = h.view(1, t, 4, 4).transpose(1, 2)
                scores = (h @ h.transpose(1, 2)).masked_fill(~past, float("-inf"))
                return F.scaled_dot_product_attention(q, q, q, attn_mask=(past & see(scores, h))[:, None]).transpose(1, 2).reshape(1, t, 16)

            dims = {"input_ids": {1: torch.export.Dim.DYNAMIC}, "position_ids": {1: torch.export.Dim.DYNAMIC}}
            ep = torch.export.export(Tiny(mix).eval(), (torch.tensor([[1, 2, 3, 4]]), torch.arange(4)[None]), dynamic_shapes=dims, strict=False)
            ep = ep.run_decompositions({k: v for k, v in torch.export.default_decompositions().items() if "scaled_dot" not in str(k)})
            length = next(str(n.meta["val"].shape[1]) for n in ep.graph.nodes if n.name == ep.graph_signature.user_inputs[0])
            said = io.StringIO()
            try:
                with contextlib.redirect_stderr(said):
                    found = x.classify_attention(ep, LONGEST, length)
                    x.check_tokens_stay_apart(ep, found, x.absolute_positions(ep, length), length, {})
                    return next(iter(found.values()))
            except SystemExit:
                raise SystemExit(said.getvalue()) from None

        def best(scores, h):
            at = scores.topk(torch.sym_min(5, scores.shape[-1]), -1).indices
            return torch.zeros_like(scores, dtype=torch.bool).scatter(-1, at, True)

        mask = exported(best)["tokens"]
        self.assertEqual((len(mask.queries), len(mask.keys), mask.is_bool), (1, 1, True))
        self.assertEqual({c.kind[0] for c in mask.causal.values()}, {None})
        self.assertNotIn("tokens", exported(lambda s, h: s < 1e30))
        # A key's place depends on tokens after the query.
        for later in (lambda s, h: h.mean(1, keepdim=True) @ h.transpose(1, 2) > 0, lambda s, h: h.cumsum(1) @ h.flip(1).transpose(1, 2) > 0):
            with self.assertRaises(SystemExit) as e:
                exported(later)
            self.assertRegex(str(e.exception), "mask or bias other than|relates tokens to each other")

    def test_other_scores_are_refused(self):
        why = "mask or bias other than"
        distance = lambda t: (torch.arange(t)[None] - torch.arange(t)[:, None]).float()
        # Sees the 30 tokens it scores highest: causal in short texts only.
        best = lambda s, t: s.masked_fill(causal(s, t) < causal(s, t).topk(min(30, t), -1).values[..., -1:], -1e30)
        self.refused(lambda h, p: attention(h, lambda s, t: causal(best(s, t), t)), why)
        self.refused(lambda h, p: attention(h, lambda s, t: s), why)  # sees later tokens
        self.refused(lambda h, p: attention(h, lambda s, t: causal(s - distance(t) ** 2 / 100, t)), why)
        self.refused(lambda h, p: attention(h, lambda s, t: causal(torch.tanh(s), t)), why)

    def test_decayed_sums_hold_beyond_the_block_they_were_traced_for(self):
        """Attention without a softmax, in a first block of 16 tokens and on
        a state that starts as zero."""
        x._define_primitives()
        rate = torch.tensor([0.5, 0.9, 0.99, 1.0])[:, None, None]
        back = lambda n: torch.arange(n)[:, None] - torch.arange(n)[None]

        def exported(fade, n=16):
            table = torch.where(back(n) >= 0, fade(back(n).clamp(min=0).float()), 0.0)

            def mix(h, p):
                end = torch.sym_min(h.shape[1], n)
                q = h.view(1, -1, 4, 4).transpose(1, 2)[:, :, :end]
                y = (q @ q.transpose(-1, -2) * table[:, :end, :end]) @ q + q @ torch.zeros(1, 4, 4, 4)
                return y.transpose(1, 2).reshape(1, -1, 16)

            ids = torch.tensor([[1, 2, 3, 4]])
            dims = {k: {1: torch.export.Dim.DYNAMIC} for k in ("input_ids", "position_ids")}
            ep = torch.export.export(Tiny(mix).eval(), (ids, torch.arange(4)[None]), dynamic_shapes=dims, strict=False).run_decompositions()
            length = next(str(k.meta["val"].shape[1]) for k in ep.graph.nodes if k.name == ep.graph_signature.user_inputs[0])
            x.drop_block_ends(ep, n)
            x.drop_zeros(ep)
            return ep, x.decayed_sums(ep, length, n)

        ep, found = exported(lambda d: rate**d)
        self.assertEqual(found, 1)
        got = x._Evaluate(ep, 50, mixed=True)(next(n for n in ep.graph.nodes if n.op == "output").args[0][0])

        def whole(h, p):
            q = h.view(1, -1, 4, 4).transpose(1, 2)
            fade = torch.where(back(50) >= 0, rate ** back(50).clamp(min=0).float(), 0.0)
            return ((q @ q.transpose(-1, -2) * fade) @ q).transpose(1, 2).reshape(1, -1, 16)

        want = Tiny(whole)(x._other_tokens(ep, 50), None)
        self.assertLess(float((got - want).abs().max() / want.abs().max()), 1e-5)
        # Another way to fade is no recurrence of this kind.
        self.assertEqual(exported(lambda d: 1 / (1 + d * rate))[1], 0)

    def test_forms_of_attention_functions(self):
        module = torch.nn.Module()
        module.sinks = torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.1, 2.0]))
        q, k = torch.zeros(1, 4, 6, 8), torch.zeros(1, 2, 6, 8)

        def form(change, **options):
            def fn(module, q, k, v, mask, scaling, **kw):
                return change(q, k, v, mask, scaling, module.sinks), None
            return x._attention_form(fn, module, q, k, k, 0.3, options)

        self.assertEqual(form(lambda q, k, v, m, s, _: x._attention(q, k, v, m, s)), {})
        self.assertEqual(form(lambda q, k, v, m, s, _: x._attention(q, k, v, m, s, 30.0), cap=30.0), {"softcap": 30.0})
        both = form(lambda q, k, v, m, s, z: x._attention(q, k, v, m, s, 30.0, z), cap=30.0)
        self.assertEqual((both["softcap"], len(both["sinks"])), (30.0, 4))
        self.assertIsNone(form(lambda q, k, v, m, s, z: x._attention(q, k, v, m, s) * 1.01))


if __name__ == "__main__":
    unittest.main()
