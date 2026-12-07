//! Budgeted device placement (partial offload), shared by the GGUF and HF
//! loaders.
//!
//! Tensors are ranked and placed on the accelerator in order while they fit
//! the weight budget (free memory minus KV/activation headroom); the rest
//! stay in host RAM and run there:
//! 0. small non-matmul tensors (norms, biases, scales)
//! 1. dense 2D matmul weights, in layer order - every token touches them
//! 2. stacked `[E, out, in]` expert tensors, in layer order - a token reads
//!    only K of E experts, so they are the cheapest to host
//! 3. lookup tables (token / per-layer embeddings) - a host lookup costs one
//!    row copy per token
//!
//! Ties break by layer, then name, so the plan is deterministic (an earlier
//! HF ranking fell back to `HashMap` order for names it could not parse,
//! placing a 4 GiB per-layer embedding table on the device in some runs and
//! the per-layer matmuls in host RAM in others).

use std::collections::HashSet;

/// Placement rank of a tensor; lower ranks are placed on the device first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Rank {
    Small = 0,
    Matmul = 1,
    Experts = 2,
    Lookup = 3,
}

/// One tensor competing for the device budget.
#[derive(Debug)]
pub(super) struct Candidate {
    pub rank: Rank,
    pub name: String,
    /// Bytes it occupies on the device.
    pub bytes: u64,
}

/// Outcome of [`plan`].
#[derive(Debug, Default)]
pub(super) struct Plan {
    pub on_device: HashSet<String>,
    pub device_bytes: u64,
    pub host_bytes: u64,
    /// Host-resident tensors per [`Rank`].
    pub host_count: [usize; 4],
}

/// Decoder layer index in a tensor name (`...layers.N.` in HF naming,
/// `blk.N.` in GGUF), or `usize::MAX` for non-layer tensors.
pub(super) fn layer_index(name: &str) -> usize {
    for marker in ["layers.", "blk.", "h.", "block."] {
        let mut rest = name;
        while let Some(pos) = rest.find(marker) {
            let at_boundary = pos == 0 || rest[..pos].ends_with('.');
            let tail = &rest[pos + marker.len()..];
            if at_boundary {
                if let Some(n) = tail.split('.').next().and_then(|n| n.parse().ok()) {
                    return n;
                }
            }
            rest = tail;
        }
    }
    usize::MAX
}

/// Whether `name` is a lookup (embedding) table rather than a matmul.
pub(super) fn is_lookup_table(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("embed") || l.contains("embd")
}

/// Rank of an HF safetensors tensor of `rank` dimensions.
pub(super) fn hf_rank(name: &str, dims: usize) -> Rank {
    if is_lookup_table(name) {
        Rank::Lookup
    } else if dims <= 1 {
        Rank::Small
    } else if dims == 3 {
        Rank::Experts
    } else {
        Rank::Matmul
    }
}

/// Places candidates in rank, layer, name order while they fit `budget`.
pub(super) fn plan(mut candidates: Vec<Candidate>, budget: u64) -> Plan {
    candidates.sort_by(|a, b| {
        (a.rank, layer_index(&a.name), &a.name).cmp(&(b.rank, layer_index(&b.name), &b.name))
    });
    let mut p = Plan::default();
    for c in candidates {
        if p.device_bytes + c.bytes <= budget {
            p.device_bytes += c.bytes;
            p.on_device.insert(c.name);
        } else {
            p.host_bytes += c.bytes;
            p.host_count[c.rank as usize] += 1;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_index_parses_hf_and_gguf_names() {
        assert_eq!(layer_index("model.layers.12.mlp.up_proj.weight"), 12);
        assert_eq!(layer_index("model.language_model.layers.3.self_attn.q_proj.weight"), 3);
        assert_eq!(layer_index("blk.7.attn_q.weight"), 7);
        assert_eq!(layer_index("transformer.h.5.attn.c_attn.weight"), 5);
        assert_eq!(layer_index("model.embed_tokens.weight"), usize::MAX);
        assert_eq!(layer_index("model.norm.weight"), usize::MAX);
    }

    #[test]
    fn matmuls_before_lookup_tables_and_deterministic() {
        let mk = |name: &str, dims: usize, gb: u64| Candidate { rank: hf_rank(name, dims), name: name.into(), bytes: gb << 30 };
        let build = || {
            vec![
                mk("model.language_model.embed_tokens_per_layer.weight", 2, 4),
                mk("model.language_model.embed_tokens.weight", 2, 1),
                mk("model.language_model.layers.1.mlp.down_proj.weight", 2, 1),
                mk("model.language_model.layers.0.mlp.down_proj.weight", 2, 1),
                mk("model.language_model.layers.0.input_layernorm.weight", 1, 0),
            ]
        };
        let p = plan(build(), 3 << 30);
        assert!(p.on_device.contains("model.language_model.layers.0.mlp.down_proj.weight"));
        assert!(p.on_device.contains("model.language_model.layers.1.mlp.down_proj.weight"));
        assert!(p.on_device.contains("model.language_model.embed_tokens.weight"));
        assert!(!p.on_device.contains("model.language_model.embed_tokens_per_layer.weight"));
        assert_eq!(p.host_count[Rank::Lookup as usize], 1);
        // Same input in a different order: same plan.
        let mut rev = build();
        rev.reverse();
        assert_eq!(plan(rev, 3 << 30).on_device, p.on_device);
    }
}
