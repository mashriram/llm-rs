//! Activation buffer planning: values that are never live at the same time
//! share a buffer ("slot"). An op's outputs never share a slot with its own
//! inputs, so every kernel reads and writes distinct buffers.

use anyhow::{anyhow, Result};

use super::{Rows, Value};

#[derive(Clone, Debug)]
pub struct SlotPlan {
    /// Slot of each value.
    pub slot_of: Vec<usize>,
    /// Widest token-row and sequence-row value each slot holds; its byte
    /// size for a step is `4 * max(tokens * tok_width, seqs * seq_width)`.
    pub slot_widths: Vec<(usize, usize)>,
}

/// Assigns slots in op order. `io[i]` = (reads, writes) of op `i`. `input`
/// is defined before op 0; `output` stays live to the end.
pub fn assign_slots(values: &[Value], io: &[(Vec<usize>, Vec<usize>)], input: usize, output: usize) -> Result<SlotPlan> {
    let n = values.len();
    let check = |v: usize| if v < n { Ok(v) } else { Err(anyhow!("value {v} out of range ({n} values)")) };
    let mut last_use = vec![None::<usize>; n];
    let mut defined = vec![false; n];
    defined[check(input)?] = true;
    for (i, (reads, writes)) in io.iter().enumerate() {
        for &r in reads {
            if !defined[check(r)?] {
                return Err(anyhow!("op {i} reads value {r} before it is written"));
            }
            last_use[r] = Some(i);
        }
        for &w in writes {
            if std::mem::replace(&mut defined[check(w)?], true) {
                return Err(anyhow!("op {i} writes value {w}, which is already defined"));
            }
            last_use[w] = last_use[w].or(Some(i));
        }
    }
    if !defined[check(output)?] {
        return Err(anyhow!("output value {output} is never written"));
    }
    last_use[output] = Some(usize::MAX);

    let width = |v: usize| -> (usize, usize) {
        match values[v].rows {
            Rows::Tokens => (values[v].width, 0),
            Rows::Seqs => (0, values[v].width),
        }
    };
    let mut slot_of = vec![usize::MAX; n];
    let mut slot_widths: Vec<(usize, usize)> = Vec::new();
    let mut free: Vec<usize> = Vec::new();
    let take = |v: usize, slot_of: &mut Vec<usize>, slot_widths: &mut Vec<(usize, usize)>, free: &mut Vec<usize>| {
        let (tw, sw) = width(v);
        // Smallest free slot already big enough, else the biggest (grown).
        let fits = |s: &usize| slot_widths[*s].0 >= tw && slot_widths[*s].1 >= sw;
        let size = |s: &usize| slot_widths[*s].0 + slot_widths[*s].1;
        let pick = free.iter().copied().filter(fits).min_by_key(size).or_else(|| free.iter().copied().max_by_key(size));
        let s = match pick {
            Some(s) => {
                free.retain(|&f| f != s);
                s
            }
            None => {
                slot_widths.push((0, 0));
                slot_widths.len() - 1
            }
        };
        slot_widths[s] = (slot_widths[s].0.max(tw), slot_widths[s].1.max(sw));
        slot_of[v] = s;
    };
    take(input, &mut slot_of, &mut slot_widths, &mut free);
    for (i, (reads, writes)) in io.iter().enumerate() {
        for &w in writes {
            take(w, &mut slot_of, &mut slot_widths, &mut free);
        }
        let mut done: Vec<usize> = reads.iter().chain(writes).copied().filter(|&v| last_use[v] == Some(i)).collect();
        done.sort_unstable();
        done.dedup();
        free.extend(done.into_iter().map(|v| slot_of[v]));
    }
    Ok(SlotPlan { slot_of, slot_widths })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(width: usize) -> Value {
        Value { width, rows: Rows::Tokens }
    }

    #[test]
    fn reuses_dead_values_and_never_aliases_an_ops_inputs() {
        // 0 -> 1 -> 2 -> 3 -> 4 (chain) with a residual 0 also read by op 3.
        let values = vec![tok(8), tok(8), tok(8), tok(8), Value { width: 4, rows: Rows::Seqs }];
        let io = vec![(vec![0], vec![1]), (vec![1], vec![2]), (vec![2, 0], vec![3]), (vec![3], vec![4])];
        let p = assign_slots(&values, &io, 0, 4).unwrap();
        for (i, (reads, writes)) in io.iter().enumerate() {
            for w in writes {
                for r in reads {
                    assert_ne!(p.slot_of[*w], p.slot_of[*r], "op {i} aliases");
                }
            }
        }
        // Value 1 is dead once op 1 runs, so op 2's output reuses its slot.
        assert_eq!(p.slot_of[1], p.slot_of[3]);
        assert!(p.slot_widths.len() <= 3);
    }

    #[test]
    fn rejects_reads_before_writes_and_double_writes() {
        let values = vec![tok(4), tok(4)];
        assert!(assign_slots(&values, &[(vec![1], vec![0])], 0, 0).is_err());
        assert!(assign_slots(&values, &[(vec![0], vec![1]), (vec![0], vec![1])], 0, 1).is_err());
    }
}
