//! Guesses at what a sequence will say next, for the backend to check several
//! tokens in one step (speculative decoding by prompt lookup).
//!
//! The guess is what followed the last time the sequence had the same few
//! tokens: answers often repeat their prompt or themselves (code, quotes,
//! tables, tool calls). It needs no second model and knows nothing about the
//! first. A guess is used only where the model itself draws the same token, so
//! wrong ones cost time and do not change what is said. (Several tokens at once
//! are rounded differently from one, as in any batch: between two tokens that
//! are about equally likely, that can decide.) How much time depends on
//! the device and the batch, so [`StepTimes`] measures it and guesses are made
//! only while they are expected to pay.

use std::collections::HashMap;

use llm_core::types::TokenId;

/// Tokens that have to match before what followed them is a guess. Fewer
/// match by chance too often.
const MATCH: usize = 3;
/// Guesses to start with.
const FIRST: usize = 4;
/// How much faster a step with guesses has to look. Chances and times are
/// estimates, and a close call gains nothing.
const GAIN: f64 = 1.1;
/// Steps without a guess after a wrong one, doubled each time up to this.
const LONGEST_REST: usize = 64;

/// How well guessing works for one sequence.
#[derive(Debug, Clone)]
pub struct Guesser {
    size: usize,
    rest: usize,
    resting: usize,
    /// How likely a guessed token is right, from the latest ones.
    rate: f64,
}

impl Default for Guesser {
    fn default() -> Self {
        Self { size: FIRST, rest: 1, resting: 0, rate: 0.3 }
    }
}

impl Guesser {
    /// At most `most` tokens that may follow `said`.
    pub fn guess<'a>(&mut self, said: &'a [TokenId], most: usize) -> &'a [TokenId] {
        if self.resting > 0 {
            self.resting -= 1;
            return &[];
        }
        let Some(start) = said.len().checked_sub(MATCH).filter(|&s| s > 0 && most > 0) else { return &[] };
        let end = &said[start..];
        match said[..said.len() - 1].windows(MATCH).rposition(|w| w == end) {
            Some(at) => {
                let from = at + MATCH;
                &said[from..said.len().min(from + self.size.min(most))]
            }
            None => &[],
        }
    }

    /// Tokens of a guess of `n` that will likely be right: each counts only if
    /// all before it were.
    pub fn expected(&self, n: usize) -> f64 {
        (1..=n as i32).map(|k| self.rate.powi(k)).sum()
    }

    /// Whether the first token of a guess that was not used was right.
    pub fn learn_unused(&mut self, right: bool) {
        self.rate += 0.2 * (f64::from(right) - self.rate);
    }

    /// `right` of `guessed` tokens were what the model said.
    pub fn learn(&mut self, guessed: usize, right: usize) {
        if guessed == 0 {
            return;
        }
        (0..right).for_each(|_| self.learn_unused(true));
        if right < guessed {
            self.learn_unused(false);
        }
        if right == guessed {
            self.size = (self.size * 2).min(super::scheduler::MOST_GUESSES);
            self.rest = 1;
        } else if right * 2 < guessed {
            self.size = (self.size / 2).max(2);
            if right == 0 {
                self.resting = self.rest;
                self.rest = (self.rest * 2).min(LONGEST_REST);
            }
        }
    }
}

/// How long steps take with and without guesses, by the size of the batch.
#[derive(Debug, Default)]
pub struct StepTimes(HashMap<u32, [Option<f64>; 2]>);

impl StepTimes {
    /// `sequences` rounded to a power of two.
    fn of(&mut self, sequences: usize) -> &mut [Option<f64>; 2] {
        self.0.entry(sequences.max(1).ilog2()).or_default()
    }

    /// A step of `sequences` that only decode took `seconds`.
    pub fn took(&mut self, sequences: usize, guessed: bool, seconds: f64) {
        let t = &mut self.of(sequences)[usize::from(guessed)];
        *t = Some(t.map_or(seconds, |t| 0.8 * t + 0.2 * seconds));
    }

    /// Whether a step that likely yields `extra` tokens on top of one for each
    /// sequence yields clearly more tokens per second than one without guesses.
    pub fn pays(&mut self, sequences: usize, extra: f64) -> bool {
        // What was not measured yet is tried.
        let [Some(plain), Some(guessing)] = self.of(sequences) else { return true };
        let n = sequences as f64;
        let pays = (n + extra) * *plain > GAIN * n * *guessing;
        if !pays {
            // Forget slowly, or one slow step would end guessing for good.
            *guessing += 0.005 * (*plain - *guessing);
        }
        pays
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_what_followed_last_time() {
        let mut g = Guesser::default();
        assert_eq!(g.guess(&[1, 2, 3, 9, 1, 2, 3, 7, 8, 1, 2, 3], 9), [7, 8, 1, 2]);
        assert_eq!(g.guess(&[1, 2, 3, 7, 8, 1, 2, 3], 1), [7]);
        assert_eq!(g.guess(&[5, 5, 5, 5], 9), [5]);
        for none in [&[][..], &[1], &[1, 2, 3], &[1, 2, 3, 4, 5, 6]] {
            assert!(g.guess(none, 9).is_empty());
        }
        assert!(g.guess(&[5, 5, 5, 5], 0).is_empty());
    }

    #[test]
    fn rests_longer_after_every_wrong_guess() {
        let said = [5; 40];
        let mut g = Guesser::default();
        let mut rests = Vec::new();
        for _ in 0..3 {
            g.learn(4, 0);
            rests.push((0..).take_while(|_| g.guess(&said, 9).is_empty()).count());
        }
        assert_eq!(rests, [1, 2, 4]);
        g.learn(2, 2);
        g.learn(4, 0);
        assert_eq!((0..).take_while(|_| g.guess(&said, 9).is_empty()).count(), 1);
    }

    #[test]
    fn guesses_have_to_pay_on_this_device() {
        let mut t = StepTimes::default();
        assert!(t.pays(8, 0.1));
        t.took(8, false, 0.010);
        assert!(t.pays(8, 0.1));
        // A guess makes a step of 8 a third slower: worth 2.7 more tokens.
        t.took(8, true, 0.0133);
        assert!(!t.pays(8, 1.0) && t.pays(8, 4.0));
        // Other batches have their own times.
        assert!(t.pays(1, 0.1));
        assert!((0..2000).any(|_| t.pays(8, 1.0)), "never tried again");
    }

    #[test]
    fn expects_what_it_has_seen() {
        let (mut good, mut bad) = (Guesser::default(), Guesser::default());
        assert!((good.expected(2) - 0.39).abs() < 1e-9);
        (0..20).for_each(|_| good.learn(4, 4));
        (0..20).for_each(|_| bad.learn_unused(false));
        assert!(good.expected(8) > 7.0 && bad.expected(8) < 0.1);
    }
}
