//! Guesses at what a sequence will say next, for the backend to check several
//! tokens in one step (speculative decoding by prompt lookup).
//!
//! The guess is what followed the last time the sequence had the same few
//! tokens: answers often repeat their prompt or themselves (code, quotes,
//! tables, tool calls). It needs no second model and knows nothing about the
//! first. A guess is used only where the model itself draws the same token, so
//! wrong ones cost time and never change an answer.

use llm_core::types::TokenId;

/// Tokens that have to match before what followed them is a guess. Fewer
/// match by chance too often.
const MATCH: usize = 3;
/// Guesses to start with.
const FIRST: usize = 4;
/// Steps without a guess after a wrong one, doubled each time up to this.
const LONGEST_REST: usize = 64;

/// How well guessing works for one sequence.
#[derive(Debug, Clone)]
pub struct Guesser {
    size: usize,
    rest: usize,
    resting: usize,
}

impl Default for Guesser {
    fn default() -> Self {
        Self { size: FIRST, rest: 1, resting: 0 }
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

    /// `right` of `guessed` tokens were what the model said.
    pub fn learn(&mut self, guessed: usize, right: usize) {
        if guessed == 0 {
            return;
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
}
