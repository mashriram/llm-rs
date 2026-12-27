//! Guesses at what a sequence will say next, for the backend to check several
//! tokens in one step (speculative decoding).
//!
//! There are two [`Source`]s. One needs nothing but the text: the guess is what
//! followed the last time the sequence had the same few tokens, as answers often
//! repeat their prompt or themselves (code, quotes, tables, tool calls). The
//! other is a small model that writes ahead ([`crate::draft`]). A guess is used
//! only where the model itself draws the same token, so wrong ones cost time and
//! do not change what is said. (Several tokens at once are rounded differently
//! from one, as in any batch: between two tokens that are about equally likely,
//! that can decide.) How much time depends on the device, the batch and both
//! models, so [`StepTimes`] measures it, and each step uses the source and the
//! number of guesses that are expected to be fastest, or none.

use std::collections::{HashMap, VecDeque};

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

/// Steps with guesses after which one without is timed again.
const PLAIN_AGAIN: usize = 50;

/// How many more tokens an answer of `said` tokens will likely have: about as
/// many again, as nobody knows, but at most the `left` that it may.
pub fn likely_left(said: usize, left: usize) -> usize {
    said.max(64).min(left)
}

/// Where the guesses of a step come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    None,
    /// Text the sequence repeats.
    Repeats,
    /// A small model that writes ahead, and repeats where these look better.
    Draft,
}

/// How well guessing from one source works for one sequence.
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

    /// Tokens of a guess of `n` that will likely be right.
    pub fn expected(&self, n: usize) -> f64 {
        expected(self.rate, n)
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

/// Tokens of a guess of `n` that will likely be right, when each is with chance
/// `rate` and counts only if all before it were.
fn expected(rate: f64, n: usize) -> f64 {
    if rate >= 1.0 {
        return n as f64;
    }
    rate * (1.0 - rate.powi(n as i32)) / (1.0 - rate)
}

/// How often a small model is right for one sequence.
#[derive(Debug, Clone)]
pub struct Drafter {
    rate: f64,
}

impl Default for Drafter {
    fn default() -> Self {
        Self { rate: Self::FIRST_RATE }
    }
}

impl Drafter {
    const FIRST_RATE: f64 = 0.6;

    pub fn expected(&self, n: usize) -> f64 {
        expected(self.rate, n)
    }

    /// It was not asked in this step. Slowly forgets how it did: the text may
    /// have become easier since.
    pub fn idle(&mut self) {
        self.rate += 0.005 * (Self::FIRST_RATE - self.rate);
    }

    /// `right` of the `guessed` tokens were what the model said.
    pub fn learn(&mut self, guessed: usize, right: usize) {
        (0..right).for_each(|_| self.rate += 0.1 * (1.0 - self.rate));
        if right < guessed {
            self.rate -= 0.1 * self.rate;
        }
    }
}

/// One way to do the next step, for all its sequences together.
#[derive(Debug, Clone, Copy)]
pub struct Way {
    pub source: Source,
    /// Guesses to check.
    pub guesses: usize,
    /// Tokens a small model has to write one after the other first.
    pub rounds: usize,
    /// Guesses that will likely be right.
    pub right: f64,
    /// Seconds for what a small model has to read before it can go on, spread
    /// over the steps that will likely gain from it.
    pub reading: f64,
}

/// Guesses for each sequence, by powers of two up to 16.
const LENGTHS: usize = 5;

/// What was measured for batches of about one size, in seconds.
#[derive(Debug, Default)]
struct Times {
    /// A step without guesses.
    plain: Latest,
    /// Steps with guesses since the last one without.
    since_plain: usize,
    /// A step that checks guesses, by how many there are for each sequence.
    check: [Latest; LENGTHS],
    /// The small model writing one token for each sequence.
    round: Latest,
}

/// The latest times of one kind of work. Their median: the first ones also set
/// up what later ones reuse, and may take several times as long.
#[derive(Debug, Default)]
struct Latest(VecDeque<f64>);

impl Latest {
    const KEPT: usize = 5;

    fn add(&mut self, seconds: f64) {
        if self.0.len() == Self::KEPT {
            self.0.pop_front();
        }
        self.0.push_back(seconds);
    }

    fn median(&self) -> Option<f64> {
        let mut t: Vec<f64> = self.0.iter().copied().collect();
        t.sort_by(f64::total_cmp);
        t.get(t.len().saturating_sub(1) / 2).copied()
    }
}

/// How long the parts of a step take, by the size of the batch.
#[derive(Debug, Default)]
pub struct StepTimes {
    by_size: HashMap<u32, Times>,
    /// Guess whenever possible: tests that must not depend on how fast a machine is.
    pub ignored: bool,
}

impl StepTimes {
    /// `sequences` rounded to a power of two.
    fn of(&mut self, sequences: usize) -> &mut Times {
        self.by_size.entry(sequences.max(1).ilog2()).or_default()
    }

    fn length(sequences: usize, guesses: usize) -> usize {
        (guesses.div_ceil(sequences.max(1)).max(1).ilog2() as usize).min(LENGTHS - 1)
    }

    /// The model took `seconds` for `sequences` that only decode, with so many
    /// guesses in all.
    pub fn took(&mut self, sequences: usize, guesses: usize, seconds: f64) {
        let t = self.of(sequences);
        if guesses == 0 {
            t.plain.add(seconds);
            t.since_plain = 0;
        } else {
            t.check[Self::length(sequences, guesses)].add(seconds);
            t.since_plain += 1;
        }
    }

    /// The small model took `seconds` to write `rounds` tokens for each sequence.
    pub fn wrote(&mut self, sequences: usize, rounds: usize, seconds: f64) {
        if rounds > 0 {
            self.of(sequences).round.add(seconds / rounds as f64);
        }
    }

    /// The way that likely gives most tokens per second; `None` unless it is
    /// clearly faster than a step without guesses.
    pub fn best(&mut self, sequences: usize, ways: &[Way]) -> Option<Way> {
        if self.ignored {
            return ways.iter().copied().filter(|w| w.guesses > 0).max_by(|a, b| a.right.total_cmp(&b.right));
        }
        let times = self.of(sequences);
        // Everything is compared with this, so it has to be known well and to
        // stay so.
        if times.plain.0.len() < Latest::KEPT || times.since_plain >= PLAIN_AGAIN {
            return None;
        }
        let plain = times.plain.median()?;
        let check: [Option<f64>; LENGTHS] = std::array::from_fn(|l| times.check[l].median());
        let round = times.round.median().unwrap_or(0.0);
        let n = sequences as f64;
        let mut best = (None, GAIN * n / plain);
        for &way in ways.iter().filter(|w| w.guesses > 0) {
            // What was not measured yet is taken to be fast, and so gets tried.
            let l = Self::length(sequences, way.guesses);
            let known = check[..=l].iter().rev().chain(&check[l + 1..]).find_map(|t| *t);
            let speed = (n + way.right) / (known.unwrap_or(plain) + way.rounds as f64 * round + way.reading);
            if speed > best.1 {
                best = (Some(way), speed);
            }
        }
        // Forget slowly, or a few slow steps would end a way for good.
        let used = best.0.map(|w| Self::length(sequences, w.guesses));
        for (_, t) in times.check.iter_mut().enumerate().filter(|(l, _)| Some(*l) != used) {
            t.0.iter_mut().for_each(|t| *t += 0.005 * (plain - *t));
        }
        if best.0.is_none_or(|w| w.rounds == 0) {
            times.round.0.iter_mut().for_each(|t| *t *= 0.998);
        }
        best.0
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
    fn the_fastest_way_on_this_device_is_used() {
        let repeats = |guesses, right| Way { source: Source::Repeats, guesses, rounds: 0, right, reading: 0.0 };
        let is = |w: Option<Way>| w.map(|w| w.source);
        let mut t = StepTimes::default();
        assert_eq!(is(t.best(8, &[repeats(32, 9.0)])), None, "nothing to compare with");
        t.took(8, 0, 0.5); // the first sets things up
        (0..4).for_each(|_| t.took(8, 0, 0.010));
        assert_eq!(is(t.best(8, &[repeats(32, 2.0)])), Some(Source::Repeats), "not tried");
        // A step of 8 with guesses takes a third longer: worth 2.7 more tokens.
        t.took(8, 32, 0.0133);
        assert_eq!(is(t.best(8, &[repeats(32, 1.0)])), None);
        assert_eq!(is(t.best(8, &[repeats(32, 5.0)])), Some(Source::Repeats));
        assert!((0..2000).any(|_| t.best(8, &[repeats(32, 1.0)]).is_some()), "never tried again");
        (0..PLAIN_AGAIN).for_each(|_| t.took(8, 32, 0.0133));
        assert_eq!(is(t.best(8, &[repeats(32, 32.0)])), None, "how long a step without guesses takes now");
    }

    /// Asks for as many tokens as pay, given how fast the small model is and
    /// how often it is right.
    #[test]
    fn a_small_model_writes_as_far_ahead_as_pays() {
        let rounds = |round: f64, rate: f64, reading: f64| {
            let mut t = StepTimes::default();
            (0..5).for_each(|_| t.took(1, 0, 0.018));
            (1..=16).for_each(|n| t.took(1, n, 0.020));
            t.wrote(1, 1, round);
            let d = Drafter { rate };
            let ways: Vec<_> = (1..=16).map(|n| Way { source: Source::Draft, guesses: n, rounds: n, right: d.expected(n), reading }).collect();
            t.best(1, &ways).map_or(0, |w| w.rounds)
        };
        assert_eq!(rounds(0.018, 0.9, 0.0), 0, "no faster than the model itself");
        assert_eq!(rounds(0.004, 0.3, 0.0), 0, "rarely right");
        assert_eq!(rounds(0.004, 0.7, 0.1), 0, "a long text to read for a short answer");
        let (some, more, most) = (rounds(0.004, 0.7, 0.0), rounds(0.004, 0.9, 0.0), rounds(0.0005, 0.99, 0.0));
        assert!(0 < some && some < more && more < most, "{some} {more} {most}");
    }

    #[test]
    fn expects_what_it_has_seen() {
        let (mut good, mut bad) = (Guesser::default(), Guesser::default());
        assert!((good.expected(2) - 0.39).abs() < 1e-9);
        (0..20).for_each(|_| good.learn(4, 4));
        (0..20).for_each(|_| bad.learn_unused(false));
        assert!(good.expected(8) > 7.0 && bad.expected(8) < 0.1);
        assert_eq!(expected(1.0, 5), 5.0);
        let mut d = Drafter::default();
        (0..20).for_each(|_| d.learn(3, 0));
        assert!(d.expected(1) < 0.1);
        (0..2000).for_each(|_| d.idle());
        assert!(d.expected(1) > 0.55, "asked again after a while");
    }
}
