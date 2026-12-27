//! Reads grammars as llama.cpp writes them (GBNF) and rewrites them for
//! `llguidance`, which wants tokens (regular expressions) and rules apart.
//!
//! What does not contain itself becomes one regular expression, which is
//! exact. Between those, inside rules that do contain themselves, the longest
//! match wins, so a few unusual texts such a grammar allows are never written.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::fmt::Write;

/// Levels of nesting that are read.
const DEEPEST: usize = 100;
/// Rules are copied to where they are used.
const LONGEST: usize = 256 << 10;

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Name(String),
    Is,
    /// A regular expression for a text or a set of characters.
    Text(String),
    Open,
    Close,
    Or,
    Repeat(u32, Option<u32>),
}

#[derive(Debug)]
enum Node {
    Text(String),
    Rule(usize),
    All(Vec<Node>),
    Any(Vec<Node>),
    Repeat(Box<Node>, u32, Option<u32>),
}

fn letter(c: char) -> String {
    if c.is_ascii_alphanumeric() { c.to_string() } else { format!("\\x{{{:X}}}", c as u32) }
}

/// A regular expression that matches exactly this text.
pub(super) fn literal(text: impl Iterator<Item = char>) -> String {
    text.map(letter).collect()
}

struct Letters<'a> {
    rest: std::iter::Peekable<std::str::Chars<'a>>,
    line: usize,
}

impl Letters<'_> {
    fn next(&mut self) -> Option<char> {
        let c = self.rest.next();
        self.line += usize::from(c == Some('\n'));
        c
    }

    /// One character of a text or set, and whether it was written with a `\`.
    fn letter(&mut self) -> Result<(char, bool)> {
        let c = self.next().context("a text or set of characters does not end")?;
        if c != '\\' {
            return Ok((c, false));
        }
        let digits = match self.next().context("a text or set of characters does not end")? {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            'n' => return Ok(('\n', true)),
            'r' => return Ok(('\r', true)),
            't' => return Ok(('\t', true)),
            c @ ('\\' | '"' | '[' | ']' | '-' | '^' | '/') => return Ok((c, true)),
            c => bail!("unknown escape \\{c}"),
        };
        let hex: String = (0..digits).filter_map(|_| self.next()).collect();
        let code = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32);
        Ok((code.with_context(|| format!("\\ followed by {hex:?} is not a character"))?, true))
    }

    fn set(&mut self) -> Result<String> {
        let mut out = String::from("[");
        if self.rest.next_if_eq(&'^').is_some() {
            out.push('^');
        }
        let from = out.len();
        loop {
            let first = match self.letter()? {
                (']', false) => break,
                (c, _) => c,
            };
            out += &letter(first);
            let mut ahead = self.rest.clone();
            if ahead.next() == Some('-') && ahead.next().is_some_and(|c| c != ']') {
                self.next();
                let last = self.letter()?.0;
                ensure!(first <= last, "the range {first:?} to {last:?} is backwards");
                let _ = write!(out, "-{}", letter(last));
            }
        }
        ensure!(out.len() > from, "a set of characters is empty");
        Ok(out + "]")
    }

    fn number(&mut self) -> Result<Option<u32>> {
        let mut digits = String::new();
        while let Some(c) = self.rest.next_if(char::is_ascii_digit) {
            digits.push(c);
        }
        Ok(if digits.is_empty() { None } else { Some(digits.parse()?) })
    }

    fn times(&mut self) -> Result<Token> {
        let text = "a repetition looks like {2}, {2,} or {2,5}";
        let from = self.number()?;
        let to = match self.next() {
            Some('}') => from,
            Some(',') => {
                let to = self.number()?;
                ensure!(self.next() == Some('}'), text);
                to
            }
            _ => bail!(text),
        };
        ensure!((from.is_some() || to.is_some()) && to.is_none_or(|t| t >= from.unwrap_or(0)), text);
        Ok(Token::Repeat(from.unwrap_or(0), to))
    }

    fn token(&mut self) -> Result<Option<Token>> {
        loop {
            let Some(c) = self.next() else { return Ok(None) };
            return Ok(Some(match c {
                c if c.is_whitespace() => continue,
                '#' => {
                    while self.next().is_some_and(|c| c != '\n') {}
                    continue;
                }
                ':' => {
                    ensure!(self.next() == Some(':') && self.next() == Some('='), "expected ::=");
                    Token::Is
                }
                '"' => {
                    let mut text = String::new();
                    loop {
                        match self.letter()? {
                            ('"', false) => break Token::Text(text),
                            (c, _) => text += &letter(c),
                        }
                    }
                }
                '[' => Token::Text(self.set()?),
                '.' => Token::Text("[\\x{0}-\\x{10FFFF}]".to_string()),
                '(' => Token::Open,
                ')' => Token::Close,
                '|' => Token::Or,
                '*' => Token::Repeat(0, None),
                '+' => Token::Repeat(1, None),
                '?' => Token::Repeat(0, Some(1)),
                '{' => self.times()?,
                c if c.is_alphanumeric() || c == '_' || c == '-' => {
                    let mut name = c.to_string();
                    while let Some(c) = self.rest.next_if(|c| c.is_alphanumeric() || matches!(c, '_' | '-')) {
                        name.push(c);
                    }
                    Token::Name(name)
                }
                c => bail!("unexpected {c:?}"),
            }));
        }
    }
}

struct Reader {
    tokens: Vec<Token>,
    at: usize,
    names: HashMap<String, usize>,
}

impl Reader {
    fn any(&mut self, depth: usize) -> Result<Node> {
        ensure!(depth < DEEPEST, "parentheses are nested too deeply");
        let (mut any, mut all) = (Vec::new(), Vec::new());
        loop {
            match self.tokens.get(self.at) {
                // The name of the next rule.
                Some(Token::Name(_)) if self.tokens.get(self.at + 1) == Some(&Token::Is) => break,
                None | Some(Token::Close) => break,
                Some(Token::Is) => bail!("::= needs one name before it"),
                Some(Token::Or) => any.push(Node::All(std::mem::take(&mut all))),
                Some(Token::Text(t)) => all.push(Node::Text(t.clone())),
                Some(Token::Name(n)) => all.push(Node::Rule(*self.names.get(n).with_context(|| format!("the rule {n:?} is not defined"))?)),
                Some(Token::Open) => {
                    self.at += 1;
                    all.push(self.any(depth + 1)?);
                    ensure!(self.tokens.get(self.at) == Some(&Token::Close), "a parenthesis is not closed");
                }
                Some(&Token::Repeat(from, to)) => {
                    let what = all.pop().context("a repetition needs something before it")?;
                    all.push(Node::Repeat(Box::new(what), from, to));
                }
            }
            self.at += 1;
        }
        if any.is_empty() {
            return Ok(Node::All(all));
        }
        any.push(Node::All(all));
        Ok(Node::Any(any))
    }
}

#[derive(Clone)]
enum Kind {
    Unknown,
    Reading,
    /// Contains itself, or a rule that does.
    Recursive,
    Plain(String),
}

struct Writer<'a> {
    rules: &'a [Node],
    kinds: Vec<Kind>,
}

impl Writer<'_> {
    /// The regular expression for `node`, unless it holds a recursive rule.
    fn plain(&mut self, node: &Node, depth: usize) -> Result<Option<String>> {
        ensure!(depth < 4 * DEEPEST, "rules are nested too deeply");
        let all = |w: &mut Self, nodes: &[Node], between: &str| -> Result<Option<String>> {
            let mut out = Vec::new();
            // All of them, so that every rule gets its kind.
            for n in nodes {
                out.push(w.plain(n, depth + 1)?);
            }
            Ok(out.into_iter().collect::<Option<Vec<_>>>().map(|v| v.join(between)))
        };
        let text = match node {
            Node::Text(t) => Some(t.clone()),
            Node::All(nodes) => all(self, nodes, "")?,
            Node::Any(nodes) => all(self, nodes, "|")?.map(|t| format!("(?:{t})")),
            Node::Repeat(what, from, to) => {
                let to = to.map_or(String::new(), |t| t.to_string());
                self.plain(what, depth + 1)?.map(|t| if t.is_empty() { t } else { format!("(?:{t}){{{from},{to}}}") })
            }
            Node::Rule(i) => match &self.kinds[*i] {
                Kind::Plain(t) => Some(t.clone()),
                Kind::Reading | Kind::Recursive => None,
                Kind::Unknown => {
                    self.kinds[*i] = Kind::Reading;
                    let rules = self.rules;
                    let text = self.plain(&rules[*i], depth + 1)?;
                    self.kinds[*i] = text.clone().map_or(Kind::Recursive, Kind::Plain);
                    text
                }
            },
        };
        ensure!(text.as_ref().is_none_or(|t| t.len() <= super::LONGEST_EXPRESSION), "a part of the grammar is too large");
        Ok(text)
    }

    fn rule(&mut self, node: &Node, out: &mut String) -> Result<()> {
        if let Some(text) = self.plain(node, 0)? {
            // Nothing at all, or the text; the reader wants no empty tokens.
            let _ = if text.is_empty() { write!(out, "\"\"") } else { write!(out, "/{text}/") };
            return Ok(());
        }
        match node {
            Node::Text(_) => {}
            Node::Rule(i) => {
                let _ = write!(out, "r{i}");
            }
            Node::Any(nodes) => {
                out.push('(');
                for (i, n) in nodes.iter().enumerate() {
                    out.push_str(if i > 0 { " | " } else { "" });
                    self.rule(n, out)?;
                }
                out.push(')');
            }
            Node::Repeat(what, from, to) => {
                out.push('(');
                self.rule(what, out)?;
                let _ = match to {
                    Some(to) => write!(out, "){{{from},{to}}}"),
                    None => write!(out, "){{{from},}}"),
                };
            }
            // Plain neighbours together are one token.
            Node::All(nodes) => {
                let mut text = String::new();
                for n in nodes {
                    match self.plain(n, 0)? {
                        Some(t) => {
                            text += &t;
                            ensure!(text.len() <= super::LONGEST_EXPRESSION, "a part of the grammar is too large");
                        }
                        None => {
                            if !text.is_empty() {
                                let _ = write!(out, "/{}/ ", std::mem::take(&mut text));
                            }
                            self.rule(n, out)?;
                            out.push(' ');
                        }
                    }
                }
                if !text.is_empty() {
                    let _ = write!(out, "/{text}/");
                }
            }
        }
        ensure!(out.len() <= LONGEST, "the grammar is too large");
        Ok(())
    }
}

pub(super) fn to_lark(text: &str) -> Result<String> {
    let mut letters = Letters { rest: text.chars().peekable(), line: 1 };
    let mut tokens = Vec::new();
    while let Some(t) = letters.token().with_context(|| format!("line {} of the grammar", letters.line))? {
        tokens.push(t);
    }
    let mut names = HashMap::new();
    for pair in tokens.windows(2) {
        if let [Token::Name(n), Token::Is] = pair {
            let next = names.len();
            ensure!(names.insert(n.clone(), next).is_none(), "the rule {n:?} is defined twice");
        }
    }
    let root = *names.get("root").context("the grammar needs a rule named root")?;
    let mut reader = Reader { tokens, at: 0, names };
    let mut rules = Vec::new();
    while reader.at < reader.tokens.len() {
        let starts = matches!(reader.tokens[reader.at..], [Token::Name(_), Token::Is, ..]);
        ensure!(starts, "a rule looks like: name ::= ...");
        reader.at += 2;
        rules.push(reader.any(0)?);
        ensure!(reader.tokens.get(reader.at) != Some(&Token::Close), "a parenthesis is closed but was never opened");
    }
    let mut writer = Writer { kinds: vec![Kind::Unknown; rules.len()], rules: &rules };
    writer.plain(&Node::Rule(root), 0)?;
    let mut out = format!("start: r{root}\n");
    for (i, rule) in rules.iter().enumerate() {
        // Plain rules went into those that use them; unused ones are left out.
        if i == root || matches!(writer.kinds[i], Kind::Recursive) {
            let _ = write!(out, "r{i}: ");
            writer.rule(rule, &mut out)?;
            out.push('\n');
        }
    }
    Ok(out)
}
