//! The tokenizer inside a GGUF file against the model's own `tokenizer.json`.
//!
//! `LLM_TOKENIZER_PAIRS="a.gguf=a/tokenizer.json,..."` names the pairs.

use llm_core::tokenizer::LlmTokenizer;

const TEXTS: &[&str] = &[
    "Hello world", " Hello  world ", "   leading", "trailing   ", "a\nb\n\nc\r\n\r\nd", "\t\tif x == 1:\n\t\t\treturn 'it''s'\n",
    "I'm you're WE'VE they'll He'D it's IT'S", "1 12 123 1234 1234567890 3.14159 1,000,000", "x1y22z333 v2.0.1-beta",
    "!!! ??? ... --- *** /// \\\\ <<>> [[]] {{}} (()) \"\" '' `` ~~ @@ ## $$ %% ^^ && || ==",
    "https://example.com/a/b?c=d&e=f#g user.name+tag@mail.org", "for (int i = 0; i < n; ++i) { a[i] += b[i]; } // done",
    "नमस्ते दुनिया, आप कैसे हैं?", "வணக்கம் உலகம்", "ನಮಸ್ಕಾರ ಪ್ರಪಂಚ", "你好，世界！今天天气怎么样？", "こんにちは世界。カタカナも", "안녕하세요 세계",
    "Привет, мир! Ёлка", "Γειά σου Κόσμε", "مرحبا بالعالم", "שלום עולם", "สวัสดีชาวโลก", "Xin chào thế giới", "Ünïcödé façade naïve ŁÓDŹ ﬁ Ⅷ ½ ²",
    "🚀 👩‍👩‍👧 🇮🇳 ❤️ ✅", "camelCaseWords HTTPServer snake_case_name kebab-case", "a\u{a0}b\u{200b}c\u{2009}d\u{3000}e", "\u{0}\u{1}\u{7f}",
    "∑∫√∞≈≠≤≥ αβγ → ← ⇒", "“quoted” ‘single’ — dash – en … dots", "Mixed中文English日本語123한국어", "\n", "\n\n\n", " ", "    ", "", "a", "é",
    "<table><tr><td>x</td></tr></table>", "Zürich's 1st café—open 24/7!", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "=================",
];

fn differences(gguf: &str, json: &str) -> Vec<String> {
    let ours = LlmTokenizer::from_file(gguf).expect(gguf);
    let theirs = LlmTokenizer::from_file(json).expect(json);
    let files = ["../README.md", "../PROGRESS.md", "src/tokenizer.rs", "../llm-cli/src/ui/page.html"];
    let files: Vec<String> = files.iter().map(|f| std::fs::read_to_string(f).expect(f)).collect();
    let mut texts: Vec<String> = TEXTS.iter().map(|t| t.to_string()).collect();
    texts.extend(files.iter().flat_map(|f| f.lines().map(str::to_string)));
    texts.extend(files);
    texts.push(TEXTS.join("\n"));
    let mut bad = Vec::new();
    for t in &texts {
        let (a, b) = (ours.encode(t, false).expect("ours"), theirs.encode(t, false).expect("theirs"));
        let at = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        if a != b {
            let show = |v: &[u32]| v[at.min(v.len())..].iter().take(4).map(|i| ours.decode(&[*i], false).unwrap_or_default()).collect::<Vec<_>>();
            bad.push(format!("encode {:?}: {:?} but {:?}", t.chars().take(50).collect::<String>(), show(&a), show(&b)));
        } else if ours.decode(&a, false).expect("ours") != theirs.decode(&b, false).expect("theirs") {
            bad.push(format!("decode {:?}", t.chars().take(50).collect::<String>()));
        }
    }
    let (mut a, mut b): (Vec<_>, Vec<_>) = (ours.special_ids(&[]).into_iter().collect(), theirs.special_ids(&[]).into_iter().collect());
    (a.sort(), b.sort());
    if a != b {
        let only = |x: &[u32], y: &[u32]| x.iter().filter(|i| !y.contains(i)).take(6).map(|i| ours.decode(&[*i], false).unwrap_or_default()).collect::<Vec<_>>();
        bad.push(format!("special: {} but {}; only ours {:?}, only theirs {:?}", a.len(), b.len(), only(&a, &b), only(&b, &a)));
    }
    println!("{} of {} texts differ: {gguf}", bad.len(), texts.len());
    bad
}

#[test]
fn a_gguf_tokenizer_equals_the_models_own() {
    let Ok(pairs) = std::env::var("LLM_TOKENIZER_PAIRS") else { return };
    let mut wrong = 0;
    for (gguf, json) in pairs.split(',').filter_map(|p| p.split_once('=')) {
        let bad = differences(gguf, json);
        bad.iter().take(6).for_each(|b| println!("   {b}"));
        wrong += usize::from(!bad.is_empty());
    }
    assert_eq!(wrong, 0, "models whose tokens differ");
}
