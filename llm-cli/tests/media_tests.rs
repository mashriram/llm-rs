//! Front-end multimodal handling: request media extraction and placeholder
//! expansion. These run before a request reaches the engine, so every
//! failure here must be a per-request error (never a batch-wide one).

use llm_cli::{expand_media_placeholders, extract_request_media};
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::{MediaInputs, MediaSource, ModelMeta};
use serde_json::json;

fn tokenizer_with(added: &[&str]) -> LlmTokenizer {
    let mut vocab = serde_json::Map::new();
    for (i, w) in ["[UNK]", "describe", "this", "hi"].iter().enumerate() {
        vocab.insert((*w).to_string(), json!(i));
    }
    let base = vocab.len();
    let added_tokens: Vec<_> = added
        .iter()
        .enumerate()
        .map(|(i, t)| {
            vocab.insert((*t).to_string(), json!(base + i));
            json!({"id": base + i, "content": t, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let tok = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added_tokens, "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
    });
    LlmTokenizer::from_str(&tok.to_string()).expect("fixture tokenizer")
}

fn meta_with(image_tokens: Option<usize>) -> ModelMeta {
    let mut m: ModelMeta = llm_core::backend::DummyBackend::new().meta;
    m.has_vision_encoder = true;
    m.image_token_count = image_tokens;
    m
}

#[test]
fn extracts_inline_base64_image_and_rejects_remote_urls() {
    // "AQID" = bytes [1, 2, 3]
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQID"}}
    ]}]});
    let media = extract_request_media(&body).unwrap();
    assert_eq!(media.images, vec![MediaSource::Bytes(vec![1u8, 2, 3].into())]);

    for url in ["https://example.com/cat.png", "file:///etc/passwd", "/etc/passwd"] {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}
        ]}]});
        let err = extract_request_media(&body).unwrap_err().to_string();
        assert!(err.contains("inline base64"), "{url}: {err}");
    }
}

#[test]
fn expands_marker_to_measured_run_with_wrappers() {
    let tok = tokenizer_with(&["<|image|>", "<|image>", "<image|>"]);
    let out = expand_media_placeholders("hi <image> describe", &tok, &meta_with(Some(5)), 1, 0).unwrap();
    assert_eq!(out, format!("hi <|image>{}<image|> describe", "<|image|>".repeat(5)));
}

#[test]
fn granite_style_pad_equal_to_marker_expands_once() {
    let tok = tokenizer_with(&["<image>"]);
    let out = expand_media_placeholders("<image>\ndescribe", &tok, &meta_with(Some(4)), 1, 0).unwrap();
    assert_eq!(out, format!("{}\ndescribe", "<image>".repeat(4)));
}

#[test]
fn marker_count_must_match_attachments() {
    let tok = tokenizer_with(&["<image>"]);
    let meta = meta_with(Some(4));
    assert!(expand_media_placeholders("describe", &tok, &meta, 1, 0).is_err());
    assert!(expand_media_placeholders("<image> <image>", &tok, &meta, 1, 0).is_err());
}

#[test]
fn no_single_token_pad_is_an_error_not_a_string_fallback() {
    let tok = tokenizer_with(&[]);
    let err = expand_media_placeholders("<image>", &tok, &meta_with(Some(4)), 1, 0).unwrap_err();
    assert!(err.to_string().contains("no single-token image placeholder"), "{err}");
}

#[test]
fn model_without_vision_encoder_rejects_images() {
    let tok = tokenizer_with(&["<image>"]);
    let err = expand_media_placeholders("<image>", &tok, &meta_with(None), 1, 0).unwrap_err();
    assert!(err.to_string().contains("does not accept image"), "{err}");
    let media = MediaInputs { images: vec![MediaSource::Bytes(vec![0u8].into())], audio: vec![] };
    assert!(llm_core::media::check_placeholders(&[1, 2, 3], &media, &meta_with(None)).is_err());
}
