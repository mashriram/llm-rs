//! Front-end multimodal handling: request media extraction and placeholder
//! expansion. These run before a request reaches the engine, so every
//! failure here must be a per-request error (never a batch-wide one).

use llm_cli::{expand_media_placeholders, extract_request_media, IMAGE_MARKER};
use llm_core::media::MediaTokens;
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

fn images(tokens: &[usize]) -> MediaTokens {
    MediaTokens { images: tokens.to_vec(), audio: vec![] }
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
    let out = expand_media_placeholders(&format!("hi {IMAGE_MARKER} describe"), &tok, &images(&[5])).unwrap();
    assert_eq!(out, format!("hi <|image>{}<image|> describe", "<|image|>".repeat(5)));
}

#[test]
fn granite_style_pad_equal_to_marker_expands_once() {
    let tok = tokenizer_with(&["<image>"]);
    let out = expand_media_placeholders(&format!("{IMAGE_MARKER}\ndescribe"), &tok, &images(&[4])).unwrap();
    assert_eq!(out, format!("{}\ndescribe", "<image>".repeat(4)));
}

#[test]
fn marker_count_must_match_attachments() {
    let tok = tokenizer_with(&["<image>"]);
    assert!(expand_media_placeholders("describe", &tok, &images(&[4])).is_err());
    assert!(expand_media_placeholders(&format!("{IMAGE_MARKER} {IMAGE_MARKER}"), &tok, &images(&[4])).is_err());
}

#[test]
fn no_single_token_pad_is_an_error_not_a_string_fallback() {
    let tok = tokenizer_with(&[]);
    let err = expand_media_placeholders(IMAGE_MARKER, &tok, &images(&[4])).unwrap_err();
    assert!(err.to_string().contains("no single-token image placeholder"), "{err}");
}

#[test]
fn every_item_gets_a_run_of_its_own_length() {
    let tok = tokenizer_with(&["<|image|>"]);
    let out = expand_media_placeholders(&format!("{IMAGE_MARKER} hi {IMAGE_MARKER}"), &tok, &images(&[4, 6])).unwrap();
    assert_eq!(out, format!("{} hi {}", "<|image|>".repeat(4), "<|image|>".repeat(6)));
}

#[test]
fn model_without_encoder_rejects_media() {
    let meta: ModelMeta = llm_core::backend::DummyBackend::new().meta;
    let mut png = Vec::new();
    image::RgbImage::new(2, 2).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let media = MediaInputs { images: vec![MediaSource::Bytes(png.into())], audio: vec![] };
    let err = llm_core::media::inspect(&media, &meta, usize::MAX).unwrap_err().to_string();
    assert!(err.contains("does not accept image"), "{err}");
}

#[test]
fn text_about_image_and_audio_tags_is_only_text() {
    let tok = tokenizer_with(&["<|image_pad|>"]);
    let text = "what do <image> and <audio> do?";
    assert_eq!(expand_media_placeholders(text, &tok, &MediaTokens::default()).unwrap(), text);
    let out = expand_media_placeholders(&format!("{IMAGE_MARKER}{text}"), &tok, &images(&[2])).unwrap();
    assert_eq!(out, format!("<|image_pad|><|image_pad|>{text}"));
}
