use std::sync::Arc;
use axum::{
    body::Body,
    http::{self, Request, StatusCode},
};
use tower::ServiceExt; // for `oneshot` and `ready`
use serde_json::Value;

use llm_core::types::{BatchInput, BatchOutput, KvCacheConfig, KvDtype, ModelMeta, WeightDtype, TokenId, SampleParams};
use llm_core::backend::LlmBackend;
use llm_scheduler::engine::ServingEngine;
use llm_cli::{create_router, create_router_with_body_limit, AppState, ChatCompletionRequest, ChatMessage};
use anyhow::Result;

fn mock_meta(arch: &str) -> ModelMeta {
    ModelMeta {
        vocab_size: 32000,
        hidden_dim: 4096,
        n_layers: 2,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        intermediate_dim: 11008,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        weight_dtype: WeightDtype::F16,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        hidden_act: llm_core::types::HiddenAct::SiLU,
        no_rope_layers: vec![false; 2],
        has_vision_encoder: false,
        vision_hidden_dim: None,
        vision_patch_size: None,
        vision_image_size: None,
        vision_num_layers: None,
        vision_num_heads: None,
        vision_projection_dim: None,
        spatial_merge_size: None,
        is_deepstack_layers: None,
        projector_type: None,
        has_audio_encoder: false,
        audio_hidden_dim: None,
        audio_block_count: None,
        audio_embedding_length: None,
        audio_num_mel_bins: None,
        image_sizing: None,
        audio_token_count: None,
        audio_tokens_follow_length: false,
        image_off: None,
        audio_off: None,
        shared_kv_layers: None,
        sliding_window_pattern: None,
        sliding_window: None,
        key_length: None,
        key_length_swa: None,
        rope_theta_swa: None,
        final_logit_softcapping: None,
        is_gemma: arch == "gemma4",
        ple_dim: None,
        embed_scale: None,
        residual_scale: None,
        attention_scale: None,
        logit_scale: None,
        num_experts_per_tok: None,
        norm_topk_prob: true,
        arch: arch.to_string(),
        chat_template: None,
        eos_token_str: None,
        bos_token_str: None,
        add_bos_token: false,
        bos_token_id: None,
        traced_attention: Vec::new(),
    }
}

// Mock Backend for server testing
struct MockBackend;

impl LlmBackend for MockBackend {
    fn load_weights(&mut self, _path: &std::path::Path) -> Result<ModelMeta> {
        Ok(mock_meta("mock"))
    }

    fn forward_pass(&self, input: &BatchInput) -> Result<BatchOutput> {
        // Return mock token IDs (e.g. ASCII values of "Hello" or 42)
        let next_tokens = vec![2; input.seq_ids.len()]; // Return 2 (EOS) to finish immediately in one step
        Ok(BatchOutput {
            seq_ids: input.seq_ids.clone(),
            next_tokens,
            logits: None,
        })
    }

    fn sample(&self, _logits: &[f32], _params: &SampleParams, _token_history: &[TokenId]) -> Result<TokenId> {
        Ok(2)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        KvCacheConfig {
            n_layers: 2,
            n_kv_heads: 8,
            head_dim: 128,
            block_size: 4,
            dtype: KvDtype::F16,
        }
    }

    fn name(&self) -> &str {
        "mock"
    }
}

/// A tiny committed fixture, so these tests never depend on model files that
/// exist only on a developer machine (`models/` is gitignored) - they used to
/// pass locally and fail on every clean CI checkout.
fn tokenizer_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer.json")
}

fn build_state(arch: &str, max_tokens_limit: usize) -> Arc<AppState> {
    let backend = Box::new(MockBackend);
    let engine = Arc::new(ServingEngine::new(backend, 16));
    let tokenizer = Arc::new(llm_core::tokenizer::LlmTokenizer::from_file(tokenizer_path()).unwrap());
    Arc::new(AppState {
        engine,
        model_name: "mock-model".to_string(),
        tokenizer,
        meta: Arc::new(mock_meta(arch)),
        max_tokens_limit,
    })
}

#[tokio::test]
async fn test_chat_completions_non_streaming() {
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    let app = create_router(state);

    let req_body = ChatCompletionRequest {
        model: "mock-model".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }],
        stream: false,
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(10),
        max_completion_tokens: None,
        top_k: None,
        repetition_penalty: None,
        ignore_eos: false,
        stop: None,
        tools: None,
        tool_choice: None,
        adapters: None,
    };

    let response = app
        .oneshot(
            Request::builder()
                .method(http::Method::POST)
                .uri("/v1/chat/completions")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(json["model"], "mock-model");
    assert_eq!(json["object"], "chat.completion");
    assert!(json["choices"].is_array());
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
}

#[tokio::test]
async fn test_chat_completions_streaming() {
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    let app = create_router(state);

    let req_body = ChatCompletionRequest {
        model: "mock-model".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }],
        stream: true,
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(10),
        max_completion_tokens: None,
        top_k: None,
        repetition_penalty: None,
        ignore_eos: false,
        stop: None,
        tools: None,
        tool_choice: None,
        adapters: None,
    };

    let response = app
        .oneshot(
            Request::builder()
                .method(http::Method::POST)
                .uri("/v1/chat/completions")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
}

/// Fix #4: a client asking for more than the configured max_tokens ceiling
/// must get a clean 400, not have the request silently clamped or accepted.
#[tokio::test]
async fn test_max_tokens_over_limit_is_rejected() {
    let state = build_state("mock", 100);
    let app = create_router(state);

    let req_body = ChatCompletionRequest {
        model: "mock-model".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }],
        stream: false,
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(999_999_999),
        max_completion_tokens: None,
        top_k: None,
        repetition_penalty: None,
        ignore_eos: false,
        stop: None,
        tools: None,
        tool_choice: None,
        adapters: None,
    };

    let response = app
        .oneshot(
            Request::builder()
                .method(http::Method::POST)
                .uri("/v1/chat/completions")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert!(json["error"]["message"].as_str().unwrap().contains("max_tokens"));
}

/// Fix #4: request bodies larger than the configured cap must be rejected
/// rather than fully buffered into memory.
#[tokio::test]
async fn test_oversized_request_body_is_rejected() {
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    // Tiny cap so the test doesn't need to construct megabytes of payload.
    let app = create_router_with_body_limit(state, 64);

    let big_content = "x".repeat(10_000);
    let req_body = ChatCompletionRequest {
        model: "mock-model".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: big_content,
        }],
        stream: false,
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(10),
        max_completion_tokens: None,
        top_k: None,
        repetition_penalty: None,
        ignore_eos: false,
        stop: None,
        tools: None,
        tool_choice: None,
        adapters: None,
    };

    let response = app
        .oneshot(
            Request::builder()
                .method(http::Method::POST)
                .uri("/v1/chat/completions")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

/// Fix #7: a non-ChatML architecture (Gemma) must be rendered with its own
/// per-arch format, not the previously-hardcoded ChatML `<|im_start|>` tags.
#[test]
fn test_gemma_arch_uses_gemma_format_not_chatml() {
    let meta = mock_meta("gemma4");
    let messages = vec![ChatMessage { role: "user".to_string(), content: "hi".to_string() }];
    let rendered = llm_cli::render_prompt(&messages, &meta).unwrap();

    assert!(rendered.contains("<|turn>user"), "expected gemma4 turn format, got: {}", rendered);
    assert!(!rendered.contains("<|im_start|>"), "gemma4 must not use hardcoded ChatML format, got: {}", rendered);
}

/// Fix #7 (regression guard): a plain qwen/ChatML-style arch still renders
/// with the ChatML fallback format.
#[test]
fn test_qwen_arch_uses_chatml_format() {
    let meta = mock_meta("qwen2");
    let messages = vec![ChatMessage { role: "user".to_string(), content: "hi".to_string() }];
    let rendered = llm_cli::render_prompt(&messages, &meta).unwrap();
    assert!(rendered.contains("<|im_start|>user"), "expected ChatML format, got: {}", rendered);
}

#[tokio::test]
async fn test_ready_and_prometheus_metrics_endpoints() {
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    let app = llm_cli::create_router(state);

    let ready_resp = app
        .clone()
        .oneshot(Request::builder().uri("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(ready_resp.status(), StatusCode::OK);

    let metrics_resp = app
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(metrics_resp.into_body(), 65536).await.unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("llm_engine_alive 1"), "metrics={text}");
    assert!(text.contains("llm_kv_blocks_capacity"), "metrics={text}");
}

#[tokio::test]
async fn test_api_key_bearer_auth_enforced_on_v1() {
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    let app = llm_cli::create_router_with_config(
        state,
        llm_cli::ServerConfig {
            api_key: Some("secret-prod-key".to_string()),
            ..llm_cli::ServerConfig::default()
        },
    );

    // Missing auth header -> 401
    let unauth = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Valid Bearer token -> 200
    let ok = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(http::header::AUTHORIZATION, "Bearer secret-prod-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    // What the server is doing is as private as what it serves. A browser
    // sends the key as a password ("me:secret-prod-key").
    for path in ["/metrics", "/dashboard", "/dashboard/frame"] {
        for (sent, expected) in [
            (None, StatusCode::UNAUTHORIZED),
            (Some("Basic bWU6d3Jvbmc="), StatusCode::UNAUTHORIZED),
            (Some("Bearer secret-prod-key"), StatusCode::OK),
            (Some("Basic bWU6c2VjcmV0LXByb2Qta2V5"), StatusCode::OK),
        ] {
            let mut req = Request::builder().uri(path);
            if let Some(sent) = sent {
                req = req.header(http::header::AUTHORIZATION, sent);
            }
            let got = app.clone().oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(got.status(), expected, "{path} {sent:?}");
        }
    }

    // /health remains accessible for k8s probes without auth
    let health = app
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
}

#[test]
fn test_parse_tool_calls_qwen_and_gemma4_formats() {
    let qwen_out = "Sure!\n<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>";
    let (clean, calls) = llm_cli::parse_tool_calls(qwen_out, 42);
    assert_eq!(clean, "Sure!");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert!(calls[0].function.arguments.contains("Paris"));

    let gemma_out = "<|call:get_weather{\"city\":\"Tokyo\"}|>";
    let (clean_g, calls_g) = llm_cli::parse_tool_calls(gemma_out, 99);
    assert!(clean_g.is_empty());
    assert_eq!(calls_g.len(), 1);
    assert_eq!(calls_g[0].function.name, "get_weather");
    assert!(calls_g[0].function.arguments.contains("Tokyo"));
}

#[test]
fn test_openai_multimodal_array_content_deserialization() {
    let payload = r#"{
        "model": "gemma4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "text", "text": "Describe this image."}
                ]
            }
        ]
    }"#;
    let req: ChatCompletionRequest = serde_json::from_str(payload).unwrap();
    assert_eq!(req.messages.len(), 1);
    assert!(req.messages[0].content.contains(llm_cli::IMAGE_MARKER));
    assert!(req.messages[0].content.contains("Describe this image."));
}

/// Once adapters are served, a `model` that is neither the base model nor a
/// loaded adapter (e.g. one just unloaded) is refused, never silently
/// answered by the base model. Without adapters any name is accepted.
#[tokio::test]
async fn unknown_model_is_refused_only_when_serving_adapters() {
    let post = |model: &str| {
        Request::builder()
            .method(http::Method::POST)
            .uri("/v1/chat/completions")
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2})
                    .to_string(),
            ))
            .unwrap()
    };
    let state = build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT);
    let app = create_router(Arc::clone(&state));
    assert_eq!(app.clone().oneshot(post("anything")).await.unwrap().status(), StatusCode::OK);

    state.engine.enable_adapter_serving();
    let resp = app.clone().oneshot(post("gone-adapter")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "model_not_found");
    assert_eq!(app.oneshot(post("mock-model")).await.unwrap().status(), StatusCode::OK);
}

/// A request without messages is refused, and the dashboard and the new
/// metrics are served.
#[tokio::test]
async fn test_empty_messages_and_dashboard() {
    let app = create_router(build_state("mock", llm_cli::DEFAULT_MAX_TOKENS_LIMIT));
    let post = Request::builder()
        .method(http::Method::POST)
        .uri("/v1/chat/completions")
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"model":"m","messages":[],"max_tokens":5}"#))
        .unwrap();
    assert_eq!(app.clone().oneshot(post).await.unwrap().status(), StatusCode::BAD_REQUEST);
    for (uri, want) in [
        ("/dashboard", "llm-rs dashboard"),
        ("/dashboard/frame?cols=100&rows=30", "KV cache"),
        ("/metrics", "llm_time_to_first_token_seconds_bucket{le=\"+Inf\"} 0"),
        ("/metrics", "llm_info{model="),
    ] {
        let r = app.clone().oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK, "{uri}");
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains(want), "{uri} lacks {want}");
    }
}

async fn ask(app: &axum::Router, body: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(http::Method::POST)
        .uri("/v1/chat/completions")
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

/// The mock engine and its fields, with `extra` added to a small request.
async fn ask_with(app: &axum::Router, extra: Value) -> (StatusCode, String) {
    let mut body = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2});
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let (status, answer) = ask(app, body).await;
    (status, answer["error"]["message"].as_str().unwrap_or_default().to_string())
}

#[tokio::test]
async fn parameters_are_honoured_or_refused() {
    use serde_json::json;
    let app = create_router(build_state("mock", 10));
    for fine in [
        json!({}),
        json!({"n": 1, "frequency_penalty": 0, "presence_penalty": 0.0, "logit_bias": {}, "logprobs": false, "seed": 7, "user": "u"}),
        json!({"response_format": {"type": "text"}, "tool_choice": "auto", "stream": null, "temperature": null, "stop": null}),
        json!({"temperature": 0, "top_p": 1}),
        json!({"max_tokens": null}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}, {"role": "assistant", "content": null}]}),
    ] {
        assert_eq!(ask_with(&app, fine.clone()).await, (StatusCode::OK, String::new()), "{fine}");
    }
    for (bad, says) in [
        (json!({"n": 2}), "n=2"),
        (json!({"frequency_penalty": 0.5}), "frequency_penalty"),
        (json!({"logit_bias": {"5": 1}}), "logit_bias"),
        (json!({"logprobs": true}), "logprobs"),
        // This tokenizer does not say how its tokens are written.
        (json!({"response_format": {"type": "json_object"}}), "cannot be constrained"),
        (json!({"response_format": {"type": "json_object"}, "guided_regex": "a"}), "more than one way"),
        (json!({"response_format": {"type": "json_object"}, "tools": [{}]}), "tools"),
        (json!({"structured_outputs": {"structural_tag": "a"}}), "structural_tag"),
        (json!({"tool_choice": "required"}), "tool_choice"),
        (json!({"max_completion_tokens": 11}), "limit of 10"),
        (json!({"max_completion_tokens": 0}), "at least 1"),
        (json!({"temperature": -1}), "temperature"),
        (json!({"temperature": 1e39}), "temperature"),
        (json!({"top_p": 1.5}), "top_p"),
        (json!({"repetition_penalty": 0}), "repetition_penalty"),
        (json!({"stop": vec!["a"; 65]}), "stop"),
        (json!({"messages": [{"role": "user", "content": [{"type": "video_url"}]}]}), "video_url"),
        (json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]}), "text"),
        (json!({"messages": [{"role": "user", "content": 5}]}), "content"),
        (json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "UklGRg=="}}]}]}), "does not accept audio"),
    ] {
        let (status, message) = ask_with(&app, bad.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert!(message.contains(says), "{bad}: {message}");
    }
}

#[tokio::test]
async fn long_requests_get_past_the_body_limit_and_hit_the_context() {
    let app = create_router(build_state("mock", 100));
    // 3 MB: under this server's limit, over axum's own.
    let (status, answer) = ask(&app, serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "a ".repeat(1_500_000)}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // The pool of 16 blocks of 4 tokens holds less than the model's 2048.
    assert!(answer["error"]["message"].as_str().is_some_and(|m| m.contains("context window (64)")), "{answer}");
    let (status, _) = ask_with(&app, serde_json::json!({"max_tokens": 64})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_template_that_refuses_is_an_error() {
    let engine = Arc::new(ServingEngine::new(Box::new(MockBackend), 16));
    let tokenizer = Arc::new(llm_core::tokenizer::LlmTokenizer::from_file(tokenizer_path()).unwrap());
    let template = "{% if messages[0].role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{{ bos_token + messages[0].content }}";
    let meta = Arc::new(ModelMeta { chat_template: Some(template.to_string()), ..mock_meta("mock") });
    let app = create_router(Arc::new(AppState { engine, model_name: "m".to_string(), tokenizer, meta, max_tokens_limit: 10 }));
    assert_eq!(ask_with(&app, serde_json::json!({})).await.0, StatusCode::OK);
    let (status, message) = ask_with(&app, serde_json::json!({"messages": [{"role": "system", "content": "x"}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.contains("System role not supported"), "{message}");
}
