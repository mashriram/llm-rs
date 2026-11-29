#ifndef LLM_RS_H
#define LLM_RS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Configuration passed to create_engine(). */
typedef struct {
    const char *model_path;
    const char *tokenizer_path;
    size_t block_pool_size;
    bool use_dummy;
} EngineConfig;

/** Per-request inference parameters passed to send_request(). */
typedef struct {
    const char *prompt;
    float temperature;
    float top_p;
    size_t max_tokens;
} ChatRequest;

/** Single token result returned by poll_token(). */
typedef struct {
    uint32_t token;
    char *text;      /* Must be freed via free_string() if non-NULL. */
    bool is_eos;
    bool is_error;
} GenerationResult;

/** Create a serving engine handle (returns NULL on failure). */
void *create_engine(EngineConfig config);

/** Enqueue a chat request (returns 0 on failure, non-zero seq_id on success). */
uint64_t send_request(void *engine, ChatRequest request);

/** Cancel an in-flight request and immediately free its KV blocks. */
void cancel_request(void *engine, uint64_t seq_id);

/** Block until the next token is ready for seq_id. */
GenerationResult poll_token(void *engine, uint64_t seq_id);

/** Free a text string returned inside GenerationResult. */
void free_string(char *s);

/** Destroy an engine handle created by create_engine(). */
void destroy_engine(void *engine);

#ifdef __cplusplus
}
#endif

#endif /* LLM_RS_H */
