#ifndef LLM_RS_H
#define LLM_RS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** What send_request() returns on failure. 0 is a valid id. */
#define LLM_INVALID_SEQ_ID UINT64_MAX

/** Configuration passed to create_engine(). */
typedef struct {
    const char *model_path;     /* GGUF file or Hugging Face folder. */
    const char *tokenizer_path; /* tokenizer.json, or a GGUF file with one inside.
                                   NULL: the one next to the model or inside it. */
    size_t block_pool_size;     /* KV cache size in blocks, e.g. 1024. */
    bool use_dummy;             /* No model: made-up tokens, to test your code.
                                   Without a tokenizer_path it takes no
                                   requests. */
} EngineConfig;

/** Per-request inference parameters passed to send_request(). */
typedef struct {
    const char *prompt; /* UTF-8, given to the model as it is. No chat template
                           is applied: for a chat model, write its turn markers
                           yourself. */
    float temperature;  /* 0 or more; 0 always takes the likeliest token. */
    float top_p;        /* Above 0, at most 1. */
    size_t max_tokens;  /* 1 or more. */
} ChatRequest;          /* Top-k and repetition penalty are those of the model's
                           generation_config.json, else 40 and 1.0. */

/** Single token result returned by poll_token(). */
typedef struct {
    uint32_t token;
    char *text;    /* UTF-8. Free it with free_string() if non-NULL. Empty while
                      a character that takes several tokens is incomplete. */
    bool is_eos;   /* The last result for this id, also after an error. */
    bool is_error; /* The answer did not end normally. */
} GenerationResult;

/** Create a serving engine handle (returns NULL on failure; the reason is
 *  printed to stderr). */
void *create_engine(EngineConfig config);

/** Enqueue a request. Returns its id, or LLM_INVALID_SEQ_ID on failure. */
uint64_t send_request(void *engine, ChatRequest request);

/** Cancel an in-flight request and free its KV blocks. A poll_token() call
 *  that waits for it returns with is_eos. */
void cancel_request(void *engine, uint64_t seq_id);

/** Block until the next token is ready for seq_id. Poll one id from one thread
 *  at a time. An id that is unknown, has ended or is being polled by another
 *  thread gives is_error. */
GenerationResult poll_token(void *engine, uint64_t seq_id);

/** Free a text string returned inside GenerationResult. */
void free_string(char *s);

/** Destroy an engine handle created by create_engine(). */
void destroy_engine(void *engine);

#ifdef __cplusplus
}
#endif

#endif /* LLM_RS_H */
