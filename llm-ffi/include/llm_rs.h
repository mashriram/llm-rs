#ifndef LLM_RS_H
#define LLM_RS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** What send_request() and send_request_with() return on failure. 0 is a valid id. */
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
                           generation_config.json, else 40 and 1.0.
                           send_request_with() lets you choose them. */

/** One adapter of a blend. */
typedef struct {
    const char *name; /* The name given to load_adapter(). */
    float weight;     /* 1 is the adapter as trained. */
} AdapterWeight;

/** What the `rule` of a request is. */
enum {
    LLM_RULE_NONE = 0,        /* No rule. */
    LLM_RULE_JSON_SCHEMA = 1, /* A JSON Schema. */
    LLM_RULE_REGEX = 2,       /* A regular expression for the whole answer. */
    LLM_RULE_CHOICES = 3,     /* A JSON list of texts, e.g. ["yes","no"]. */
    LLM_RULE_GRAMMAR = 4      /* A grammar as llama.cpp writes them (GBNF). */
};

/** A request for send_request_with(). Always start from default_request(),
 *  which also sets `size`. Later versions may add fields at the end. */
typedef struct {
    size_t size;              /* Leave as it is. */
    const char *prompt;       /* As in ChatRequest. */
    size_t max_tokens;        /* 1 or more. */
    float temperature;        /* 0 or more; 0 always takes the likeliest token. */
    float top_p;              /* Above 0, at most 1. */
    size_t top_k;             /* 0: no limit. */
    float repetition_penalty; /* Above 0; 1: none. */
    bool ignore_eos;          /* Go on past the model's end tokens until
                                 max_tokens. Not together with a rule. */
    uint32_t rule_kind;       /* One of LLM_RULE_...: what `rule` is. */
    const char *rule;         /* What the answer has to look like. An answer
                                 that max_tokens cuts off may be incomplete. */
    const AdapterWeight *adapters; /* NULL and 0: the model without adapters. */
    size_t adapter_count;
} RequestOptions;

/** Single token result returned by poll_token(). */
typedef struct {
    uint32_t token;
    char *text;    /* UTF-8. Free it with free_string() if non-NULL. Empty while
                      a character that takes several tokens is incomplete. */
    bool is_eos;   /* The last result for this id, also after an error. */
    bool is_error; /* The answer did not end normally. */
} GenerationResult;

/** Why the last function that failed on the calling thread did so, in UTF-8;
 *  empty if none has. Valid until the next failure on this thread. Do not free
 *  it. The same text goes to stderr. */
const char *last_error(void);

/** Create a serving engine handle (returns NULL on failure). */
void *create_engine(EngineConfig config);

/** Enqueue a request. Returns its id, or LLM_INVALID_SEQ_ID on failure. */
uint64_t send_request(void *engine, ChatRequest request);

/** A request for `prompt` with the settings the model's makers recommend, at
 *  most 512 tokens, no rule and no adapter. Change what you like and give it to
 *  send_request_with(). Only the pointer to `prompt` is kept. */
RequestOptions default_request(void *engine, const char *prompt);

/** Enqueue a request. Returns its id, or LLM_INVALID_SEQ_ID on failure. The
 *  strings and the adapter list may be freed after the call. The first request
 *  with a rule takes about half a second longer. */
uint64_t send_request_with(void *engine, const RequestOptions *request);

/** Load a fine-tuning adapter (PEFT folder or GGUF file) for requests to name.
 *  Names: letters, digits, '.', '_' and '-', at most 64. Returns when it is
 *  loaded, false on failure. */
bool load_adapter(void *engine, const char *name, const char *path);

/** Unload an adapter. Returns false on failure, e.g. while a request uses it. */
bool unload_adapter(void *engine, const char *name);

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
