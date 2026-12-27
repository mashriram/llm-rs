/* Asks a model a question it has to answer in JSON.
 *
 *   cargo build --release -p llm-ffi
 *   cc llm-ffi/examples/answer.c -Illm-ffi/include -Ltarget/release -lllm_ffi -o answer
 *   LD_LIBRARY_PATH=target/release ./answer MODEL [ADAPTER]
 */
#include <stdio.h>
#include "llm_rs.h"

static int failed(const char *what) {
    fprintf(stderr, "%s: %s\n", what, last_error());
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [ADAPTER]\n", argv[0]);
        return 2;
    }
    EngineConfig config = {.model_path = argv[1], .block_pool_size = 256};
    void *engine = create_engine(config);
    if (!engine) return failed("create_engine");

    RequestOptions request = default_request(engine,
        "<|im_start|>user\nName a city in France and its population.<|im_end|>\n<|im_start|>assistant\n");
    request.max_tokens = 100;
    request.temperature = 0;
    request.top_k = 20;
    request.repetition_penalty = 1.1f;
    request.rule_kind = LLM_RULE_JSON_SCHEMA;
    request.rule = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},"
                   "\"population\":{\"type\":\"integer\"}},\"required\":[\"city\",\"population\"],"
                   "\"additionalProperties\":false}";
    AdapterWeight adapter = {"mine", 1.0f};
    if (argc > 2) {
        if (!load_adapter(engine, adapter.name, argv[2])) return failed("load_adapter");
        request.adapters = &adapter;
        request.adapter_count = 1;
    }

    uint64_t id = send_request_with(engine, &request);
    if (id == LLM_INVALID_SEQ_ID) return failed("send_request_with");
    GenerationResult r;
    do {
        r = poll_token(engine, id);
        if (r.is_error) return failed("poll_token");
        if (r.text) fputs(r.text, stdout);
        fflush(stdout);
        free_string(r.text);
    } while (!r.is_eos);
    putchar('\n');
    destroy_engine(engine);
    return 0;
}
