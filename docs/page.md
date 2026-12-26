# The page

`llm ui` opens a page for this computer only. Add `--open` to start the browser as
well.

## Chats

- Answers show the model's thinking apart from the answer, for models that think.
- Under each answer: try again, copy, edit, and go back to earlier versions.
- Settings hold the instructions, temperature, top-p, top-k, repetition penalty,
  answer length and fine-tuning adapters. They start from what the model's makers
  recommend.
- Chats are kept in one SQLite file on this computer (`llm chats list` shows them).

## Pictures and sound

Models marked `images` can see, and some, such as Gemma 4, can hear. Attach, paste
or drop files on the chat, or record your voice. Pictures are scaled to at most 2048
pixels, and sound is cut at 30 seconds, the longest a model takes.

## Models

Search Hugging Face, download, load, delete and measure speed. When loading you can
choose the device, context length, context precision, port, API key and whether
others on your network may use the model.

## The page and the command line do the same

| On the page | In a terminal |
|---|---|
| Search and download a model | `llm search`, `llm pull` |
| Load with device, context, context precision, port, API key, network sharing | `llm serve --cpu --context --kv-cache --port --api-key --host` |
| Delete a model, measure its speed | `llm rm`, `llm bench` |
| Instructions, temperature, top-p, top-k, repetition penalty, answer length | `llm chat` options, or the same fields of an API request |
| Attach images and sound, or record your voice | `llm run --image FILE --audio FILE`, `/image` and `/audio` in `llm chat` |
| Choose fine-tuning adapters and blend them | `llm chat --adapter legal=0.7 --adapter french=0.3`, also for `llm run`; `llm serve --lora NAME=PATH --blend mix=legal:0.7,french:0.3` |
| Saved chats | `llm chats list`, `show`, `rm` |
| Tools for models (MCP) | `llm tools list`, `add`, `on`, `off`, `rm` |
| Metrics, this computer | `llm dashboard`, `llm devices` |
