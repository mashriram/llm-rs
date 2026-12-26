# Problems and answers

**"architecture ... is not supported".** The engine does not know how this model
computes, and stops rather than give wrong answers. If it is a GGUF file, try the
model's Hugging Face version, which can often be traced. See [Models](models.md).

**"needs `python3` on the PATH with the packages torch ...".** The model has to be traced once with Python:
`pip install torch transformers safetensors`, then load it again.

**"the model is split ... files are missing".** All parts of a split GGUF model must
be in one folder under their original names.

**The model is slow.** Look for `GGUF partial offload` at the start: part of the model
did not fit on the GPU. Take a smaller version of the file or a shorter `--context`.

**The NVIDIA GPU is not used.** Run `llm devices`. The install script needs an RTX 30
series or newer GPU and driver 550 or newer. The `.deb`, `.rpm` and Arch packages, and
the Windows version, run on the processor.

**The page asks for a key.** Open the address `llm ui` prints; it contains the key.

**Status 400.** The message names the field that is not supported or out of range.

**Status 429.** Too many requests are waiting. Send it again later or raise
`--max-waiting`.

**`llm` starts another program.** Other programs use this name too, such as the Python
one. `which -a llm` lists them; llm-rs is the one in `~/.local/bin`.

Something else? [Report it](https://github.com/mashriram/llm-rs/issues) with the
command and its output. Leave out keys and private text.
