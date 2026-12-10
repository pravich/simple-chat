# simple-chat

A small chat client for any OpenAI-compatible LLM provider. It remembers the
conversation, streams replies as they are written, and keeps each thread in a file you can
come back to later.

No dependencies beyond the Python standard library. Python 3.9+.

## Quick start

```bash
git clone git@github.com:pravich/simple-chat.git
cd simple-chat

cp .env.example .env          # then set ONE provider key and the model you want
python main.py --providers    # see which providers are usable right now
python main.py --check-env    # confirm .env is kept out of git

python main.py "what is a TCP handshake?"      # one answer, then exit
python main.py --chat                          # a conversation that is remembered
```

`.env` holds your real keys and is ignored by git. `.env.example` is the committed
template; copy it and fill in the key for the provider you want to use. **One key is
enough** - the others are optional. Asking for a provider you have no key for fails with
a message saying exactly that, and naming the variable to set.

A real environment variable always overrides the value in `.env`, so CI or a container
can override a checked-out file without editing it.

## Providers

| Provider | Key variable | Notes |
|---|---|---|
| `openrouter` | `OPENROUTER_API_KEY` | Routers to many models, including uncensored ones. Prompt retention is denied by default. |
| `openai` | `OPENAI_API_KEY` | Set the model in `.env` or with `--model`. |
| `anthropic` | `ANTHROPIC_API_KEY` | `max_tokens` is sent automatically (the API requires it). |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Either variable name works. |
| `huggingface` | `HF_TOKEN` or `HUGGINGFACE_API_KEY` | Model ids look like `org/model`. |
| `ollama` | *(none)* | A local server. Needs no key. |

```bash
python main.py --provider gemini --model <model-id> "hi"
python main.py --providers
python main.py --list-models anthropic        # what your key can reach
```

Every provider above speaks the same request shape at `POST <base_url>/chat/completions`.
That was verified by probing each endpoint without credentials: all answered 401, 403 or
400, and none answered 404. See `docs/DESIGN.md`.

Adding a provider is a single entry in `simple_chat/providers.py`; no other file changes.

## Using it

```bash
python main.py "one question"                 # one-shot; prints the reply
python main.py --chat                          # interactive, remembers the thread
python main.py --chat --session work           # a named thread
python main.py --chat --session work --system "You are a code reviewer."
python main.py --chat --model <other-model>    # switch model, keep the thread
python main.py --chat --reset                  # start that thread over
python main.py --stream "..."                  # stream in one-shot mode too
```

Commands inside the chat:

| Command | Effect |
|---|---|
| `/exit`, `/quit` | leave (the thread is saved) |
| `/reset` | forget the conversation, keep the system prompt |
| `/system <text>` | replace the system prompt, start a fresh thread |
| `/model <id>` | switch model, keep the thread |
| `/provider <name> [model]` | switch provider, keep the thread |
| `/history [n]` | show the last n turns |
| `/save` | write the session now |
| `/tokens` | token totals and estimated context use |
| `/help` | list the commands |

## Sessions

Each conversation is one JSON file. By default they live in `./sessions/`, inside the
project, so a copy of the project carries its history and nothing depends on `$HOME`.

```
sessions/
  default.json        # python main.py --chat
  work.json           # python main.py --chat --session work
```

Point it elsewhere with `SIMPLE_CHAT_SESSION_DIR` or `--session-dir`. If that location
cannot be written, the run continues in a temporary directory and says so.

`sessions/*` is ignored by git, but the directory itself is kept. Treat the files as
private: they hold the full conversation in plain text.

The context guard trims the oldest exchanges once a thread passes the estimated limit
(`SIMPLE_CHAT_CONTEXT_LIMIT`, or 4096 for Ollama). It learns the provider's real token
overhead from the usage numbers the API reports, so the estimate improves as you chat.

## Configuration

Everything lives in `.env` (`SIMPLE_CHAT_PROVIDER`, `SIMPLE_CHAT_MODEL`,
`SIMPLE_CHAT_BASE_URL`, `SIMPLE_CHAT_SESSION_DIR`, tuning values, and the provider keys).
`.env.example` documents every variable.

Precedence, highest first: command-line flag → real environment variable → `.env` → the
provider's default in the registry.

`SIMPLE_CHAT_MODEL` is **required**. No model is shipped as a default: a name that has not
been checked against your own key may no longer exist, and quietly choosing one would hide
the decision from you. The tool stops and says which variable to set instead.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The suite runs offline - the network is faked - and covers the `.env` parser, the
precedence order, the error messages, request building per provider, the streaming delta
loop, retries, session storage, and the context guard.

## Design

`docs/DESIGN.md` records the design: why one transport covers every provider, what
differs between providers and how each difference is handled, where sessions are kept and
why, and what is deliberately left for later.
