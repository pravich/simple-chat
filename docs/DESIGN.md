# Design: a multi-provider chat client

Status: implemented on `feat/multi-provider-chat`, awaiting the owner's test before it is
merged into `main`.

## 1. Goal

One small program that holds a conversation with a large language model, remembers what
was said, and can be resumed later - against **any** of the providers its owner has a key
for, without a code change to add a provider and without a key for providers that are not
used.

Explicitly out of scope for now: tool calling, a GUI, a server, and any abstraction that
would need a second implementation of the request path.

## 2. Verified foundation

Every provider listed in the registry was probed on 2026-12-10 by sending a normal chat
request **without credentials** and reading the status code:

| Provider | Code | Meaning |
|---|---|---|
| OpenRouter, OpenAI, Anthropic, Hugging Face, DeepSeek, xAI, Mistral | 401 | route exists, credentials required |
| Google Gemini, Groq, Together | 400 / 403 | route exists; request or permission |
| any provider answering 404 | - | none did |

**Conclusion:** one OpenAI-compatible request path covers all of them. A provider is
therefore *data* (an entry in a registry), not a code branch. This is the single decision
that keeps the program small.

## 3. Decisions taken with the owner

| # | Decision |
|---|---|
| 1 | A user needs a key for **one** provider only. Asking for a provider with no key must say so plainly and name the variable to set - done in `config.resolve()`. |
| 2 | Design documents live in `docs/`. |
| 3 | `.env.example` is committed, the real `.env` is ignored, and `README.md` tells the user to copy one to the other. `--check-env` verifies the ignore rule. |
| 4 | Sessions default to `<project>/sessions/`, not `~/.config`. |
| 5 | First provider set: OpenRouter, OpenAI, Anthropic, Gemini, Hugging Face, Ollama. |
| 6 | git keeps the `sessions/` directory but not the files inside it; session format is JSON. |
| 7 | The package layout (`simple_chat/` with `main.py` as the entry point). |
| 8 | No pull request: the owner tests the branch and asks for the merge when satisfied. |
| 9 | **No default model for any provider.** The tool stops and prints the variable to set instead of quietly using one. This supersedes the earlier choice of falling back to a verified default for OpenRouter. |

## 4. Layout

| File | Role |
|---|---|
| `main.py` | The command. Puts the project on `sys.path` so it runs from any directory. Keeps the history of the single-file version it grew from. |
| `simple_chat/providers.py` | The registry. Data only, no logic. |
| `simple_chat/config.py` | `.env` parsing, precedence, provider/model/key resolution, `--check-env`. |
| `simple_chat/transport.py` | The one request path: payload, headers, streaming, retries, error text. |
| `simple_chat/session.py` | Session storage, the context guard, directory resolution. |
| `simple_chat/cli.py` | Argument parsing, the chat loop, the `/` commands. |
| `tests/` | Offline tests. |

`transport.py` never mentions a provider name. Anything provider-specific arrives as data
from the registry, which is what makes adding a provider a one-line change.

## 5. Configuration

Precedence, highest first:

1. command-line flag
2. real environment variable
3. `.env`
4. provider default in the registry

The file is read by a ~30-line parser that handles comments, quotes, `export`, and an
inline comment on an unquoted value. It deliberately does **not** expand `$VARIABLES` or
handle multi-line values: a half-implemented shell parser is worse than none.

The file is **not** copied into `os.environ`. `Env.get()` applies the order at lookup
time, so a value from the file is never mistaken for something the user exported, and a
test can control both layers.

Sending a real environment variable to the front is what lets a container or CI override
a checked-out `.env` without editing it.

### `.env` safety

A `.env` holding a real key must never be committed, and the failure is silent. So:

- `.gitignore` lists `.env`, and is **the first commit on the branch** - before the file
  could be created and swept up by a careless `git add .`.
- `main.py --check-env` runs `git check-ignore` and reports three states: ignored,
  not ignored, or "could not tell" (not a repository, no git, no file).
- The chat banner repeats the warning when `.env` exists but is not ignored.

## 6. The provider registry

| Field | Purpose |
|---|---|
| `base_url` | API root; `/chat/completions` is appended. |
| `key_env` | Accepted variable names, in priority order. The first set one wins. |
| `key_required` | False for a local server (Ollama). |
| `default_model` | An extension point, empty for every provider: a name that has not been verified against the owner's key may not exist, so the tool asks instead of guessing. |
| `extra_headers` | Headers only this provider wants. |
| `extra_body` | Body fields only this provider accepts. |
| `privacy_body` | Body fields that ask the provider not to retain the prompt. Applied unless `--allow-logging`. |
| `requires_max_tokens` | Provider rejects the request without it. |
| `supports_stream_usage` | Provider honours `stream_options.include_usage`. |
| `context_limit` | Provider-specific trim point; 0 means use the global default. |

## 7. What differs between providers, and how each difference is handled

This is the real content of the design. Every row is a way a "write it once" client
breaks if the difference is ignored.

| Difference | Naive client | Here |
|---|---|---|
| `provider: {data_collection: deny}` is **OpenRouter-only** | sends it everywhere; a strict provider answers 400 | lives in `privacy_body` on the OpenRouter entry, applied as a unit and dropped by `--allow-logging` |
| `HTTP-Referer` / `X-Title` are OpenRouter attribution headers | sends them everywhere | lives in `extra_headers` on that entry only |
| `stream_options.include_usage` is not universal | a strict provider answers 400 | sent per the provider flag; **and if a 400 names `stream_options`, the request is retried once without it** |
| Anthropic requires `max_tokens` | request rejected | `requires_max_tokens` sends 4096 and says so in the banner |
| Model ids differ (`vendor/model`, `org/model`, `claude-*`, `gemini-*`) | one string fits none | registry default, `SIMPLE_CHAT_MODEL`, `--model`, and `--list-models` to discover |
| A local server needs no credential | crashes on the missing key | `key_required=False`; `--key` still available for a client that insists on one |
| Content may arrive as blocks, not a string | `'list' object has no attribute` | non-streaming replies flatten content blocks to text |

## 8. Model selection without hardcoding

```
--model  >  SIMPLE_CHAT_MODEL  >  provider.default_model  >  a clear error
```

No model is baked into the code path, and **no default is shipped for any provider** - the
`default_model` field is the extension point and is empty everywhere. `--model` and the
file both override it, and when nothing resolves the program stops and prints the exact
variable to set, plus `--list-models` to discover names.

Why no default: a model id the key cannot reach, or one that has been retired, surfaces as
a confusing 404 - and quietly choosing a model on the owner's behalf hides a real decision.
The error message states this, so the requirement reads as a deliberate design choice
rather than a missing feature.

## 9. Sessions

Kept in `<project>/sessions/<name>.json` by default, resolved from the location of
`main.py`, not from the working directory.

Why not `~/.config`, which is the conventional place: the tool must survive being copied,
containerised, or run under a different account. A session inside the project travels
with it and needs no assumption about `HOME`. `SIMPLE_CHAT_SESSION_DIR` and
`--session-dir` move it.

Written **atomically** - a temporary file in the same directory, then `os.replace` - so an
interrupted write leaves the previous session intact rather than a truncated file.

If the directory cannot be written (a read-only checkout), the run continues in a
temporary directory and says where the sessions went, instead of failing.

The session records its provider and model. Continuing a thread started elsewhere is
allowed - the history is provider-agnostic - but the change is announced, because the
model name is not portable.

## 10. Failures and retries

- Retried: `429`, `500`, `502`, `503`, `504`, and connection errors. Exponential backoff,
  three attempts.
- Never retried: `400`, `401`, `403`, `404`. These are a mistake in the request or the
  configuration; retrying spends time and money to fail again.
- A `400` that names `stream_options` is the one exception: retried once without the field.
- Status codes are translated into sentences: `401` names the variable holding the key,
  `403` mentions permission or region, `404` mentions the model id, plus the provider's own
  message.
- A turn that fails is removed from the thread, so a retry never replays half an exchange.

## 11. The context guard, and what was learned from a live run

The guard trims the oldest *pair* of messages once a thread passes the limit, keeping the
system message, and keeps the stored thread in step with the trimmed view - otherwise a
later resume would replay turns the model never saw.

A characters-per-token estimate is only a guess: it cannot see the provider's chat
template or any prompt the provider injects. On a live run the estimate for a short thread
read 67 while the provider counted 1771 prompt tokens - a factor of 26. A guard built on
the raw estimate would therefore let a thread grow far past the model's real window.

So the guard learns: each turn compares the estimate it sent against the `prompt_tokens`
the API reports, keeps the largest gap as `overhead`, and adds it to every later estimate.
`/tokens` shows the learned overhead so the difference is visible rather than mysterious.

Architecturally the same rule applies to billing: the estimate is for the guard only, and
token counts and cost always come from the API's own usage numbers.

## 12. Tests

`python -m unittest discover -s tests -t .` - 87 tests, offline, no key. The fake opener
injected into `transport.chat()` exercises the streaming delta loop, the retry path, and
the error text without a network call. Covered: the `.env` parser, precedence, the
"provider cannot be used" message, key lookup by alternative variable names, forced
`max_tokens`, per-provider payloads, the context guard including learned overhead,
atomic session writes, and the read-only directory fallback.

Not covered by the suite, and therefore checked by hand: the live path against a real
provider. That was run for OpenRouter - one-shot, two turns in one process, the same
session resumed in a **new** process (the reply came back with the codeword from before),
provider switching, an unreachable local server, and `--providers`.

## 13. Deliberately deferred

- **Tool calling.** Some models cannot accept a `tools` payload at all, which is the
  reason this client talks to the API directly. Supporting it would need per-provider
  capability data and a tool-result path. The transport is shaped to grow one.
- **Encrypting sessions at rest.** The files hold conversations in plain text.
  Ignoring them in git is the mitigation for now.
- **Per-provider context sizes** are populated only for Ollama. A `/models` lookup could
  supply them where the provider reports a window.
- **A `--providers` check that probes keys against the network** instead of only checking
  that the variable is set.

## 14. Known limitations

- The context guard is an estimate plus a learned gap, not the provider's real count.
- `--list-models` depends on `GET /models`, which not every provider implements; the error
  is passed through rather than hidden.
- Session files are not portable between *models*: history moves, the model id does not.
- Adding an unsupported provider needs a new registry entry. A provider that is not
  OpenAI-compatible would need a second transport.
