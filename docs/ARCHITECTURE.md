# Architecture

This is the agreement every file in the project follows. If code and this page disagree, one of them is a bug.

## Goal

Run one language model across several programs or laptops. When one dies in the middle of an answer, carry on and produce **exactly the same words** as if nothing had happened.

Accepted when:

1. The split model writes the same tokens as the library's own `generate` with the top score always chosen.
2. 100 out of 100 automatic kills at random moments give identical tokens. This includes kills during the question, a second kill straight after the first, and a kill during a recovery.
3. The same holds with several conversations running at once: one death, and every conversation still gets its own right words.
4. A frozen or disconnected worker (silent, but its connection still open) is noticed and replaced.
5. The coordinator itself can be killed at any moment. A new one finishes every unfinished answer with the same words.
6. A busy worker is not mistaken for a dead one.
7. Every number in the README comes from a file in `bench/results/`.

Left out on purpose: strangers on the internet (there is no password, so use your own network only), graphics cards, training.

## Words we use

| Word | Meaning |
|---|---|
| token | a piece of text, stored as an ID number |
| grid | a tensor of shape `[1, tokens, 896]`, one vector per token |
| shard | some of the model's layers, plus their memory |
| memory | the KV cache: keys and values saved for every token already read |
| stage | a position in the line of workers: stage 0 has the first layers |
| run | a number that goes up by one after every recovery |
| log | everything needed to rebuild a stage: all tokens, and every grid sent to each stage |

## Files and what each one does

| File | Job | Needs |
|---|---|---|
| `plug/loader.py` | read only the needed layers from the model file | fingerprint |
| `plug/fingerprint.py` | tell two models apart, without PyTorch | |
| `plug/shard.py` | run some layers and keep their memory | loader |
| `plug/wire.py` | send and receive a message with a grid in it | |
| `plug/worker.py` | one worker program: owns a shard, answers messages | shard, wire |
| `plug/heartbeat.py` | keep asking a worker "are you there?" | wire |
| `plug/log.py` | remember tokens and grids | |
| `plug/recover.py` | find a replacement and rebuild its memory | wire, log, spare |
| `plug/spare.py` | keep a spare worker nearly up to date | wire, log |
| `plug/diary.py` | save every conversation in a database | |
| `plug/coordinator.py` | run the conversation and pick each token | all of the above |
| `plug/line.py` | several conversations at once, like an assembly line | all of the above |
| `plug/local.py` | start, kill, freeze and wake workers on one laptop | worker |
| `plug/demo.py` | the command-line demo | coordinator, local |
| `plug/team.py` | the workers at their stages, the spares, and `emit`; the base of the next two | heartbeat, recover, spare |
| `plug/choose.py` | predict the pause and pick a recovery method | |
| `bench/badwifi.py` | sits in the middle and makes the network bad | |
| `bench/run.py`, `bench/charts.py` | experiments, results, charts | coordinator, local, badwifi, choose |
| `web/demo.py` | what the app does: owns the workers, answers, and keeps the log for the pages | coordinator, line, local, diary |
| `web/server.py`, `web/static/` | the web addresses, the command line, and the pages | demo, tasks, results |
| `web/tasks.py` | the prompts of the use cases, and finding the right notes | |

## Messages (`plug/wire.py`)

One message is:

1. 4 bytes, big-endian: how long the header is
2. the header, as JSON in UTF-8
3. the grid's raw numbers, if there is one: little-endian float32

The header always holds `type`, `shape` (or null) and `size` (bytes in the body, 0 if none). A header over 64 KB or a body over 512 MB is refused. We never use `pickle`, because opening a pickle from someone else can run their code.

```python
class Closed(ConnectionError)      # the other side is gone
def send(sock, header: dict, grid=None, alive=None) -> int          # bytes sent
def receive(sock, alive=None) -> tuple[dict, torch.Tensor | None]
def connect(address: tuple[str, int], timeout=3.0) -> socket.socket # sets TCP_NODELAY
```

`alive` is a function that returns False once a worker has been declared dead. Sockets use a short timeout (0.1 s) and check `alive()` between tries, raising `Closed` when it turns False. This is how a program that is waiting for a silent worker gets unstuck, and it works the same on Windows and Linux.

## Worker (`plug/worker.py`)

```
python -m plug.worker --model model --layers 8-15 --port 9102 [--host 127.0.0.1] [--threads N]
python -m plug.worker --model model --idle --port 9104        # a spare that holds no layers yet
```

It prints `ready PORT` when it can accept connections (`--port 0` picks a free port). Layer ranges on the command line include both ends: `8-15` is eight layers. Each connection is handled in its own thread, so a heartbeat is answered while the layers are busy.

| Coordinator sends | Worker answers |
|---|---|
| `hello` | `ready` with `layers` (`[first, last]` or null), `seen`, `run`, `model` (a fingerprint of the model files) |
| `load`, `layers: [first, last]` | `loaded`, `seconds` |
| `start`, `run` | `started` (memory is emptied, `run` is stored) |
| `run`, `run`, `position`, `want_memory`, `want_output` (true if missing) + grid | `result`, `run`, `position`, `seconds` + grid (no grid if `want_output` is false); then, if `want_memory`, a second message `memory`, `run`, `position` + grid |
| `memory`, `run`, `position` + grid | `stored`, `seen` |
| `ping`, `n` | `pong`, `n`, `busy` (seconds since the current work began, null if idle) |

`start`, `run` and `memory` also carry `layers`. A worker refuses them if it holds other layers, because a slow worker may still carry out an old `load` after it was given another job.

They also carry `owner`, a random name that each coordinator picks for itself. A worker obeys only its owner. Another coordinator can take it over with `start` and a higher `run`, and with nothing else, because `start` empties the memory. Without this, two coordinators with the same run number would continue each other's sentences.

A worker whose `model` differs from the coordinator's is refused. Two models can have the same shape, and then only the words would be wrong.

They may carry `talk` as well, the number of the conversation (0 if missing). A shard keeps a separate memory for every conversation. `forget`, `talk` drops one and is answered with `forgotten`.

`position` is how many tokens the shard should already have seen in that conversation. If it doesn't match, or `run` is older than the worker's, or the grid has the wrong shape, the worker answers `error` with a `reason` and changes nothing. A bad message must never crash a worker.

A `memory` grid has shape `[layers, 2, heads, new_tokens, head_size]`, where index 0 of the second axis is keys and 1 is values.

## Shard (`plug/shard.py`)

```python
class Shard:
    def __init__(self, model_path, first, last)       # both ends included
    seen: int                                         # tokens in memory
    def run(self, grid) -> grid                       # reads new tokens, extends memory
    def reset(self)
    def memory_since(self, position) -> grid          # the shape above
    def add_memory(self, grid)
```

`plug/loader.py` offers `load_config(path)`, `load_layers(path, first, last)` and `load_ends(path)`. The last one returns an object with `embed(ids) -> grid` and `scores(grid) -> 1-D tensor for the last token`. Weights become float32.

## Noticing a death (`plug/heartbeat.py`)

```python
class Heartbeat:
    def __init__(self, address, every=0.2, patience=1.0, on_beat=None)
    alive() -> bool
    reason: None | "closed" | "silent" | "lost" | "stuck"
    stop()
```

It uses its own connection and its own thread. A closed connection means dead at once (`closed`). No answer for `patience` seconds means dead (`silent`).

A worker can also answer every ping and still be of no use. If we wait for an answer, nothing arrives, and the worker says it is idle for `patience` seconds in a row, our work never reached it (`lost`). Receiving a big message counts as work, so a slow network is not mistaken for this. If nothing at all comes back for 120 seconds, the job is `stuck`. Both are treated like a death.

## Log (`plug/log.py`)

```python
class Log:
    def __init__(self, stages)
    tokens: list[int]
    def add(self, stage, grid)              # call BEFORE sending the grid
    def since(self, stage, position) -> grid  # everything sent to a stage from a position on
    def length(self, stage) -> int            # tokens logged for a stage
    def bytes(self) -> int
    def clear(self)
```

## Recovery (`plug/recover.py`)

There is one idea: **a replacement whose memory ends at token k needs the log from token k on.**

| Method | Replacement starts with | Who re-reads |
|---|---|---|
| `restart` | nothing | every stage re-reads the whole conversation |
| `replay` | nothing | only the replacement re-reads its log |
| `spare` | almost everything: it has been receiving the protected stage's new memory after each token | the replacement reads only the few tokens it is missing |
| `follow` | almost everything: it has been reading the protected stage's log itself, a batch of tokens at a time | the replacement reads only the tokens since its last batch |

`follow` is this project's own answer to a trade-off. `replay` costs nothing until a death, but the pause grows with the conversation. `spare` keeps the pause short, but moves a stage's new memory twice for every token: from the worker to us, and from us to the spare. `follow` sends the spare only what we already have in the log, once, in batches of `batch` tokens (16 unless told otherwise). Reading 16 tokens in one go costs the spare much less work than reading them one at a time. Databases do the same with their standby copies and call it log shipping.

Finding a replacement, in order:

1. the warm spare that protects this stage, if there is one
2. if only other stages have one: a spare that did not fail the last time, and if there is none, the warm spare of another stage. It has to load other layers and read the whole log
3. any address in the spares list that answers (it is told to `load` the layers). Workers that failed may be back
4. start a new local worker program

Step 2 comes before step 3 because of Windows, which takes half a second to say that nobody is there.

The log is replayed in one go. This is about seven times faster than repeating the original small steps, but the rounding differs slightly, so scores can move by a few hundred-thousandths. The top two scores are nearly always much further apart than that, so the words stay the same. The tests check this instead of assuming it.

**Who gets a warm spare.** `protect` is one stage, or a list of stages with the most important one first. One warm spare protects one stage. If there are fewer spares than stages in the list, the first ones in the list get them. After a death the list is gone through again, so a new spare goes where one is missing. The app passes all stages, the middle one first: with `--spares 1` only worker 2 is protected, and with `--spares 3` everybody is.

If the replacement dies too, try the next one. A dead worker's address goes to the end of the spares list, because it may come back. After each recovery `run` goes up by one, and anything carrying an older number is thrown away.

## Coordinator (`plug/coordinator.py`)

```python
class Coordinator:
    def __init__(self, model_path, workers, spares=(), method="replay", protect=1,
                 every=0.2, patience=1.0, on_event=None, start_local=None)
    def generate(self, ids: list[int], max_new=64, stop=True)   # yields token IDs
    def ask(self, question: str, max_new=128)                   # yields pieces of text
    pauses: list[dict]
    last_scores: torch.Tensor
    def close(self)
```

- `workers` and `spares` are lists of `(host, port)`. Workers are given in layer order, and the coordinator checks that their layers join up and cover the model. If a worker holds the layers of another stage, because an earlier coordinator gave it another job, it becomes a spare and its stage gets somebody else.
- `start_local` is a function `(first, last) -> (host, port)` used when no spare answers.
- `spares` is a public list. Another part of the program (the dashboard) may append an address to it while the coordinator runs.
- The top score always wins, so the same question always gives the same answer. The library's own `generate` applies this model's `repetition_penalty` of 1.1 unless told not to, so every comparison passes `do_sample=False, repetition_penalty=1.0`.
- `method` is `restart`, `replay`, `spare` or `follow`; `batch=16` is used by `follow`.
- `traffic()` returns the bytes sent and received so far as `{"stages": n, "spare": n}`: the ordinary work, and what keeping a spare ready costs on top (this includes the memory a worker sends us for the spare).
- `ask` uses the model's chat template and only yields whole characters (some characters are split over several tokens).

### The diary (`plug/diary.py`)

The log lives in the coordinator's memory and dies with it. The diary is an SQLite database file that survives. SQLite is part of Python and needs no server.

It only stores tokens, not grids. From the tokens everything else can be rebuilt: a new coordinator lets all stages read the question and the words written so far in one go, and continues with the next word.

```python
class Diary:                                  # a context manager; safe to use from several threads
    def __init__(self, path)
    def begin(self, question: str | None, ids: list[int], max_new: int, stop: bool, chat=None, title=None, model=None, batch=None) -> int   # its number
    def write(self, number, token)            # after every token, BEFORE it is shown to anybody
    def finish(self, number, stopped=False)
    def pause(self, number, event)            # a `recovered` event
    def unfinished(self) -> list[dict]        # number, question, ids, tokens, words, max_new, stop, model, batch
    def history(self, limit=50) -> list[dict] # newest first, with the words, tokens and pauses
    def pulls(self, limit=500) -> list[dict]  # the newest pulled plugs, oldest first
```

- `Coordinator(..., diary=None)` and `Line(..., diary=None)` write to it if there is one.
- `Coordinator.resume(entry)` continues an unfinished conversation. It yields only what is new. `Line` has `resume_many(entries)`.
- `model` is the fingerprint of the model that answered. The app only checks or finishes an answer of its own model. Older rows have none, so it leaves those alone.
- `batch` is the number of the first of several questions that were asked together. After a crash, the app finishes the newest batch by itself. Older answers stay unfinished, the page shows them as cut off, and a button finishes them. Nothing counts as finished only because it is old.
- `stopped` is 1 if somebody pressed Stop before the end.
- A database from an older version gets the new columns when it is opened. They stay empty in its old rows, and no old row is changed.
- A token is saved before it is shown. So nobody can have seen a word that is missing after a crash.
- The file uses SQLite's write-ahead log, so a crash in the middle of a write can't damage it.
- Two programs may share one file. A conversation is claimed by the program that writes it, and `unfinished()` leaves out those whose program still runs. It claims the ones it returns.

### Method `auto`

`auto` is `follow` that waits until it is worth it. The spare has the layers loaded from the start, but it begins to read only when the pause that a replay would cause right now is longer than `longest_pause` (0.5 s unless told otherwise). The prediction uses this machine's own speed: the seconds per token that the protected stage needed to read this question in one go. Short conversations then cost no extra traffic at all, and long ones still get a short pause.

### Events

`on_event` is called with a dictionary. Every event has `type` and `time` (seconds, `time.time()`).

| `type` | Other keys |
|---|---|
| `ready` | `stages: [{stage, layers, address}]`, `spares: [address]`, `method`, `protect` |
| `warm` | `stage`, `address`: this spare has the layers of this stage now, and gets ready |
| `question` | `text`, `tokens` |
| `token` | `n`, `id`, `text` (null when `generate` is used directly), `ms`, `hops` |
| `followed` | `stage`, `talk`, `tokens`, `until`, `began`, `ms`: a spare has read so many tokens of the log, up to this position |
| `beat` | `stage`, `ms` |
| `dead` | `stage`, `address`, `reason` (`closed`, `silent`, `lost` or `stuck`) |
| `recovered` | `stage`, `address`, `method`, `run`, `replayed` (tokens), `seconds: {notice, find, replay, total}` |
| `done` | `tokens`, `seconds` |
| `error` | `text` |

`hops` are the visits of this token to the stages: `{stage, began, ms, work}`. `ms` is the time from sending to the answer, and `work` is how long the worker says it was computing, so the rest was spent on the way. If the worker died, `work` is null and `ms` holds the whole recovery. The flight recorder in the app draws them.

`dead` is sent as soon as the heartbeat notices, even if that stage isn't needed yet. `pauses` keeps the `recovered` events. `notice` is the time from the last useful progress to the moment the death was noticed.

### Extra events from `web/demo.py`

`loading`, `free`, `asked` (`questions`), `switching`, `pulled`, `compared` (`same`, and `clean`: nobody interrupted the answer that it was compared with), `deleted` (`turns`) and `spare`. They are for the page only. `POST /ask` takes one question and `POST /ask-many` two to four. `beat` is not passed on, because there are too many.

## Several conversations at once (`plug/line.py`)

With one conversation, only one worker is busy at any moment and the others wait. `Line` works like an assembly line: while worker 3 has conversation A, worker 2 can have B and worker 1 can have C.

```python
class Line:
    def __init__(self, model_path, workers, spares=(), method="follow", protect=1, batch=16,
                 every=0.2, patience=1.0, on_event=None, start_local=None)
    def generate_many(self, questions: list[list[int]], max_new=64, stop=True) -> list[list[int]]
    def ask_many(self, questions: list[str], max_new=128)   # yields (which question, piece of text)
    pauses: list[dict]
    def traffic(self) -> dict
    def close(self)
```

- One thread per stage, and one queue in front of each. A stage's thread takes a job, sends it to its worker, waits for the result and puts it in the next stage's queue. After the last stage, the next token is picked and goes back to the first queue.
- So each connection is used by one thread only, and there is nothing to lock around it.
- When a worker dies, its own stage's thread recovers it, for **every** conversation. The other stages carry on with whatever is in their queues.
- Methods are `replay` and `follow`. Each conversation has its own log.
- Its events are the coordinator's, with an extra key `talk` on `question`, `token` and `done`.
- The words of every conversation must be exactly what it would have got alone.

## Chats and pages

**User story.** I talk to a model on my own laptop. I can pull a plug at any moment, in any chat, and the answer still gets finished with the same words. I can also use it for small jobs without thinking of a prompt.

**Turns.** A chat is a list of turns, and a turn is one question with its answer. Every turn is a row in the diary, with the number of its chat.

```python
Team.new_turn(question, max_new, turns=(), longest=3000, title=None) -> entry    # `turns` come from diary.chat()
Coordinator.resume(entry)      # writes the answer, for a new entry as well as for one that was cut off
Coordinator.again(turn)        # the same answer once more, not saved, to compare the words
```

- The tokens of a new turn are the tokens of the last one, then its answer, then the new question. So they begin with exactly what the workers have read already, and **only the new part is read**. `Coordinator` checks this token by token. If anything differs, it starts from nothing.
- If a chat gets longer than `longest` tokens, the oldest turns are left out and the rest is read again. The event `asked` then says how many were `dropped`.
- A turn can have a `title`, a short text to show instead of the full prompt.
- A `recovered` event is saved with `at`, the number of tokens the answer had at that moment.

**Server.**

| Address | What it does |
|---|---|
| `POST /ask` `question`, `chat` (or none) | the next turn of a chat, or a new chat |
| `POST /task/NAME` | builds the prompt for a use case (`web/tasks.py`) and starts a chat with it |
| `POST /ask-many` `questions` | two to four new chats at once |
| `POST /stop` | ends the answer. What was written stays |
| `POST /check/TURN` | writes the same answer again without saving it, and sends `compared` |
| `POST /finish/TURN` | writes the rest of an answer that was cut off |
| `GET /chats`, `GET /chats/N`, `DELETE /chats/N` | the diary |
| `GET /pulls` | the newest 500 pulled plugs of all chats, oldest first: `stage`, `method`, `replayed`, `seconds` |
| `GET /results` | the numbers in `bench/results`, for the charts |

Every `question`, `token`, `done` and `compared` event carries `turn`, its number in the diary. `asked` lists them as `turns`.

The server keeps all events in a list, and each page remembers how many it has seen. So an event never changes its place. Words that are older than the last answer, and everything from a deleted chat, are replaced by an empty event that is never sent.

Only one job runs at a time. `in_background()` gives it out under a lock and notes its chat, and deleting a chat takes the same lock. So a question and a delete for one chat can't both succeed.

**Pages** (`web/static`, plain JavaScript modules): `#/chat/N`, `#/use/NAME`, `#/how`, `#/history`, and the three tabs of "Graphs": `#/results` (the measurements), `#/recorder` (the newest answer, word by word) and `#/pulls` (every plug that was pulled here). The wall with the plugs is next to all of them.

**Graphs** (`charts.js` has what they share). Each one is an SVG with one vertical axis. Pointing, tapping or the arrow keys tell the values of one place in the line below it. The graphs of a running answer are drawn again at most twice a second, because the processor is busy with the model.

**Edge cases.** Nothing typed; text too long (the page says how long it may be); question during an answer; stop before the first word; plug pulled during a check; the program killed in the middle of a chat; a chat deleted while it is being written (refused); a database from before there were chats (each answer becomes a chat of its own).

## Local cluster (`plug/local.py`)

```python
class LocalCluster:                                  # a context manager
    def __init__(self, model_path, stages=3, spares=1, threads=None)
    workers, spares: list[(host, port)]
    def start_worker(self, first, last) -> (host, port)   # fits Coordinator.start_local
    def start_spare(self) -> (host, port)                 # an idle worker, for the next death
    def kill(self, address)      # gone at once, connection closes
    def freeze(self, address)    # silent, connection stays open
    def wake(self, address)
```

In a Windows virtual environment `python.exe` is only a small launcher that starts the real Python as a child, so kill, freeze and wake act on the program and all its children.

A new worker has 180 seconds to print its line `ready PORT`. Then it is stopped and counts as failed, so a silent program can't block a recovery.

Layers are shared out as evenly as possible. It must work on Windows and Linux, and never leave programs running after it closes.

## House rules

- Written so a second-year student can read it: short functions, plain names, comments that say why.
- Only PyTorch, Transformers, safetensors, numpy, psutil, FastAPI, uvicorn, websockets, matplotlib and pytest.
- `torch==2.16.0`, `transformers==5.27.1`. In this version a decoder layer takes `cache=`, not `past_key_values=`.
- Windows is the main target. No `SIGKILL`, no `fork`, no Unix-only paths. Printing model text must not crash a Windows console.
