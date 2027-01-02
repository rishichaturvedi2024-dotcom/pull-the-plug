# Pull the Plug

[![tests](https://github.com/rishichaturvedi2024-dotcom/pull-the-plug/actions/workflows/tests.yml/badge.svg)](https://github.com/rishichaturvedi2024-dotcom/pull-the-plug/actions/workflows/tests.yml)

A chatbot on your own computer. Its language model is split over several programs or laptops. Kill one in the middle of a sentence, and the answer goes on, word for word the same.

![A chat with two answers. Worker 2 was unplugged in the middle of both, and a spare took over after 0.04 and 0.03 seconds. The first answer was checked: word for word the same.](docs/pictures/finished.png)

The small orange plugs in the text mark the spots where worker 2 was killed. These answers are short, so the pauses are too. The table below measures them after 300 tokens.

## What you can do with it

- **Chat.** It remembers the conversation. For the next question, the workers only read what is new: in one of my chats 20 tokens instead of 115.
- **Use cases.** Summarise a text, translate it, fix your writing, ask your own notes, or ask three questions at once.
- **Pull a plug at any moment, in all of them.** "Check the words" then writes the same answer again and compares every token.
- **How it works**, as a film of six steps with the times of your own last pull.
- **Graphs.** One shows every word on its way through the workers, while the answer is being written. One has every plug you ever pulled. And one shows the measurements below.
- **History.** Every chat is in one SQLite file on your computer. If the whole program is killed, it finishes the answer after the next start.

![The page that explains, step by step, how a spare takes over](docs/pictures/how-it-works.png)

![Graphs of one answer. Each block is a worker computing one word. Where worker 2 was unplugged, its spare read 6 tokens, and the next word came. Below, a line shows how many tokens the spare was behind.](docs/pictures/graphs.png)

## Results

Qwen2.5-0.5B-Instruct on a Windows computer without a graphics card. The middle one of three workers is killed after 300 tokens.

| | This project | Compared with | Change |
| --- | --- | --- | --- |
| Pause after a worker dies | 0.16 s | 0.93 s when the new worker first has to replay everything | **83% shorter** |
| | | 2.46 s when everything restarts | **94% shorter** |
| Extra traffic to keep a spare ready | 3.6 KB per token | 16.7 KB when the worker's memory is copied | **78% less** |
| Speed with 6 conversations | 14.9 tokens per second | 8.3 when the same workers take one at a time | **1.8 times as fast** |
| Memory of the largest program | 0.89 GB | 2.35 GB for the whole model in one program | **62% less** |

Of all measured runs that wrote text, 237 on Windows and 237 on Linux, **none wrote a different word** than the original library does without any failure.

These are medians of 3 runs. The three pauses with `follow` were between 0.15 and 0.28 s. The pause is the time the coordinator needs to notice the death, find the spare and bring it up to date. It was measured under good conditions: the killed worker is the one that the spare watches, the spare has caught up, and a killed program closes its connections, which is noticed at once. To save time, 292 of the 300 tokens were handed over together with the question. On Linux the changes are 86%, 94%, 78%, 1.75 times and 59%. The raw data is in [`bench/results`](bench/results) and all charts are in [`bench/pictures`](bench/pictures).

**A model three times as big** shows better what splitting is for. Qwen2.5-1.5B needs 6.3 GB in one program. Split over three workers, the largest program needs 1.9 GB (69% less), and the pause after a death is 0.20 s instead of 2.1 s with a replay (91% shorter). All 57 runs that finished wrote the right words. 3 of 66 broke off while workers were being connected or replaced, and I don't know why yet. Their errors are in [`failures.csv`](bench/results/windows-1.5B/failures.csv). The same test on Linux was stopped before it finished.

## How it works

```mermaid
flowchart LR
    Q[Question] --> C[Coordinator]
    C <-->|3.5 KB per token| W1[Worker 1<br>layers 1 to 8]
    C <-->|3.5 KB| W2[Worker 2<br>layers 9 to 16]
    C <-->|3.5 KB| W3[Worker 3<br>layers 17 to 24]
    C -->|the same input, 16 tokens at a time| S[Spare<br>layers 9 to 16]
    C --> L[(Log in memory)]
    C --> D[(Diary, SQLite)]
```

A worker builds up a memory of the conversation (the KV cache). When it dies, that memory is gone. But the coordinator wrote down every input it ever sent to that worker. Give the same inputs to another worker with the same layers, and it ends up with the same memory.

There are five ways to recover, so they can be compared:

| Method | What happens | Pause | Extra traffic |
| --- | --- | --- | --- |
| `restart` | every worker starts again | longest | none |
| `replay` | a new worker reads the log after the death | grows with the conversation | none |
| `spare` | a spare gets a copy of the worker's memory after each token | shortest | most |
| **`follow`** | a spare reads the log along with the worker, 16 tokens at a time | short | little |
| `auto` | like `replay` while a replay would be quick, then like `follow` | short enough | none for short conversations |

`follow` sends the inputs instead of the memory, because they are much smaller: 3.5 KB per token instead of 8 KB, and only once instead of twice. The spare has nothing else to do, so it can work out the memory itself. Databases do something similar and call it log shipping.

More about it:

- **A dead worker and a slow one look the same from outside.** A heartbeat on its own connection asks five times per second. One second of silence counts as dead.
- **A worker that was only asleep can come back.** Every message carries a run number, so its old answers are refused.
- **The coordinator can die too.** Every token is saved in an SQLite database before it is shown. After a restart, the answer is finished from the next word.
- **A chat goes on from memory.** A new turn starts with exactly the tokens that the workers have read already. The coordinator compares them, and sends only the rest.
- **Several conversations run like an assembly line.** While worker 3 has one, worker 2 works on the next.

![Three questions answered at the same time, all of them through the same failure](docs/pictures/three-answers.png)

## Try it

You need Python 3.13 and about 8 GB of memory. On Windows, double-click `start.bat`. It installs everything, downloads the model (1 GB) and opens the page. `start-1.5B.bat` does the same with Qwen2.5-1.5B, which needs about 9 GB of free memory.

By hand, or on Linux:

```
git clone https://github.com/rishichaturvedi2024-dotcom/pull-the-plug
cd pull-the-plug
python -m venv .venv
.venv\Scripts\activate              (Linux: source .venv/bin/activate)
pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir model
python -m web.server
```

Then open http://127.0.0.1:8000, ask something and pull a plug.

Without the web page, `python -m plug.demo` asks a question twice, kills a worker the second time and compares the words. Try `--freeze`, `--kill 0` or `--method replay`.

**On several laptops** in the same trusted network, every laptop needs this project and the same model. Here, yours has workers 1 and 3, the laptop 192.168.1.20 has worker 2, and the laptop 192.168.1.21 is the spare. Each command gets its own terminal:

```
yours           python -m plug.worker --model model --layers 0-7 --port 9101
192.168.1.20    python -m plug.worker --model model --layers 8-15 --port 9102 --host 0.0.0.0
yours           python -m plug.worker --model model --layers 16-23 --port 9103
192.168.1.21    python -m plug.worker --model model --idle --port 9104 --host 0.0.0.0
```

Then start the page on yours:

```
python -m web.server --workers 127.0.0.1:9101,192.168.1.20:9102,127.0.0.1:9103 --spare-addresses 192.168.1.21:9104
```

Without `--spare-addresses` nobody can take over, and the answer breaks off when a laptop is gone. Put the spare on a laptop of its own, because a spare on a laptop that fails is gone as well.

## How I checked it

`python -m pytest` starts real worker processes with a tiny random model, kills or freezes them at random moments, and compares every token with the original library. That includes deaths while the question is being read, two in a row, a replacement that dies during the recovery, and a killed coordinator. GitHub runs 100 random cases for one conversation and 100 for several, on Windows and Linux, with every push.

**Not only random moments, but every moment.** Luck can miss the one moment that matters. So [`tests/test_every_moment.py`](tests/test_every_moment.py) runs the real recovery code in a [pretend world](tests/simulation.py), where a message is a function call and a checksum takes the place of the model. There it breaks message 1, then message 2, and so on, and after that every pair of messages. Workers die, connections break, old messages arrive late, and the coordinator dies too. These are about 90,000 runs in a few minutes, and the words must be right in each one.

- It found a bug in a combination that the random kills don't try. A worker lost its connection for a moment and came back as the spare of another worker. If the coordinator crashed after that, the next one refused to start.
- To see that this test isn't blind, it takes safety rules out of the code on purpose, and has to notice every time.
- It only covers one conversation at a time. Several at once are tested with random kills.

The app itself is tested by clicking through it in a real browser, with pretend workers behind it: `pip install playwright`, `playwright install chromium`, `python -m pytest tests/test_browser.py`.

To repeat the measurements (about an hour):

```
python -m bench.run --model model --out bench/my-run
python -m bench.charts bench/my-run
```

The published measurements in `bench/results` stay as they are, and the page "Results" shows those. The experiment `sequential` is new and not published yet: there, all 300 tokens are written one by one, nobody waits for the spare, and a worker without a prepared spare dies too.

![Pause after a worker dies, for conversations of different lengths](bench/pictures/windows/pause.png)

![What has to be sent to keep a spare ready](bench/pictures/windows/traffic.png)

## Limits

- Qwen2.5-0.5B is a very small model. It writes fluent sentences, but it makes mistakes. Once it translated "water" as "coffee", and a summary turned 40 lakh into 40 million. The app keeps the model's words safe, and it can't make them right.
- This small model fits into one computer, and there you don't need to split it. Splitting is for models that don't fit. I used a small one so that hundreds of runs are possible.
- All programs together need 43% more memory than the library, because each one loads PyTorch. That was measured with three workers and no spare, after 8 tokens. A spare that reads along needs another 0.82 GB, as much as a worker (`python -m bench.memory --model model --split 3 --spares 1`, on my laptop).
- The short pause needs a worker that closes its connections. If a laptop freezes or its network is cut, noticing it takes 1.0 to 1.3 s more with the normal setting.
- On a very bad network, a healthy worker can be taken for a dead one. In a test where the connections dropped out again and again, that happened 3 times in 24 s on Windows and never on Linux. The words stayed right, but each false alarm costs a pause.
- A worker gets at most 120 seconds for one piece of work. After that it counts as stuck, even if it still answers.
- Normally only worker 2 has a spare that reads along. If another worker dies, the spare first has to load its layers and read the whole log. `python -m web.server --spares 3` gives every worker its own spare. Each spare needs 0.82 GB. On my laptop I pulled the plugs of workers 1, 3 and 2 during one answer. With one spare, the pauses were 0.24, 5.09 and 0.04 s. With three, they were 0.03, 0.03 and 0.04 s. That was one run each.
- After a death, the app starts a new spare while the answer goes on. That takes several seconds. If a second worker dies before the new spare is ready, the answer has to wait for a new program. I saw a pause of 8.9 s in such a case.
- For the speed test, each program could use one processor core, as if it were a laptop of its own. So the split model had more cores in total. It makes a single answer no faster.
- On a slow network it gets slow: with 50 ms delay each way, a token takes 3.5 times as long.
- The words stay the same because the most likely token always wins. The scores themselves change by up to 0.00005 after a recovery, since reading many tokens at once rounds differently. In these runs the best token was always at least 0.028 ahead. In theory, a closer tie could go the other way.
- There is no password and no encryption. Use it only in a network you trust.
- If the computer with the diary is lost for good, unfinished answers are lost too.

## What already existed

Splitting a model over home computers and replaying the inputs after a failure was done by [Petals](https://github.com/bigscience-workshop/petals). Copying the memory to a second machine is also a known method. Here I combined the two ideas (`follow`), let the program decide when it is worth it (`auto`), and measured all methods against each other under the same conditions.

## The files

| | |
| --- | --- |
| [`plug/`](plug) | the engine, one job per file |
| [`web/`](web) | the app in the browser and its server |
| [`bench/`](bench) | the experiments, and a fake bad network |
| [`tests/`](tests) | the tests |
| [`lessons/`](lessons) | four small steps from "write a sentence" to "split it and give it a memory" |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the parts work together, in detail |
| [`docs/PROJECT_GUIDE_ELI5.pdf`](docs/PROJECT_GUIDE_ELI5.pdf) | the whole project for beginners, with everyday comparisons |
