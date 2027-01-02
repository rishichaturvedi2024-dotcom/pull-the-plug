"""Save every conversation in a database, so that even the coordinator may die.

The log in log.py can rebuild any worker, but it lives in the coordinator's
memory. The diary is a file on disk. It only holds tokens and no grids, because
the grids can be made again: let all stages read the question and the words
written so far, and go on with the next word.

The file is an SQLite database. SQLite is part of Python and needs no server.
You can look inside with:  python -m sqlite3 diary.db "select * from conversations"
"""

import json
import sqlite3
import threading
import time

import psutil

TABLES = """
CREATE TABLE IF NOT EXISTS conversations (
    number INTEGER PRIMARY KEY, started REAL, finished REAL,
    question TEXT, ids TEXT, max_new INTEGER, stop INTEGER, chat INTEGER, title TEXT,
    model TEXT, batch INTEGER, stopped INTEGER
);
CREATE TABLE IF NOT EXISTS tokens (
    conversation INTEGER, n INTEGER, token INTEGER, text TEXT, PRIMARY KEY (conversation, n)
);
CREATE TABLE IF NOT EXISTS pauses (conversation INTEGER, event TEXT);
CREATE TABLE IF NOT EXISTS claims (conversation INTEGER PRIMARY KEY, program TEXT);
"""
# An older database lacks some of these. They are added, and stay empty in its old rows.
NEWER_COLUMNS = {"chat": "INTEGER", "title": "TEXT", "model": "TEXT", "batch": "INTEGER", "stopped": "INTEGER"}


class Diary:
    """Safe to use from several threads.

    There is one rule for that: one connection, and one lock around it.
    Whoever wants to read or write waits for its turn, so nobody ever sees
    half of somebody else's work.

    Two programs may also share one file. Each conversation is claimed by the
    program that writes it, and nobody else touches it while that one runs.
    """

    def __init__(self, path):
        self.lock = threading.Lock()
        self.program = name_of(psutil.Process())
        self.counts = {}  # conversation number -> how many tokens it has
        # Python normally lets only one thread use a connection. We may turn
        # that off, because our lock does the same job.
        self.database = sqlite3.connect(path, check_same_thread=False)
        # With a write-ahead log, SQLite first writes down what it is going to
        # change. After a crash it finishes that or throws it away, so the
        # file is never half changed.
        self.database.execute("PRAGMA journal_mode = WAL")
        self.database.executescript(TABLES)
        existing = {column[1] for column in self.database.execute("PRAGMA table_info(conversations)")}
        for name, kind in NEWER_COLUMNS.items():
            if name not in existing:
                try:
                    self.database.execute(f"ALTER TABLE conversations ADD COLUMN {name} {kind}")
                except sqlite3.OperationalError as problem:
                    if "duplicate column" not in str(problem):  # if it is, another program did it just now
                        raise

    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self.close()

    def close(self):
        with self.lock:
            self.database.close()

    def begin(self, question, ids, max_new, stop, chat=None, title=None, model=None, batch=None):
        """A question and its answer, which is still empty. Returns its number.

        `chat` is the number of the chat that it belongs to. Without it, a new chat begins, and
        that gets the number of its first question. `model` is the fingerprint of the model that
        answers, because another one would write other words. `batch` is the number of the first of
        several questions that were asked together.
        """
        row = (time.time(), question, json.dumps(list(ids)), max_new, stop, chat, title, model, batch)
        with self.lock, self.database:  # both changes, or none
            number = self.database.execute(
                "INSERT INTO conversations (started, question, ids, max_new, stop, chat, title, model, batch) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row).lastrowid
            self.database.execute("INSERT INTO claims VALUES (?, ?)", (number, self.program))
            self.counts[number] = 0
        return number

    def write(self, number, token, text=None):
        """Save one token. Call this BEFORE anybody sees it, or a crash could make a word disappear."""
        # A token's place is part of the table's key. If another program wrote
        # this place already, we get an error, and not one word twice.
        with self.lock, self.database:
            place = self.counts[number]
            self.database.execute("INSERT INTO tokens VALUES (?, ?, ?, ?)", (number, place, token, text))
            self.counts[number] = place + 1

    def finish(self, number, stopped=False):
        """Nothing more will be written here. `stopped` means that somebody did not want the rest."""
        self._change("UPDATE conversations SET finished = ?, stopped = ? WHERE number = ?",
                     (time.time(), int(stopped), number))

    def pause(self, number, event):
        """Remember a `recovered` event, and how many tokens the answer had at that moment."""
        event = {**event, "at": self.counts.get(number, 0)}
        self._change("INSERT INTO pauses VALUES (?, ?)", (number, json.dumps(event)))

    def chats(self, limit=200):
        """All chats, the ones used last first: number, title, started, turns and plugs pulled.

        `tokens` is the length of all its answers, and `marks` are the places where a plug was pulled.
        """
        pulled = {}
        for number, event in self._look_up("SELECT conversation, event FROM pauses"):
            pulled.setdefault(number, []).append(json.loads(event).get("at", 0))
        rows = self._look_up(
            "SELECT COALESCE(chat, number), COALESCE(title, question), started, "
            "number, (SELECT COUNT(*) FROM tokens WHERE conversation = number) "
            "FROM conversations WHERE question IS NOT NULL ORDER BY number")
        chats = {}
        for number, title, started, turn, tokens in rows:
            # The first turn gives the chat its title.
            chat = chats.setdefault(number, {"number": number, "title": title, "turns": 0, "pulls": 0,
                                             "tokens": 0, "marks": []})
            chat["turns"] += 1
            marks = pulled.get(turn, [])
            chat["pulls"] += len(marks)
            chat["marks"] += [chat["tokens"] + at for at in marks]
            chat["tokens"] += tokens
            chat["started"] = started
        return sorted(chats.values(), key=lambda chat: chat["started"], reverse=True)[:limit]

    def pulls(self, limit=500):
        """The newest pulled plugs of all chats, oldest first. A crash of the whole program is not one."""
        rows = self._look_up("SELECT event FROM pauses ORDER BY rowid DESC LIMIT ?", (limit,))
        events = [json.loads(event) for (event,) in reversed(rows)]
        return [{"stage": event["stage"], "method": event.get("method", ""), "replayed": event.get("replayed", 0),
                 "seconds": event["seconds"]["total"]} for event in events if event.get("type") != "crash"]

    def chat(self, number):
        """All turns of a chat, oldest first. An empty list if there is no such chat."""
        return [self.turn(each) for (each,) in self._look_up(
            "SELECT number FROM conversations WHERE COALESCE(chat, number) = ? AND question IS NOT NULL "
            "ORDER BY number", (number,))]

    def turn(self, number):
        """One question with its answer. None if it isn't there."""
        rows = self._look_up("SELECT COALESCE(chat, number), started, finished, question, title, ids, max_new, model, "
                             "COALESCE(stopped, 0) FROM conversations WHERE number = ?", (number,))
        if not rows:
            return None
        names = ("chat", "started", "finished", "question", "title", "ids", "max_new", "model", "stopped")
        turn = {"number": number, **dict(zip(names, rows[0]))}
        turn["ids"] = json.loads(turn["ids"])
        turn["tokens"], turn["words"] = self._tokens(number)
        turn["pauses"] = self._pauses(number)
        for pause in turn["pauses"]:
            before = self._tokens(number, pause.get("at", 0))[1]
            pause["letters"] = len(before.encode("utf-16-le")) // 2  # how JavaScript counts: 😀 is two
        return turn

    def forget(self, number):
        """Delete a chat. Returns False if another program is writing it right now.

        Its rows stay, with nothing in them. Without them, SQLite would give their numbers to the
        next chats, and somebody who still writes to the old chat would write into a new one.
        """
        turns = self.chat(number)
        for turn in turns:
            if turn["finished"] is None and not self._claim(turn["number"]):
                return False
        numbers = [(turn["number"],) for turn in turns]
        with self.lock, self.database:  # everything, or nothing
            self.database.executemany("DELETE FROM tokens WHERE conversation = ?", numbers)
            self.database.executemany("DELETE FROM pauses WHERE conversation = ?", numbers)
            self.database.executemany("UPDATE conversations SET question = NULL, title = NULL, chat = NULL, "
                                      "ids = '[]', finished = 0 WHERE number = ?", numbers)
        return True

    def unfinished(self):
        """The conversations that a crash has cut off, oldest first. See `resume` in coordinator.py.

        From now on they belong to us. Those of a program that is still
        running are left out, because it is not finished with them.
        """
        rows = self._look_up("SELECT number, question, ids, max_new, stop, model, COALESCE(batch, number) FROM conversations "
                             "WHERE finished IS NULL ORDER BY number")
        unfinished = []
        for number, question, ids, max_new, stop, model, batch in rows:
            if not self._claim(number):
                continue
            tokens, words = self._tokens(number)
            self.counts[number] = len(tokens)
            unfinished.append({"number": number, "question": question, "ids": json.loads(ids),
                               "tokens": tokens, "words": words, "max_new": max_new, "stop": bool(stop),
                               "model": model, "batch": batch})
        return unfinished

    def _claim(self, number):
        """Make a conversation ours. Returns False if it belongs to a program that still runs."""
        self._change("INSERT OR IGNORE INTO claims VALUES (?, '')", (number,))
        [(owner,)] = self._look_up("SELECT program FROM claims WHERE conversation = ?", (number,))
        if owner != self.program and still_runs(owner):
            return False
        # Two programs can get here together. Only the first one still finds the old owner.
        with self.lock, self.database:
            return self.database.execute("UPDATE claims SET program = ? WHERE conversation = ? AND program = ?",
                                         (self.program, number, owner)).rowcount == 1

    def history(self, limit=50):
        """The newest conversations, newest first."""
        rows = self._look_up("SELECT number, started, finished, question FROM conversations "
                             "WHERE ids != '[]' ORDER BY number DESC LIMIT ?", (limit,))
        history = []
        for number, started, finished, question in rows:
            tokens, words = self._tokens(number)
            history.append({"number": number, "started": started, "finished": finished,
                            "question": question, "tokens": tokens, "words": words,
                            "pauses": self._pauses(number)})
        return history

    def _pauses(self, number):
        rows = self._look_up("SELECT event FROM pauses WHERE conversation = ?", (number,))
        return [json.loads(event) for (event,) in rows]

    def _tokens(self, number, first=-1):
        """The tokens of a conversation as a list, and their text as one string.

        All of them, or only the `first` few. SQLite reads a limit of -1 as "no limit".
        """
        rows = self._look_up("SELECT token, text FROM tokens WHERE conversation = ? ORDER BY n LIMIT ?",
                             (number, first))
        return [token for token, _ in rows], "".join(text or "" for _, text in rows)

    def _change(self, command, values):
        # `with self.database` ends with a commit: when it is over, the change
        # is on the disk. After an error, nothing has changed.
        with self.lock, self.database:
            self.database.execute(command, values)

    def _look_up(self, command, values=()):
        with self.lock:
            return self.database.execute(command, values).fetchall()


def name_of(process):
    """A process ID can be used again later. Together with its start time it is unique."""
    return f"{process.pid} {process.create_time():.0f}"


def still_runs(name):
    if not name:
        return False
    try:
        process = psutil.Process(int(name.split()[0]))
        return name_of(process) == name and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
