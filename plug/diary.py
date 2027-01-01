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
    question TEXT, ids TEXT, max_new INTEGER, stop INTEGER
);
CREATE TABLE IF NOT EXISTS tokens (
    conversation INTEGER, n INTEGER, token INTEGER, text TEXT, PRIMARY KEY (conversation, n)
);
CREATE TABLE IF NOT EXISTS pauses (conversation INTEGER, event TEXT);
CREATE TABLE IF NOT EXISTS claims (conversation INTEGER PRIMARY KEY, program TEXT);
"""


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

    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self.close()

    def close(self):
        with self.lock:
            self.database.close()

    def begin(self, question, ids, max_new, stop):
        """A new conversation. Returns its number."""
        row = (time.time(), question, json.dumps(list(ids)), max_new, stop)
        with self.lock, self.database:  # both changes, or none
            number = self.database.execute(
                "INSERT INTO conversations (started, question, ids, max_new, stop) VALUES (?, ?, ?, ?, ?)",
                row).lastrowid
            self.database.execute("INSERT INTO claims VALUES (?, ?)", (number, self.program))
        self.counts[number] = 0
        return number

    def write(self, number, token, text=None):
        """Save one token. Call this BEFORE anybody sees it, or a crash could make a word disappear."""
        # A token's place is part of the table's key. If another program wrote
        # this place already, we get an error, and not one word twice.
        self._change("INSERT INTO tokens VALUES (?, ?, ?, ?)", (number, self.counts[number], token, text))
        self.counts[number] += 1

    def finish(self, number):
        self._change("UPDATE conversations SET finished = ? WHERE number = ?", (time.time(), number))

    def pause(self, number, event):
        """Remember a `recovered` event."""
        self._change("INSERT INTO pauses VALUES (?, ?)", (number, json.dumps(event)))

    def unfinished(self):
        """The conversations that a crash has cut off, oldest first. See `resume` in coordinator.py.

        From now on they belong to us. Those of a program that is still
        running are left out, because it is not finished with them.
        """
        rows = self._look_up("SELECT number, question, ids, max_new, stop FROM conversations "
                             "WHERE finished IS NULL ORDER BY number")
        unfinished = []
        for number, question, ids, max_new, stop in rows:
            if not self._claim(number):
                continue
            tokens, words = self._tokens(number)
            self.counts[number] = len(tokens)
            unfinished.append({"number": number, "question": question, "ids": json.loads(ids),
                               "tokens": tokens, "words": words, "max_new": max_new, "stop": bool(stop)})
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
                             "ORDER BY number DESC LIMIT ?", (limit,))
        history = []
        for number, started, finished, question in rows:
            tokens, words = self._tokens(number)
            pauses = self._look_up("SELECT event FROM pauses WHERE conversation = ?", (number,))
            history.append({"number": number, "started": started, "finished": finished,
                            "question": question, "tokens": tokens, "words": words,
                            "pauses": [json.loads(event) for (event,) in pauses]})
        return history

    def _tokens(self, number):
        """All tokens of a conversation as a list, and their text as one string."""
        rows = self._look_up("SELECT token, text FROM tokens WHERE conversation = ? ORDER BY n", (number,))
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
