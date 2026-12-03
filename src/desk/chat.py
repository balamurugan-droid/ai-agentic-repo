"""Challenge 2: `desk chat`, a multi-turn conversation.

"Memory" here is simply resending the conversation so far on every turn. To keep that bounded,
a sliding window drops the oldest turns once the estimated prompt size passes a token limit.
The first turn (first user message + its reply) stays pinned so the original request survives.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .providers import FatalError, Message, Provider, RetryableError, StreamEnd
from .retry import call_with_retry

try:  # line editing and history for input() where available
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

HELP = """Commands:
  /reset          clear the conversation and token totals
  /save <name>    save this session to sessions/<name>.json
  /load <name>    load a saved session and continue it
  /paste          type or paste a multi-line message; finish with a line containing only /end
  /file <path>    send the contents of a text file as your message
  /help           show this help
  /exit           quit (Ctrl-D also works)"""


def estimate_tokens(text: str) -> int:
    """Cheap pre-send estimate: ~4 characters per token, plus ~4 tokens of per-message overhead.

    Only used to decide what fits in the window. Real counts come back from the provider.
    """
    return math.ceil(len(text) / 4) + 4


@dataclass
class Window:
    messages: list[Message]  # what actually gets sent: pinned turn + recent turns + new user message
    kept_turns: int
    dropped_turns: int
    est_tokens: int


def build_window(
    history: list[Message], pending: str, *, system: str, limit: int, pin_first: bool, scale: float = 1.0
) -> Window:
    """Pick which completed turns to send alongside the new user message.

    `history` alternates user/assistant and always holds complete turns. We keep the newest turns
    that fit under `limit` (dropping from the oldest end), plus the pinned first turn. The new
    message is always sent, even if it alone exceeds the limit.
    `scale` corrects the character-based estimate using real counts from earlier turns.
    """
    turns = [history[i : i + 2] for i in range(0, len(history), 2)]
    pinned = turns[:1] if pin_first else []
    rest = turns[len(pinned) :]

    def est(text: str) -> int:
        return math.ceil(estimate_tokens(text) * scale)

    def cost(turn: list[Message]) -> int:
        return sum(est(m["content"]) for m in turn)

    total = est(system) + est(pending) + sum(cost(t) for t in pinned)
    kept: list[list[Message]] = []
    for turn in reversed(rest):
        c = cost(turn)
        if total + c > limit:
            break  # stop at the first misfit so the kept turns stay contiguous
        kept.append(turn)
        total += c
    kept.reverse()

    messages = [m for t in pinned + kept for m in t] + [{"role": "user", "content": pending}]
    return Window(messages, len(pinned) + len(kept), len(rest) - len(kept), total)


@dataclass
class Session:
    messages: list[Message] = field(default_factory=list)
    total_in: int = 0
    total_out: int = 0
    total_cost: float = 0.0

    @property
    def turns(self) -> int:
        return len(self.messages) // 2

    def to_json(self, provider: str, model: str) -> dict:
        return {
            "version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": provider,
            "model": model,
            "messages": self.messages,
            "totals": {"input_tokens": self.total_in, "output_tokens": self.total_out, "cost_usd": self.total_cost},
        }

    @classmethod
    def from_json(cls, data: dict) -> "Session":
        msgs = data.get("messages")
        if not isinstance(msgs, list) or len(msgs) % 2:
            raise ValueError("'messages' must be a list of complete user/assistant turns")
        for i, m in enumerate(msgs):
            expected = "user" if i % 2 == 0 else "assistant"
            if not isinstance(m, dict) or m.get("role") != expected or not isinstance(m.get("content"), str):
                raise ValueError(f"message {i} must be {{'role': '{expected}', 'content': <str>}}")
        totals = data.get("totals", {})
        return cls(
            messages=[{"role": m["role"], "content": m["content"]} for m in msgs],
            total_in=int(totals.get("input_tokens", 0)),
            total_out=int(totals.get("output_tokens", 0)),
            total_cost=float(totals.get("cost_usd", 0.0)),
        )


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


class ChatApp:
    def __init__(
        self,
        *,
        provider: Provider,
        provider_name: str,
        model: str,
        system: str,
        temperature: float | None,
        max_tokens: int,
        timeout: float,
        window_tokens: int,
        pin_first: bool,
        sessions_dir: Path,
        estimate_cost: Callable[[int, int], float],
        retriever: Callable[[str, list], tuple[str, list]] | None = None,
    ) -> None:
        self.provider = provider
        self.provider_name = provider_name
        self.model = model
        self.system = system
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.window_tokens = window_tokens
        self.pin_first = pin_first
        self.sessions_dir = sessions_dir
        self.estimate_cost = estimate_cost
        # Optional RAG hook (Challenge 4/5): maps (user text, history) to (augmented prompt, retrieved hits);
        # the history lets the retriever rewrite vague follow-ups into standalone queries.
        # Only the CURRENT turn is augmented; history stores the plain question, so old excerpts
        # don't pile up in the window.
        self.retriever = retriever
        self.session = Session()
        # actual_input_tokens / estimated_tokens from the last turn. Starts at 1.0 and self-corrects,
        # so the window limit tracks the provider's real tokenizer, not our chars/4 guess.
        self.scale = 1.0

    # ---------------------------------------------------------------- loop
    def run(self) -> int:
        pin = "first turn pinned" if self.pin_first else "no pinning"
        print(
            f"Desk chat ({self.provider_name}:{self.model}, window {self.window_tokens} tokens, {pin}). "
            "Type /help for commands.",
            file=sys.stderr,
        )
        while True:
            try:
                line = input("you> ")
            except EOFError:
                print(file=sys.stderr)
                break
            except KeyboardInterrupt:
                print(file=sys.stderr)
                break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if self.command(line) == "exit":
                    break
                continue
            self.turn(line)
        return 0

    # ---------------------------------------------------------------- commands
    def command(self, line: str) -> str | None:
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()
        if cmd in ("/exit", "/quit"):
            return "exit"
        if cmd == "/help":
            print(HELP, file=sys.stderr)
        elif cmd == "/reset":
            self.session = Session()
            _err("[reset] conversation and token totals cleared")
        elif cmd == "/save":
            self.save(arg)
        elif cmd == "/load":
            self.load(arg)
        elif cmd == "/paste":
            text = self.read_multiline()
            if text:
                self.turn(text)
        elif cmd == "/file":
            text = self.read_file(arg)
            if text:
                self.turn(text)
        else:
            _err(f"unknown command {cmd}\n{HELP}")
        return None

    @staticmethod
    def read_multiline() -> str:
        _err("[paste] enter your message; finish with a line containing only /end")
        lines: list[str] = []
        while True:
            try:
                line = input("... ")
            except EOFError:
                break
            if line.strip() == "/end":
                break
            lines.append(line)
        text = "\n".join(lines).strip()
        if not text:
            _err("[paste] empty message, nothing sent")
        return text

    @staticmethod
    def read_file(arg: str) -> str:
        if not arg:
            _err("usage: /file <path>")
            return ""
        path = Path(arg).expanduser()
        try:
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as e:
            _err(f"[file] cannot read {path}: {e}")
            return ""
        if not text:
            _err(f"[file] {path} is empty, nothing sent")
            return ""
        _err(f"[file] sending {path} ({len(text)} chars)")
        return text

    def _session_path(self, name: str) -> Path | None:
        if not SESSION_NAME_RE.match(name):
            _err("session name must be 1-64 characters of letters, digits, '-' or '_'")
            return None
        return self.sessions_dir / f"{name}.json"

    def save(self, name: str) -> None:
        path = self._session_path(name)
        if path is None:
            return
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        data = self.session.to_json(self.provider_name, self.model)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)  # atomic: a crash mid-write never leaves a half-written session
        _err(f"[save] {self.session.turns} turn(s) saved to {path}")

    def load(self, name: str) -> None:
        path = self._session_path(name)
        if path is None:
            return
        if not path.exists():
            _err(f"[load] no session at {path}")
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            session = Session.from_json(data)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            _err(f"[load] {path} is not a valid session: {e}")
            return
        self.session = session
        saved_with = f"{data.get('provider')}:{data.get('model')}"
        note = "" if saved_with == f"{self.provider_name}:{self.model}" else f" (saved with {saved_with})"
        _err(f"[load] {session.turns} turn(s) loaded from {path}{note}")
        if session.messages:
            last = session.messages[-1]["content"]
            _err(f"[load] last reply: {last[:120]}{'...' if len(last) > 120 else ''}")

    # ---------------------------------------------------------------- one turn
    def turn(self, user_text: str) -> None:
        outgoing, hits = user_text, []
        if self.retriever is not None:
            try:
                outgoing, hits = self.retriever(user_text, self.session.messages)
            except FatalError as e:
                _err(f"error: retrieval failed: {e}\n[turn discarded; history unchanged]")
                return
        win = build_window(
            self.session.messages,
            outgoing,
            system=self.system,
            limit=self.window_tokens,
            pin_first=self.pin_first,
            scale=self.scale,
        )
        if win.dropped_turns:
            _err(f"[window] dropped {win.dropped_turns} oldest turn(s) to stay under {self.window_tokens} tokens")

        start = time.perf_counter()
        first_token_at: list[float] = []

        def attempt() -> tuple[str, StreamEnd]:
            parts: list[str] = []
            end = StreamEnd(0, 0)
            try:
                for item in self.provider.stream(
                    system=self.system,
                    messages=win.messages,
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                ):
                    if isinstance(item, StreamEnd):
                        end = item
                        continue
                    if not parts:
                        first_token_at.append(time.perf_counter())
                        sys.stdout.write("desk> ")
                    parts.append(item)
                    sys.stdout.write(item)
                    sys.stdout.flush()
            except RetryableError as e:
                if parts:  # retrying now would print the reply twice
                    print(file=sys.stdout, flush=True)
                    raise FatalError(f"stream interrupted mid-reply: {e}") from e
                raise
            if parts:
                print(file=sys.stdout, flush=True)  # flush before stderr footer so they never interleave
            return "".join(parts), end

        try:
            (text, end), attempts = call_with_retry(attempt)
        except FatalError as e:
            _err(f"error: {e}\n[turn discarded; history unchanged]")
            return
        except KeyboardInterrupt:
            print(file=sys.stdout, flush=True)
            _err("[interrupted; turn discarded]")
            return

        total_s = time.perf_counter() - start
        ttft = (first_token_at[0] - start) if first_token_at else total_s
        if end.input_tokens and win.est_tokens:
            self.scale = min(3.0, max(0.5, self.scale * end.input_tokens / win.est_tokens))
        if not text:
            _err(
                f"[empty reply: stop_reason={end.stop_reason}, out={end.output_tokens} tokens;"
                f" try a larger --max-tokens. Turn discarded]"
            )
            return

        s = self.session
        s.messages += [{"role": "user", "content": user_text}, {"role": "assistant", "content": text}]
        cost = self.estimate_cost(end.input_tokens, end.output_tokens)
        s.total_in += end.input_tokens
        s.total_out += end.output_tokens
        s.total_cost += cost

        if end.stop_reason == "max_tokens":
            _err(f"[truncated: reply hit --max-tokens {self.max_tokens}]")
        if self.retriever is not None:
            from .rag.answer import audit_citations

            backed, phantom = audit_citations(text, hits)
            note = f"[rag] retrieved: {', '.join(h.chunk.chunk_id for h in hits)} | cited: {', '.join(backed) or 'none'}"
            if phantom:
                note += f" | WARNING cited ids not in context: {', '.join(phantom)}"
            _err(note)
        _err(
            f"--- turn {s.turns} | in={end.input_tokens} out={end.output_tokens} | first token {ttft:.2f}s,"
            f" total {total_s:.2f}s | ~${cost:.5f} | attempts={attempts}\n"
            f"    session: in={s.total_in} out={s.total_out} ~${s.total_cost:.5f}"
            f" | window: sent {win.kept_turns}/{s.turns - 1} prior turn(s), ~{win.est_tokens} est tokens ---"
        )
