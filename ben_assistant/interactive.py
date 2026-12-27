"""Console-only commands for BEN's interactive text session.

Commands beginning with ``:`` are kept out of the natural-language pipeline so
that a request such as ``help`` can still be understood and answered by BEN.
"""

from __future__ import annotations

from dataclasses import dataclass, field


INTERACTIVE_HELP = """Interactive commands:
  :help              Show these console commands
  :history [count]   Show recent submitted assistant requests
  :status            Show this interactive-session status
  :clear             Clear the console
  :quit              Exit interactive mode

Type a normal request without ':' to send it to BEN."""


@dataclass(frozen=True)
class InteractiveCommandResult:
    handled: bool
    text: str = ""
    should_exit: bool = False
    clear_screen: bool = False


@dataclass
class InteractiveSession:
    """Tracks console state while leaving assistant routing untouched."""

    history: list[str] = field(default_factory=list)

    def handle_console_command(self, raw_command: str) -> InteractiveCommandResult:
        command = str(raw_command or "").strip()
        if not command.startswith(":"):
            return InteractiveCommandResult(False)

        name, _, argument = command[1:].partition(" ")
        name = name.lower()
        argument = argument.strip()
        if name in {"help", "?", "commands"}:
            return InteractiveCommandResult(True, INTERACTIVE_HELP)
        if name in {"quit", "exit"}:
            return InteractiveCommandResult(True, "Goodbye.", should_exit=True)
        if name == "clear":
            return InteractiveCommandResult(True, clear_screen=True)
        if name == "status":
            count = len(self.history)
            label = "request" if count == 1 else "requests"
            return InteractiveCommandResult(True, f"Interactive session active. {count} {label} submitted.")
        if name == "history":
            return InteractiveCommandResult(True, self._history_text(argument))
        return InteractiveCommandResult(True, f"Unknown interactive command: :{name}. Type :help for options.")

    def record_request(self, command: str) -> None:
        text = str(command or "").strip()
        if text:
            self.history.append(text)

    def _history_text(self, argument: str) -> str:
        if not self.history:
            return "No assistant requests submitted yet."
        if argument:
            try:
                count = int(argument)
            except ValueError:
                return "Usage: :history [positive count]"
            if count < 1:
                return "Usage: :history [positive count]"
            entries = self.history[-count:]
        else:
            entries = self.history[-10:]
        start = len(self.history) - len(entries) + 1
        return "\n".join(f"{index}. {entry}" for index, entry in enumerate(entries, start))
