"""The one rule of this API: it can never make the transducer emit.

The rule is enforced where it cannot be forgotten, at the last step before bytes reach the safety board:
`GuardedSerial` wraps the serial port (or the simulator) and refuses every frame that is not on a short
allowlist. The rest of the API never touches the raw port, so there is no code path that sends START.

What the allowlist keeps:
  STATUS, SESSION, HEARTBEAT   read the board, claim the link
  STOP, ESTOP                  safe direction: stop everything, latch a fault
  PA_POWER with payload 0      switch the amplifier mains contactor OFF

What it refuses (default deny, so a new or unknown command is refused too):
  START                        the shot itself
  CONFIG                       prepares a shot (READY state)
  PA_POWER with payload 1      powers the amplifier up for a shot
  CLEAR                        clears a latched fault: a human decision after a fault
  anything malformed
"""

import struct
import zlib

import board

ALLOWED_COMMANDS = frozenset({board.STATUS, board.SESSION, board.HEARTBEAT, board.STOP, board.ESTOP})
HEADER = 14   # sync (2) + version, kind, size, sequence, session (12)
TRAILER = 4   # CRC32


class FiringForbidden(PermissionError):
    """Raised when something tries to send the board a command that could start or prepare a shot."""


def command_name(kind):
    """Protocol name of a command number."""
    return board.COMMANDS.get(kind, f"unknown command {kind}")


def check_frame(data):
    """Return the command number of `data` if it is exactly one valid, allowed frame; raise otherwise."""
    data = bytes(data)
    if len(data) < HEADER + TRAILER or data[:2] != board.SYNC:
        raise FiringForbidden("refused: not a protocol frame")
    _version, kind, size, _seq, _sid = struct.unpack_from("<BBHII", data, 2)
    if len(data) != HEADER + size + TRAILER:
        raise FiringForbidden("refused: frame length does not match its header")
    if zlib.crc32(data[2:HEADER + size]) != struct.unpack_from("<I", data, HEADER + size)[0]:
        raise FiringForbidden("refused: bad frame checksum")
    payload = data[HEADER:HEADER + size]
    if kind in ALLOWED_COMMANDS:
        return kind
    if kind == board.PA_POWER and payload == b"\x00":
        return kind
    raise FiringForbidden(f"refused: {command_name(kind)} could start or prepare a shot, this API never sends it")


def policy():
    """The rule, as data, for an AI that asks what it may do."""
    return {
        "rule": "This API cannot make the transducer emit.",
        "enforced_in": "tfus_ai/guard.py: every frame is checked before it reaches the board, default deny",
        "allowed_board_commands": sorted(command_name(kind) for kind in ALLOWED_COMMANDS) + ["PA_POWER (off only)"],
        "refused_board_commands": ["START", "CONFIG", "PA_POWER (on)", "CLEAR", "anything else"],
        "not_exposed": [
            "console emission (Start, Start with trigger)",
            "phantom mode: the limits stay the FDA ones",
            "firmware flashing",
        ],
    }


class GuardedSerial:
    """A serial port (or the offline simulator) that only lets allowed frames through."""

    def __init__(self, raw):
        """Wrap `raw`: any object with `write`, `read` and `close`."""
        self._raw = raw

    def write(self, data):
        """Send one frame after checking it."""
        check_frame(data)
        return self._raw.write(data)

    def read(self, size=1):
        """Read bytes from the board."""
        return self._raw.read(size)

    def close(self):
        """Close the port."""
        self._raw.close()
