"""Coil position streaming for the planning view: Localite (TCP/JSON) and Brainsight (text file).

Parsing functions are pure so they can be tested; the connection classes are polled from a Qt timer.
"""

import json
import re
import socket
from pathlib import Path

import numpy as np

COIL_RE = re.compile(r'"coil_0_position":\s*(\{[^{}]*\})')
BUFFER_KEEP = 2000


def latest_coil_position(buffer):
    """Last complete `coil_0_position` object found in the text, as a dict, or None."""
    matches = COIL_RE.findall(buffer)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except ValueError:
        return None


def localite_to_gui(position, c_ras=None):
    """Localite RAS millimetres to GUI metres (x anterior, y left, z up), relative to the volume centre `c_ras`."""
    ras = np.array([position["x"], position["y"], position["z"]], float)
    if c_ras is not None:
        ras = ras - np.asarray(c_ras, float)
    return np.array([ras[1], -ras[0], ras[2]]) * 0.001


def brainsight_point(line, tool="Polaris Tool"):
    """Point (metres) from a Brainsight streaming line, or None when the line is not for `tool`."""
    tokens = line.rstrip("\r\n").split("\t")
    if len(tokens) < 9 or tokens[0] != tool:
        return None
    try:
        return np.array([float(tokens[6]), float(tokens[7]), float(tokens[8])]) * 0.001
    except ValueError:
        return None


def read_last_line(path, block=4096):
    """Last non-empty line of a text file (the equivalent of `tail -n 1`)."""
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - block))
        data = handle.read().decode("utf-8", "replace")
    lines = [line for line in data.splitlines() if line.strip()]
    return lines[-1] if lines else ""


class LocaliteConnection:
    """Non-blocking TCP client reading the Localite JSON stream."""

    def __init__(self, host, port, c_ras=None, timeout=20):
        """Connect (raises OSError on failure)."""
        self.socket = socket.create_connection((host, int(port)), timeout=timeout)
        self.socket.setblocking(False)
        self.buffer = ""
        self.c_ras = c_ras

    def poll(self):
        """Read what has arrived; return the newest coil position in GUI metres, or None."""
        try:
            data = self.socket.recv(65536)
        except (BlockingIOError, InterruptedError):
            return None
        if not data:
            raise ConnectionError("Localite closed the connection.")
        self.buffer = (self.buffer + data.decode("utf-8", "replace"))
        position = latest_coil_position(self.buffer)
        self.buffer = self.buffer[-BUFFER_KEEP:]
        return None if position is None else localite_to_gui(position, self.c_ras)

    def close(self):
        """Close the socket."""
        try:
            self.socket.close()
        except OSError:
            pass


class BrainsightTail:
    """Polls the last line of the Brainsight streaming file."""

    def __init__(self, path):
        """Remember the file."""
        self.path = Path(path)

    def poll(self):
        """Newest point in metres, or None."""
        line = read_last_line(self.path)
        return brainsight_point(line)

    def close(self):
        """Nothing to release."""
