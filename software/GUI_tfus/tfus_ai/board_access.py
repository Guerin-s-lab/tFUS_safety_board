"""Connection to the safety board (or its offline simulator) through the guard.

Same protocol and decoding as the console's `BoardLink`, but in a plain thread and with every outgoing frame
checked by `GuardedSerial`: this link cannot send START, CONFIG, CLEAR or PA_POWER on.
"""

import collections
import secrets
import threading
import time

import board

from .guard import GuardedSerial


class ApiBoard:
    """Reads the telemetry of the board and sends it the few commands the guard allows."""

    def __init__(self):
        """Not connected."""
        self.port = None
        self.serial = None
        self.thread = None
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.scene = {"phase": "STANDBY", "tr_s": 2.0}   # read by the simulator; the phase never leaves STANDBY
        self.reset()

    def reset(self):
        """Forget everything received."""
        self.decoder = board.Decoder()
        self.session = secrets.randbits(32) or 1
        self.sequence = 0
        self.status = self.rails = self.detect = self.conditions = None
        self.tr = collections.deque(maxlen=50)
        self.replies = collections.deque(maxlen=50)
        self.frames = self.lost = 0
        self.last_seq = None
        self.error = ""

    @property
    def connected(self):
        """True while the reader thread runs."""
        return self.thread is not None and self.thread.is_alive()

    # --- connection ------------------------------------------------------------------------------

    def connect(self, port):
        """Open `port` (a serial port name or "Simulator") and start reading."""
        if self.connected:
            raise RuntimeError(f"already connected to {self.port}: disconnect first")
        self.reset()
        raw = board.SimBoard(self) if port == board.SIMULATOR else self.open_serial(port)
        self.serial = GuardedSerial(raw)
        self.port = port
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self.run, name="tfus-ai-board", daemon=True)
        self.thread.start()

    @staticmethod
    def open_serial(port):
        """Real serial port at the protocol's baud rate."""
        import serial
        return serial.Serial(port, board.BAUD, timeout=0.02, write_timeout=0.1)

    def disconnect(self):
        """Stop reading and close the port."""
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join(2.0)
        self.thread = None
        self.port = None

    def run(self):
        """Reader loop: claim the session, ask for a status, then decode frames until stopped."""
        try:
            self.send(board.SESSION)
            self.send(board.STATUS)
            while not self.stop_flag.is_set():
                for kind, seq, _sid, payload in self.decoder.feed(self.serial.read(256)):
                    self.handle(kind, seq, payload)
        except Exception as error:  # the cause is reported by status()
            if not self.stop_flag.is_set():
                self.error = f"{type(error).__name__}: {error}"
        finally:
            try:
                self.serial.close()
            except Exception:
                pass

    def handle(self, kind, seq, payload):
        """Store one decoded frame."""
        now = time.monotonic()
        with self.lock:
            self.frames += 1
            if self.last_seq is not None:
                gap = (seq - self.last_seq) & 0xFFFFFFFF
                if 1 < gap < 1000:
                    self.lost += gap - 1
            self.last_seq = seq
            if kind == board.MSG_STATUS and len(payload) == 96:
                self.status = dict(board.BoardProtocol.decode_status(payload), received=now)
            elif kind == board.MSG_TR and len(payload) == 20:
                self.tr.append(dict(board.BoardProtocol.decode_tr(payload), received=now))
            elif kind == board.MSG_RAILS and len(payload) == 28:
                self.rails = dict(board.BoardProtocol.decode_rails(payload), received=now)
            elif kind == board.MSG_DETECT and len(payload) == 12:
                self.detect = dict(board.BoardProtocol.decode_detect(payload), received=now)
            elif kind == board.MSG_CONDITIONS and len(payload) == 12:
                self.conditions = dict(board.BoardProtocol.decode_conditions(payload), received=now)
            elif kind in (board.ACK, board.ERROR) and len(payload) == 20:
                self.replies.append(dict(board.BoardProtocol.decode_reply(payload), received=now))

    def send(self, kind, payload=b""):
        """Encode and send one command; the guard refuses anything that could start a shot."""
        if self.serial is None:
            raise RuntimeError("not connected")
        with self.lock:
            self.sequence = (self.sequence + 1) & 0xFFFFFFFF
            frame = board.BoardProtocol.encode(kind, self.sequence, self.session, payload)
            return self.serial.write(frame) == len(frame)

    def snapshot(self):
        """Copy of the latest frames, safe to read from another thread."""
        with self.lock:
            return {
                "status": self.status, "rails": self.rails, "detect": self.detect, "conditions": self.conditions,
                "tr": list(self.tr), "replies": list(self.replies), "frames": self.frames, "lost": self.lost,
                "errors": self.decoder.errors,
            }
