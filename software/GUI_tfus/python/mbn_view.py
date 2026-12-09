"""Neuronavigation (MBN) tab: data preparation, pre-calculation and planning views, plus the target summary.

Structure of this file:
1. `MbnPanel` — three sub-tabs (`PrepPanel`, `PrecalcPanel`, `NavPanel`) drawn like the console tabs, and the bar
   that reads the best pose of a target for the safety report. No MATLAB is involved.
"""

from PySide6.QtWidgets import QStackedWidget, QTabBar, QVBoxLayout, QWidget

from mbn_nav_view import NavPanel
from mbn_precalc_view import PrecalcPanel
from mbn_prep_view import PrepPanel
from mbn_style import MARGIN


class MbnPanel(QWidget):
    """Hosts the MBN views and exposes the selected target summary."""

    def __init__(self, log_callback, on_read_callback=None, transducer_provider=None):
        """Create the views and the bottom reading bar."""
        super().__init__()
        self.setObjectName("page")
        self.log = log_callback
        self.on_read = on_read_callback
        self.result = self.blank_result()
        self.results = None
        self.transducer_provider = transducer_provider or (lambda: {})

        column = QVBoxLayout(self)
        column.setContentsMargins(MARGIN, 4, MARGIN, MARGIN)
        column.setSpacing(MARGIN)
        self.prep = PrepPanel(log_callback)
        self.precalc = PrecalcPanel(log_callback, transducer_provider)
        self.nav = NavPanel(log_callback)

        self.tab_bar = QTabBar()
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setExpanding(False)
        self.stack = QStackedWidget()
        for panel, title in ((self.prep, "1  Data preparation"), (self.precalc, "2  Pre-calculation"),
                             (self.nav, "3  Planning")):
            self.tab_bar.addTab(title)
            self.stack.addWidget(panel)
        self.tab_bar.currentChanged.connect(self.stack.setCurrentIndex)
        column.addWidget(self.tab_bar)
        column.addWidget(self.stack, 1)

        self.nav.loaded.connect(self.results_loaded)
        self.nav.nucleus_box.currentIndexChanged.connect(self.read_results)
        self.precalc.finished.connect(self.precalc_finished)
        self.prep.ready.connect(self.prep_ready)

    def show_view(self, panel):
        """Show one of the three views."""
        self.tab_bar.setCurrentIndex(self.stack.indexOf(panel))

    @staticmethod
    def blank_result():
        """Return an empty MBN reading used before any folder is loaded."""
        return {"ready": False, "folder": "", "target": "", "pose": 0, "freq_mhz": 0, "intensity": 0}

    def prep_ready(self, volumes):
        """Hand the prepared volumes to the pre-calculation view and show it."""
        self.precalc.set_inputs(volumes["hmask"], volumes["poro"], volumes["aseg"], volumes["c_ras"],
                                volumes["folder"])
        self.show_view(self.precalc)

    def precalc_finished(self, folder):
        """Open the new results in the planning view."""
        if self.nav.load_folder(folder):
            self.show_view(self.nav)

    def results_loaded(self, results):
        """A folder was loaded (or loading failed): check it against the transducer and read the target."""
        self.results = results
        self.result = self.blank_result()
        if results is None:
            self.nav.info_label.setText("")
            self.read_results()
            return
        text = f"Results ready in {results.folder} at {results.summary()['freq_mhz']:.3f} MHz."
        td = self.transducer_provider() or {}
        params = getattr(results, "transd_params", None)
        if td.get("focal_mm") and params is not None and len(params) >= 4 and (
                abs(params[0] - td["focal_mm"]) > 0.5 or abs(params[3] - td["f0_mhz"] * 1000) > 1):
            text += (f" Warning: these results were computed for focal {params[0]:g} mm at {params[3]:g} kHz, "
                     f"not for the selected transducer ({td['name']}).")
        self.nav.info_label.setText(text)
        self.read_results()

    def read_results(self, *_):
        """Best pose and relative intensity of the target selected in the Planning view (display only), kept for
        the safety report."""
        self.result = self.blank_result()
        if self.results is not None:
            info = self.results.summary()
            name = self.nav.nucleus_box.currentText().replace(" ", "_")
            hits = [item for item in info["targets"] if item["name"].replace(" ", "_") == name]
            if hits:
                target = hits[0]
                self.result = {
                    "ready": True,
                    "folder": info["folder"],
                    "target": target["name"],
                    "pose": target["pose"],
                    "freq_mhz": info["freq_mhz"],
                    "intensity": target["intensity"],
                }
                self.log(f"MBN read: {target['name']}: pose {target['pose']} at {info['freq_mhz']:.3f} MHz, "
                         f"relative intensity {target['intensity']:.3g} (not a calibrated pressure).")
        if self.on_read is not None:
            self.on_read()

    def shutdown(self):
        """Stop background work and release files."""
        self.prep.shutdown()
        self.precalc.shutdown()
        self.nav.shutdown()
