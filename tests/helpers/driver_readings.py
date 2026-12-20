"""What the tests of the driver the copies-in-queue mode runs on share
(scripts/mode_driver.py; scripts/teach_legs_local.py, driver_reading):
two readings of the display drivers as scripts/local_machine.py's
display_drivers gives them, and an order test's verdict.json."""
from __future__ import annotations

import json
from pathlib import Path

DRIVER = [{"key": "0001", "DriverDesc": "a display adapter", "DriverVersion": "1.2.3.4", "DriverDate": "1-2-2026"}]
NEW_DRIVER = [{**DRIVER[0], "DriverVersion": "1.2.3.5", "DriverDate": "2-2-2026"}]


def write_verdict(folder: Path, drivers, ended, verdict="PASS", began="same") -> Path:
    """An order test's verdict.json, as run_order_tests.py writes it at its
    end (its test ran 240 s); `began` other than "same" is the driver read
    before its first program."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "verdict.json"
    path.write_text(json.dumps({
        "verdict": verdict, "began": ended - 240.0 if isinstance(ended, float) else None, "ended": ended,
        "display_drivers": drivers, "display_drivers_began": drivers if began == "same" else began}),
        encoding="utf-8")
    return path


def readings(values):
    """A reading's stand-in: `values` in the order asked, the last one again after."""
    values = list(values)
    return lambda *a: values.pop(0) if len(values) > 1 else values[0]
