"""Read sensor values from the ESP32/Arduino over serial.

The microcontroller should print one JSON object per line, for example:
    {"N": 90, "P": 42, "K": 43, "ph": 6.5, "temperature": 26.0, "humidity": 80.0, "moisture": 41.2}

With no port given, SIMULATED values are returned so you can build the rest
of the software before the hardware exists. Never use simulated data for real decisions.
"""
from __future__ import annotations

import json
import random


class SensorReader:
    def __init__(self, port: str | None = None, baud: int = 115200):
        self.simulated = port is None
        self._ser = None
        if not self.simulated:
            import serial  # pyserial

            self._ser = serial.Serial(port, baud, timeout=2)

    def read(self) -> dict:
        if self.simulated:
            return {
                "N": random.uniform(20, 120),
                "P": random.uniform(10, 80),
                "K": random.uniform(10, 80),
                "ph": random.uniform(5.0, 8.0),
                "temperature": random.uniform(18, 35),
                "humidity": random.uniform(40, 90),
                "rainfall": random.uniform(50, 250),
                "moisture": random.uniform(10, 60),
                "simulated": True,
            }
        line = self._ser.readline().decode(errors="ignore").strip()
        return json.loads(line)
