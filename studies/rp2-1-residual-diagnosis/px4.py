"""The drone's attitude, velocity and acceleration at full rate from the PX4 flight logs (.ulg), for
the three surveys (the range line has no PX4 log). Read with pyulog, where the logs are: Michael's
OneDrive, FLIGHT_TESTING_DATA, or $UAVRT_FLIGHT_DATA (uavrt_sim validation/cumbria/scripts/config.py).

Boot time to UTC as uavrt_sim's build_dataset.load_px4 does it: the median over the GPS messages of
the receiver's UTC stamp minus PX4's message time. Topics: vehicle_attitude (quaternion, to roll and
pitch), vehicle_local_position (velocity vx, vy, north and east, from PX4's estimator; its ax, ay are
extracted too but not used, step3.acceleration says why), vehicle_global_position (latitude and longitude, only to check the time alignment against
the positions logged with the pulses). Extracts are cached in cache/px4_<log>.npz.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import common as C

DATA_ROOT = Path(os.environ.get("UAVRT_FLIGHT_DATA", Path.home() / "Library" / "CloudStorage"
                                / "OneDrive-NorthernArizonaUniversity" / "FLIGHT_TESTING_DATA"))
PX4_DIR = "2026-11-29-PX4_LOG_ARCHIVE"
LOGS = {"cumbria-2025-11-21-200ft": "log_178_2025-11-21-04-22-18.ulg",
        "cumbria-2025-11-21-300ft": "log_179_2025-11-21-06-21-06.ulg",
        "cumbria-2025-11-21-400ft": "log_180_2025-11-21-07-27-06.ulg"}


def load(flight_id: str) -> dict[str, np.ndarray] | None:
    name = LOGS[flight_id]
    cache = C.CACHE / f"px4_{Path(name).stem}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    path = DATA_ROOT / PX4_DIR / name
    if not path.exists():
        return None
    from pyulog import ULog
    ulog = ULog(str(path), ["sensor_gps", "vehicle_attitude", "vehicle_local_position", "vehicle_global_position"])
    top = {d.name: d.data for d in ulog.data_list if d.multi_id == 0}
    gps = top["sensor_gps"]
    ok = gps["time_utc_usec"] > 0
    boot_to_utc = float(np.median(gps["time_utc_usec"][ok].astype(np.float64) - gps["timestamp"][ok].astype(np.float64))) / 1e6
    utc = lambda us: us.astype(np.float64) / 1e6 + boot_to_utc  # noqa: E731
    att = top["vehicle_attitude"]
    w, x, y, z = (att[f"q[{i}]"].astype(np.float64) for i in range(4))
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)))
    lp = top["vehicle_local_position"]
    gp = top["vehicle_global_position"]
    out = {"t_att": utc(att["timestamp"]), "roll_deg": roll, "pitch_deg": pitch,
           "t_lp": utc(lp["timestamp"]), "vn": lp["vx"].astype(np.float64), "ve": lp["vy"].astype(np.float64),
           "an": lp["ax"].astype(np.float64), "ae": lp["ay"].astype(np.float64),
           "t_gp": utc(gp["timestamp"]), "lat": gp["lat"].astype(np.float64), "lon": gp["lon"].astype(np.float64),
           "boot_to_utc_s": np.array(boot_to_utc)}
    C.CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cache, **out)
    return out
