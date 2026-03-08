#!/usr/bin/env python3
"""
IMU WebSocket Server  –  Kalman Filter Edition
Reads raw MPU6050 data from Arduino over serial,
computes orientation via per-axis Kalman filters,
estimates velocity/position via double-integration with decay,
and streams everything to the browser via WebSocket.

Usage:
    pip install pyserial websockets
    python imu_server.py --port COM3           # Windows
    python imu_server.py --port /dev/ttyUSB0   # Linux/Mac
"""

import asyncio
import json
import math
import time
import argparse
import serial
import websockets

# ── Scale factors ──────────────────────────────────────────────────────────
ACCEL_SCALE = 16384.0   # ±2g  → 8192 / 4096 / 2048 for ±4 / 8 / 16g
GYRO_SCALE  =   131.0   # ±250°/s → 65.5 / 32.8 / 16.4 for ±500/1000/2000
GRAVITY     =     9.81  # m/s²

# ── Kalman filter noise parameters (tune to your sensor / use-case) ────────
# Smaller Q  → trust the model more (smoother, more lag)
# Smaller R  → trust the measurement more (faster, noisier)
ANGLE_Q  = 0.001   # process noise for angle state
BIAS_Q   = 0.003   # process noise for gyro-bias state
ANGLE_R  = 0.03    # measurement noise (accelerometer angle)

# ── Position integration parameters ───────────────────────────────────────
# Velocity-decay factor per second – reduces drift while standing still.
# 1.0 = no decay (pure integration), 0.0 = instant reset. ~0.9 is a good start.
VELOCITY_DECAY = 0.90

# Accelerometer noise floor (m/s²). Readings below this are zeroed to
# prevent tiny bias from endlessly accumulating into position drift.
ACCEL_DEAD_BAND = 0.05  # m/s²  (~5 mg for a ±2g range)

# ── State ──────────────────────────────────────────────────────────────────
last_time         = None
connected_clients = set()


# ══════════════════════════════════════════════════════════════════════════════
# Kalman filter – one instance per axis
# ══════════════════════════════════════════════════════════════════════════════
class KalmanAngle:
    """
    Classic 2-state Kalman filter for a single Euler angle.

    States  : [angle, gyro_bias]
    Input   : gyro rate (deg/s)
    Measure : accelerometer angle (deg)

    Reference: Riisgaard & Blas, "A Practical Introduction to Kalman Filter
               for Self-Balancing Robots" (2011).
    """

    def __init__(self):
        self.angle = 0.0        # estimated angle  (deg)
        self.bias  = 0.0        # estimated gyro bias (deg/s)

        # Error-covariance matrix  P = [[p00, p01], [p10, p11]]
        self.P = [[0.0, 0.0],
                  [0.0, 0.0]]

    def update(self, gyro_rate: float, accel_angle: float, dt: float) -> float:
        """
        One Kalman step.

        Parameters
        ----------
        gyro_rate   : measured angular velocity for this axis (deg/s)
        accel_angle : angle derived from accelerometer alone  (deg)
        dt          : elapsed time since last call             (s)

        Returns
        -------
        Filtered angle in degrees.
        """
        # ── 1. Predict ──────────────────────────────────────────────────────
        rate = gyro_rate - self.bias
        self.angle += dt * rate

        # Covariance prediction
        self.P[0][0] += dt * (dt * self.P[1][1] - self.P[0][1] - self.P[1][0] + ANGLE_Q)
        self.P[0][1] -= dt * self.P[1][1]
        self.P[1][0] -= dt * self.P[1][1]
        self.P[1][1] += BIAS_Q * dt

        # ── 2. Update ───────────────────────────────────────────────────────
        S  = self.P[0][0] + ANGLE_R          # innovation covariance
        K0 = self.P[0][0] / S                # Kalman gain – angle
        K1 = self.P[1][0] / S                # Kalman gain – bias

        y = accel_angle - self.angle         # innovation (residual)
        self.angle += K0 * y
        self.bias  += K1 * y

        P00_tmp = self.P[0][0]
        P01_tmp = self.P[0][1]
        self.P[0][0] -= K0 * P00_tmp
        self.P[0][1] -= K0 * P01_tmp
        self.P[1][0] -= K1 * P00_tmp
        self.P[1][1] -= K1 * P01_tmp

        return self.angle


# ══════════════════════════════════════════════════════════════════════════════
# Position estimator
# ══════════════════════════════════════════════════════════════════════════════
class PositionEstimator:
    """
    Double-integrates linear acceleration (world frame) to estimate
    velocity and position.

    Limitations (inherent to accelerometer-only dead-reckoning):
      • Gyro-drift in yaw causes growing heading error.
      • Any DC bias in the accelerometer accumulates quadratically.
    The velocity-decay and dead-band parameters mitigate drift at rest.
    """

    def __init__(self):
        self.vx = self.vy = self.vz = 0.0   # m/s  (world frame)
        self.px = self.py = self.pz = 0.0   # m    (world frame, relative to start)

    def update(self,
               ax_b: float, ay_b: float, az_b: float,
               roll: float, pitch: float, yaw: float,
               dt: float):
        """
        Rotate body-frame acceleration into world frame, subtract gravity,
        then integrate twice.

        Parameters  (angles in degrees, acceleration in m/s²)
        """
        r = math.radians(roll)
        p = math.radians(pitch)
        y = math.radians(yaw)

        # ── Rotation matrix  R = Rz(yaw) · Ry(pitch) · Rx(roll) ───────────
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)

        R = [
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [-sp,    cp*sr,             cp*cr            ],
        ]

        # Body → world
        ax_w = R[0][0]*ax_b + R[0][1]*ay_b + R[0][2]*az_b
        ay_w = R[1][0]*ax_b + R[1][1]*ay_b + R[1][2]*az_b
        az_w = R[2][0]*ax_b + R[2][1]*ay_b + R[2][2]*az_b

        # Subtract gravity (world Z is up)
        az_w -= GRAVITY

        # Dead-band: zero out small accelerations to suppress bias drift
        def deadband(v):
            return 0.0 if abs(v) < ACCEL_DEAD_BAND else v

        ax_w = deadband(ax_w)
        ay_w = deadband(ay_w)
        az_w = deadband(az_w)

        # Integrate → velocity  (with exponential decay to limit long-term drift)
        decay = VELOCITY_DECAY ** dt
        self.vx = self.vx * decay + ax_w * dt
        self.vy = self.vy * decay + ay_w * dt
        self.vz = self.vz * decay + az_w * dt

        # Integrate → position
        self.px += self.vx * dt
        self.py += self.vy * dt
        self.pz += self.vz * dt

        return (self.vx, self.vy, self.vz,
                self.px, self.py, self.pz)

    def reset(self):
        self.vx = self.vy = self.vz = 0.0
        self.px = self.py = self.pz = 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def parse_line(line: str):
    """Parse 'AccX,AccY,AccZ,GyroX,GyroY,GyroZ' (raw ADC ints) → floats."""
    parts = line.strip().split(',')
    if len(parts) != 6:
        return None
    try:
        raw = list(map(int, parts))
    except ValueError:
        return None

    Ax = raw[0] / ACCEL_SCALE * GRAVITY   # → m/s²
    Ay = raw[1] / ACCEL_SCALE * GRAVITY
    Az = raw[2] / ACCEL_SCALE * GRAVITY
    Gx = raw[3] / GYRO_SCALE              # → deg/s
    Gy = raw[4] / GYRO_SCALE
    Gz = raw[5] / GYRO_SCALE
    return Ax, Ay, Az, Gx, Gy, Gz


# ══════════════════════════════════════════════════════════════════════════════
# Async tasks
# ══════════════════════════════════════════════════════════════════════════════
async def serial_reader(port: str, baud: int):
    """Read serial, run filters, broadcast to all WebSocket clients."""
    global last_time

    kf_roll  = KalmanAngle()
    kf_pitch = KalmanAngle()
    yaw      = 0.0
    yaw_bias = 0.0
    pos_est  = PositionEstimator()

    ser = serial.Serial(port, baud, timeout=2)
    print(f"✓ Serial open on {port} @ {baud} baud")

    loop = asyncio.get_event_loop()

    while True:
        line = await loop.run_in_executor(None, ser.readline)
        try:
            line = line.decode('utf-8', errors='ignore')
        except Exception:
            continue

        parsed = parse_line(line)
        if parsed is None:
            continue

        now = time.time()
        dt  = (now - last_time) if last_time is not None else 0.01
        last_time = now
        dt  = min(max(dt, 0.001), 0.1)   # clamp to [1 ms, 100 ms]

        Ax, Ay, Az, Gx, Gy, Gz = parsed

        # Normalised acceleration for angle calculation (g units)
        Ax_g = Ax / GRAVITY
        Ay_g = Ay / GRAVITY
        Az_g = Az / GRAVITY

        # Accelerometer-derived angles (degrees)
        acc_roll  = math.degrees(math.atan2(Ay_g, Az_g))
        acc_pitch = math.degrees(math.atan2(-Ax_g,
                                  math.sqrt(Ay_g**2 + Az_g**2)))

        # Kalman roll & pitch
        roll  = kf_roll .update(Gx, acc_roll,  dt)
        pitch = kf_pitch.update(Gy, acc_pitch, dt)

        # Yaw – integrate gyro (no magnetometer; drift is unavoidable)
        yaw += (Gz - yaw_bias) * dt

        # Position
        vx, vy, vz, px, py, pz = pos_est.update(
            Ax, Ay, Az, roll, pitch, yaw, dt)

        payload = json.dumps({
            # orientation  (deg)
            "roll":  round(roll,  2),
            "pitch": round(pitch, 2),
            "yaw":   round(yaw,   2),
            # raw accel    (m/s²)
            "ax": round(Ax, 4),
            "ay": round(Ay, 4),
            "az": round(Az, 4),
            # velocity     (m/s, world frame)
            "vx": round(vx, 4),
            "vy": round(vy, 4),
            "vz": round(vz, 4),
            # position     (m, relative to start)
            "px": round(px, 4),
            "py": round(py, 4),
            "pz": round(pz, 4),
        })

        if connected_clients:
            await asyncio.gather(
                *[ws.send(payload) for ws in list(connected_clients)],
                return_exceptions=True
            )


async def ws_handler(websocket):
    connected_clients.add(websocket)
    print(f"+ Browser connected  ({len(connected_clients)} total)")
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)
        print(f"- Browser disconnected ({len(connected_clients)} total)")


async def main(port, baud, ws_port):
    print(f"WebSocket server → ws://localhost:{ws_port}")
    print("Open  imu_viewer.html  in your browser, then move the board!\n")

    async with websockets.serve(ws_handler, "localhost", ws_port):
        await serial_reader(port, baud)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass   # not needed outside Jupyter

    parser = argparse.ArgumentParser(description="IMU → WebSocket bridge (Kalman)")
    parser.add_argument("--port",    default="COM6",  help="Serial port")
    parser.add_argument("--baud",    default=115200,   type=int)
    parser.add_argument("--ws-port", default=8765,     type=int)
    args = parser.parse_args()

    loop = asyncio.get_event_loop()
    loop.run_until_complete(main(args.port, args.baud, args.ws_port))