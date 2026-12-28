"""
dobot_pick.py -- Dobot Magician E6 pick-and-place via TCP/IP (V4 API).

Based on the official Dobot TCP-IP-Python-V4 API:
  https://github.com/Dobot-Arm/TCP-IP-Python-V4

Communication:
  Port 29999 -- Dashboard: ALL commands (motion, I/O, queries, enable)
  Port 30004 -- Feedback:  Binary read-only state stream (not used here)

Correct MovL command format (V4):
  MovL(pose={X,Y,Z,Rx,Ry,Rz},user=n,tool=m)

Students call pick_object() with coordinates from the vision pipeline.
"""
 
import socket
import threading
import time
from config_manager import get_float, get_str, get_int



class DobotE6:
    """Minimal TCP/IP interface to the Dobot Magician E6 (V4 protocol).

    All commands go to port 29999 (dashboard).
    MovL command format: MovL(pose={X,Y,Z,Rx,Ry,Rz},user=n,tool=m)
    """

    def __init__(self, ip=None, port=None):
        self._explicit_ip = ip is not None
        self._explicit_port = port is not None
        if ip is None:
            ip = get_str("Robot Connection", "ROBOT_IP", "192.168.5.1")
        if port is None:
            port = get_int("Robot Connection", "ROBOT_PORT", 29999)
        self.ip  = ip
        self.port = port
        self.sock = None
        self._connected = False
        self._lock = threading.RLock()

    def _close_socket(self):
        """Close and clear the underlying TCP socket safely."""
        sock = self.sock
        self.sock = None
        self._connected = False
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except Exception:
                pass

    def __del__(self):
        try:
            if getattr(self, "sock", None) is not None:
                self._close_socket()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self):
        """Open TCP connection to port 29999."""
        with self._lock:
            if self.sock is not None:
                self._close_socket()

            if not self._explicit_ip:
                self.ip = get_str("Robot Connection", "ROBOT_IP", self.ip)
            if not self._explicit_port:
                self.port = get_int("Robot Connection", "ROBOT_PORT", self.port)
            print(f"Connecting to {self.ip}:{self.port} ...")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(10)
                sock.connect((self.ip, self.port))
                # Drain welcome banner if present
                sock.settimeout(1)
                try:
                    banner = sock.recv(1024).decode("utf-8", errors="replace").strip()
                    if banner:
                        print(f"  Banner: {banner}")
                except socket.timeout:
                    pass
                sock.settimeout(10)
            except Exception:
                try:
                    sock.close()
                except Exception:
                    pass
                self.sock = None
                self._connected = False
                raise

            self.sock = sock
            self._connected = True

    def disconnect(self):
        """Safely disable the robot and close the TCP connection."""
        with self._lock:
            if self.sock is None:
                self._connected = False
                return

            try:
                if self._connected:
                    self.sock.settimeout(2.0)
                    suction_ok = True
                    try:
                        resp = self.send("ToolDO(1,0)", reconnect=False)
                        print(f"  Suction OFF -> {resp}")
                    except (OSError, TimeoutError) as exc:
                        suction_ok = False
                        print(f"WARNING: Could not turn off suction during disconnect: {exc}")
                    except Exception as exc:
                        print(f"WARNING: Could not turn off suction during disconnect: {exc}")

                    if suction_ok:
                        try:
                            self.disable(reconnect=False)
                        except Exception as exc:
                            print(f"WARNING: Could not disable robot during disconnect: {exc}")
            except Exception as exc:
                print(f"WARNING: Error during robot disconnect: {exc}")
            finally:
                self._close_socket()
            print("Disconnected.")
        

    # ------------------------------------------------------------------
    # Low-level send / receive
    # ------------------------------------------------------------------

    def send(self, cmd: str, reconnect: bool = True) -> str:
        """Send a command string and return the raw response.

        V4 response format: ErrorID,{Result},CommandName(...);
        ErrorID = 0 means success.

        Some Dobot firmware versions drop the TCP connection after
        state-changing commands (ClearError, EnableRobot, etc.).
        This method reconnects and retries once transparently when
        ``reconnect`` is True.
        """
        full = cmd.strip() + "\n"
        attempts = 2 if reconnect else 1
        with self._lock:
            for attempt in range(attempts):
                try:
                    if self.sock is None:
                        raise OSError("socket is None")
                    self.sock.sendall(full.encode("utf-8"))
                    raw = self.sock.recv(1024)
                    if not raw:
                        raise OSError("Connection closed by robot")
                    resp = raw.decode("utf-8", errors="replace").strip()
                    return resp
                except OSError:
                    if reconnect and attempt == 0:
                        # Socket dropped or was never open — reconnect and retry
                        print(f"  [reconnect] {cmd.split('(')[0]} — connection dropped, reconnecting...")
                        self._close_socket()
                        self.connect()
                    elif reconnect:
                        raise RuntimeError(
                            f"Socket error after reconnect attempt for '{cmd}'. "
                            f"Check robot power and network."
                        )
                    else:
                        raise

    @staticmethod
    def error_id(response: str) -> int:
        """Parse ErrorID from the first field of a V4 response."""
        try:
            return int(response.split(",")[0])
        except (ValueError, IndexError):
            return -1

    # ------------------------------------------------------------------
    # Robot control
    # ------------------------------------------------------------------

    def enable(self):
        """Enable the robot arm."""
        resp = self.send("EnableRobot()")
        print(f"  EnableRobot -> {resp}")
        if self.error_id(resp) != 0:
            raise RuntimeError(f"EnableRobot rejected: {resp}")
        time.sleep(2)

    def disable(self, reconnect: bool = True) -> str:
        """Disable the robot arm."""
        resp = self.send("DisableRobot()", reconnect=reconnect)
        print(f"  DisableRobot -> {resp}")
        return resp

    def clear_error(self):
        """Clear controller alarms."""
        resp = self.send("ClearError()")
        print(f"  ClearError -> {resp}")
        if self.error_id(resp) != 0:
            raise RuntimeError(f"ClearError rejected: {resp}")
        # Give the controller time to settle — it may reset the TCP connection
        time.sleep(1.0)

    def set_speed(self, pct: int):
        """Set global speed ratio (1-100 %)."""
        pct = max(1, min(100, int(pct)))
        resp = self.send(f"SpeedFactor({pct})")
        print(f"  SpeedFactor({pct}) -> {resp}")
        if self.error_id(resp) != 0:
            raise RuntimeError(f"SpeedFactor rejected: {resp}")

    def get_mode(self) -> int:
        """Return current RobotMode integer.

        5 = enabled/idle   7 = running   9 = error
        """
        resp = self.send("RobotMode()")
        try:
            return int(resp.split("{")[1].split("}")[0])
        except (IndexError, ValueError):
            return -1

    def wait_idle(self, timeout=30.0):
        """Block until the robot returns to mode 5 (idle) or timeout."""
        time.sleep(0.3)
        deadline = time.monotonic() + timeout
        unknown_count = 0
        while time.monotonic() < deadline:
            mode = self.get_mode()
            if mode == 5:
                return
            if mode == 9:
                raise RuntimeError("Robot entered error state during motion.")
            if mode == 4:
                raise RuntimeError("Robot is disabled (mode 4 / E-stop) during motion.")
            if mode == -1:
                unknown_count += 1
                if unknown_count >= 3:
                    raise RuntimeError("Lost communication with robot during motion (mode -1).")
            else:
                unknown_count = 0
            time.sleep(0.2)
        raise TimeoutError(f"Robot not idle after {timeout}s.")

    def request_control(self):
        resp = self.send("RequestControl()")
        if self.error_id(resp) != 0:
            print(f"Warning could not change to TCP : {resp}")
        return resp

    # ------------------------------------------------------------------
    # Motion
    # ------------------------------------------------------------------

    def move_to(self, x, y, z, rx, ry, rz, user=None, tool=None, linear=False):
        """Move to an absolute Cartesian pose (work object frame).

        Uses ``MovJ`` (joint-space move) by default to avoid E6 linear
        singularities, or ``MovL`` (linear move) when ``linear=True``.

        Sends:  MovJ(pose={X,Y,Z,Rx,Ry,Rz},user=n,tool=m)
                or MovL(pose={X,Y,Z,Rx,Ry,Rz},user=n,tool=m)

        Args:
            x, y, z  : target position in mm
            rx,ry,rz : target orientation in degrees
            user     : user coordinate system index (int) or None
            tool     : tool coordinate system index (int) or None
            linear   : if True, send MovL instead of MovJ
        """
        if user is None:
            user = get_int("Robot Connection", "USER_COORD_INDEX", 0)
        if tool is None:
            tool = get_int("Robot Connection", "TOOL_INDEX", 0)

        move_cmd = "MovL" if linear else "MovJ"
        cmd = f"{move_cmd}(pose={{{x:.4f},{y:.4f},{z:.4f},{rx:.4f},{ry:.4f},{rz:.4f}}}"
        if user is not None:
            cmd += f",user={int(user)}"
        if tool is not None:
            cmd += f",tool={int(tool)}"
        cmd += ")"

        print(f"  >> {cmd}")
        resp = self.send(cmd)
        print(f"  << {resp}")

        if self.error_id(resp) != 0:
            raise RuntimeError(f"{move_cmd} rejected: {resp}")
        self.wait_idle()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def suction_on(self):
        """Activate suction cup (ToolDO index 1 — end-effector tool output)."""
        resp = self.send("ToolDO(1,1)")
        print(f"  Suction ON -> {resp}")
        if self.error_id(resp) != 0:
            raise RuntimeError(f"ToolDO(1,1) rejected: {resp}")
        delay = get_float("Pick", "SUCTION_DELAY", 0.5)
        time.sleep(delay)

    def suction_off(self):
        """Deactivate suction cup (ToolDO index 1 — end-effector tool output)."""
        resp = self.send("ToolDO(1,0)")
        print(f"  Suction OFF -> {resp}")
        if self.error_id(resp) != 0:
            raise RuntimeError(f"ToolDO(1,0) rejected: {resp}")
        delay = get_float("Pick", "SUCTION_DELAY", 0.5)
        time.sleep(delay)


# ============================================================================
# Pick sequence
# ============================================================================

def pick_object(robot: DobotE6,
                x: float, y: float, z: float = None,
                rx: float = 0.0, ry: float = 0.0, rz: float = 0.0,
                user: int = None, tool: int = None,
                drop_offset_x: float = 0.0, drop_offset_y: float = 0.0,
                drop_offset_z: float = 0.0):
    """Execute a full pick-and-place sequence.

    Steps:
      1. Move above pick point at SAFE_Z
      2. Descend to pick height (z)
      3. Suction ON
      4. Lift to SAFE_Z
      5. Move to drop zone
      6. Suction OFF
      7. Return to safe height
    """

    if z is None:
        z = get_float("Pick", "PICK_Z", 5.0)
    if user is None:
        user = get_int("Robot Connection", "USER_COORD_INDEX", 0)
    if tool is None:
        tool = get_int("Robot Connection", "TOOL_INDEX", 0)

    safe_z = get_float("Robot Position", "SAFE_Z", 100.0)
    drop_x = get_float("Robot Position", "DROP_X", 200.0) + drop_offset_x
    drop_y = get_float("Robot Position", "DROP_Y", -200.0) + drop_offset_y
    drop_z = get_float("Robot Position", "DROP_Z", 50) + drop_offset_z
    drop_position = (drop_x, drop_y, drop_z)

    print(f"\n--- Pick: ({x:.1f}, {y:.1f}, {z:.1f})  user={user}  tool={tool} ---")
    kw = dict(rx=rx, ry=ry, rz=rz, user=user, tool=tool)

    suction_active = False
    try:
        robot.move_to(x, y, safe_z, **kw)
        robot.move_to(x, y, z,      **kw)
        robot.suction_on()
        suction_active = True
        robot.move_to(x, y, safe_z, **kw)

        dx, dy, dz = drop_position
        robot.move_to(dx, dy, safe_z, **kw)
        robot.move_to(dx, dy, dz,     **kw)
        robot.suction_off()
        suction_active = False
        robot.move_to(dx, dy, safe_z, **kw)
    finally:
        if suction_active:
            try:
                robot.suction_off()
            except Exception as exc:
                print(f"WARNING: Could not turn off suction after error: {exc}")

    print("--- Pick complete ---\n")
