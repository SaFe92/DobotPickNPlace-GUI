from dobot_pick import DobotE6, pick_object
from config_manager import get_int, get_float, set_value
from vision import detect_aruco_and_calibrate, capture_single_frame, run_inference, process_predictions, compute_pick_targets

def connect_robot(ip=None, port=None, progress_callback=None, raise_on_error=False):
    """Connects to the robot and returns the object."""
    def _report(pct, msg):
        if progress_callback is not None:
            progress_callback(pct, msg)

    robot = None
    try:
        speed = get_int("Robot Connection", "ROBOT_SPEED", 20)
        robot = DobotE6(ip=ip, port=port)

        _report(10, f"Connecting to {ip or 'robot'}:{port or 29999}...")
        robot.connect()

        if ip is not None:
            set_value("Robot Connection", "ROBOT_IP", ip)
        if port is not None:
            set_value("Robot Connection", "ROBOT_PORT", port)

        _report(25, "Requesting TCP control...")
        robot.request_control()

        _report(40, "Clearing robot errors...")
        robot.clear_error()

        _report(55, "Enabling robot...")
        robot.enable()

        _report(70, f"Setting robot speed ({speed}%)...")
        robot.set_speed(speed)

        _report(80, "Checking robot status...")
        mode = robot.get_mode()
        print(f"\nRobot mode: {mode}")  # Should be 5 (idle/enabled)
        if mode == 5:
            print("Robot ready.")
        else:
            print("Connection sequence failed.")
            if raise_on_error:
                raise RuntimeError(f"ROBOT_MODE_ERROR:{mode}")
            disconnect_robot(robot)
            return None

        return robot
    except Exception as e:
        if robot is not None:
            try:
                robot.disconnect()
            except Exception:
                pass
        print(f"Could not connect to robot: {e}")
        if raise_on_error:
            raise
        return None


def disconnect_robot(robot):
    """Safely disconnect from the robot and release its socket."""
    if robot is None:
        return True
    try:
        robot.disconnect()
        return True
    except Exception as e:
        print(f"ERROR: Could not disconnect robot cleanly: {e}")
        return False

def move_to_home(robot):
    """Moves the robot to the home position"""

    if robot is None:
        print("ERROR: No robot connected")
        return False

    try:
        home_x = get_float("Robot Position", "HOME_X", -50.0)
        home_y = get_float("Robot Position", "HOME_Y", -250.0)
        home_z = get_float("Robot Position", "HOME_Z", 400.0)
        rx = get_float("Robot Position", "HOME_RX", 180.0)
        ry = get_float("Robot Position", "HOME_RY", 0)
        rz = get_float("Robot Position", "HOME_RZ", 90)

        print(f"Moving the robot to Home: ({home_x}, {home_y}, {home_z})")
        robot.move_to(home_x, home_y, home_z, rx=rx, ry=ry, rz=rz)

        return True

    except Exception as e:
        print(f"Could not move to home: {e}")
        return False

def pack_mode(robot):
    """Packs the robot into a compact joint configuration."""
    if robot is None:
        print("ERROR: No robot connected")
        return False

    temp_speed = get_int("Robot Connection", "ROBOT_SPEED", 20)

    try:
        home_x = get_float("Robot Position", "HOME_X", -50.0)
        home_y = get_float("Robot Position", "HOME_Y", -250.0)
        home_z = get_float("Robot Position", "HOME_Z", 400.0)
        rx = get_float("Robot Position", "HOME_RX", 180.0)
        ry = get_float("Robot Position", "HOME_RY", 0.0)
        rz = get_float("Robot Position", "HOME_RZ", 90.0)

        robot.set_speed(20)
        # Gå via Home först så armen inte slår i bordet eller klossar under joint-rörelsen
        robot.move_to(home_x, home_y, home_z, rx=rx, ry=ry, rz=rz)

        cmd = f"MovJ(joint={{{-90:.4f},{0:.4f},{-140:.4f},{-40:.4f},{0:.4f},{0:.4f}}})"
        print(f"  >> {cmd}")
        resp = robot.send(cmd)
        print(f"  << {resp}")

        if robot.error_id(resp) != 0:
            raise RuntimeError(f"Pack rejected: {resp}")

        robot.wait_idle()
        print("Robot packed.")
        return True

    except Exception as e:
        print(f"Could not pack: {e}")
        return False

    finally:
        try:
            robot.set_speed(temp_speed)
        except Exception:
            pass

def unpack_mode(robot):
    """Unpacks the robot from pack position to a safe upright pose."""
    if robot is None:
        print("ERROR: No robot connected")
        return False

    temp_speed = get_int("Robot Connection", "ROBOT_SPEED", 20)

    try:
        home_x = get_float("Robot Position", "HOME_X", -50.0)
        home_y = get_float("Robot Position", "HOME_Y", -250.0)
        home_z = get_float("Robot Position", "HOME_Z", 400.0)
        rx = get_float("Robot Position", "HOME_RX", 180.0)
        ry = get_float("Robot Position", "HOME_RY", 0.0)
        rz = get_float("Robot Position", "HOME_RZ", 90.0)

        robot.set_speed(20)
        robot.move_to(home_x, home_y, home_z, rx=rx, ry=ry, rz=rz, user=0, tool=0)
        print("Robot unpacked.")
        return True

    except Exception as e:
        print(f"Could not unpack: {e}")
        return False

    finally:
        try:
            robot.set_speed(temp_speed)
        except Exception:
            pass

def save_current_orientation_as_home(robot):
    """Reads current TCP pose from robot and saves in config.ini"""
    if robot is None:
        print("ERROR: No robot connected")
        return False
    try:
        pose_resp = robot.send("GetPose()")
        if robot.error_id(pose_resp) != 0:
            raise RuntimeError(f"GetPose failed: {pose_resp}")
        inner = pose_resp.split("{")[1].split("}")[0]
        vals = [float(v.strip()) for v in inner.split(",")]
        x, y, z, rx, ry, rz = vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]

        set_value("Robot Position", "HOME_X", f"{x:.4f}")
        set_value("Robot Position", "HOME_Y", f"{y:.4f}")
        set_value("Robot Position", "HOME_Z", f"{z:.4f}")
        set_value("Robot Position", "HOME_RX", f"{rx:.4f}")
        set_value("Robot Position", "HOME_RY", f"{ry:.4f}")
        set_value("Robot Position", "HOME_RZ", f"{rz:.4f}")

        # Reset the calibration because home has changed
        set_value("Calibration", "C0_PX_X", "0.0")
        set_value("Calibration", "C0_PX_Y", "0.0")
        set_value("Calibration", "C1_PX_X", "0.0")
        set_value("Calibration", "C1_PX_Y", "0.0")

        print(f"New home values saved in config.ini: x={x:.4f}, y={y:.4f}, z={z:.4f}, rx={rx:.4f}, ry={ry:.4f}, rz={rz:.4f}")
        return True

    except Exception as e:
        print(f"Could not read angles: {e}")
        return False

def save_reference_c0(robot):
    """Reads current TCP pose from robot and saves Aruco C0 in config.ini"""
    if robot is None:
        print("ERROR: No robot connected")
        return False
    try:
        pose_resp = robot.send("GetPose()")
        if robot.error_id(pose_resp) != 0:
            raise RuntimeError(f"GetPose failed: {pose_resp}")
        inner = pose_resp.split("{")[1].split("}")[0]
        vals = [float(v.strip()) for v in inner.split(",")]
        x, y, z = vals[0], vals[1], vals[2]

        set_value("Pick", "X_OFFSET", f"{x:.4f}")
        set_value("Pick", "Y_OFFSET", f"{y:.4f}")
        set_value("Pick", "Z_OFFSET", f"{z:.4f}")

        print(f"C0 reference values saved in config.ini: x={x:.4f}, y={y:.4f}, z={z:.4f}")
        return True

    except Exception as e:
        print(f"Could not read angles: {e}")
        return False

def save_reference_c1(robot):
    """Reads current TCP pose from robot and saves Aruco C1 in config.ini"""
    if robot is None:
        print("ERROR: No robot connected")
        return False
    try:
        pose_resp = robot.send("GetPose()")
        if robot.error_id(pose_resp) != 0:
            raise RuntimeError(f"GetPose failed: {pose_resp}")
        inner = pose_resp.split("{")[1].split("}")[0]
        vals = [float(v.strip()) for v in inner.split(",")]
        x, y = vals[0], vals[1]

        set_value("Pick", "X1_REF", f"{x:.4f}")
        set_value("Pick", "Y1_REF", f"{y:.4f}")

        print(f"C1 reference values saved in config.ini: x={x:.4f}, y={y:.4f}")
        return True

    except Exception as e:
        print(f"Could not read angles: {e}")
        return False   
    
def calibrate_system(robot=None, image=None):
    """Detect the ArUco marker and save its pixel corners for calibration."""
    disp = None

    if robot is not None:
        print("Moving robot to home-position")
        success = move_to_home(robot)
        if not success:
            print("Could not reach home position, canceling calibration")
            return None, None, disp

    try:
        print("Captures an image and looks for arucomarker")
        c0_px, marker_corners, disp = detect_aruco_and_calibrate(image=image)
        if marker_corners is None:
            print("Calibration failed: No marker was found")
            return None, None, disp

        # Save C0 and C1 i pixels so the calibration remains after restart of GUI
        c0_px = marker_corners[0]
        c1_px = marker_corners[1]
        set_value("Calibration", "C0_PX_X", f"{c0_px[0]:.2f}")
        set_value("Calibration", "C0_PX_Y", f"{c0_px[1]:.2f}")
        set_value("Calibration", "C1_PX_X", f"{c1_px[0]:.2f}")
        set_value("Calibration", "C1_PX_Y", f"{c1_px[1]:.2f}")

        print("Calibration success.")
        print(f"C0 = {marker_corners[0]}")

        return c0_px, marker_corners, disp
    except Exception as e:
        print(f"Calibration failed: {e}")
        return None, None, disp

def run_pick(robot, model, marker_corners, image_callback=None,
             drop_offset_x=0, drop_offset_y=0, drop_offset_z=0):
    """Run the complete vision-to-pick pipeline once."""
    print("=" * 60)
    print("FULL PIPELINE")
    print("=" * 60)

    if robot is None:
        print("ERROR: No robot connected")
        return False
    if model is None:
        print("ERROR: No Roboflow-model is loaded")
        return False
    if marker_corners is None:
        print("ERROR: System not calibrated yet.")
        return False


    try:
        # Step 1: Move robot home before capturing image
        print("\n[1/5] Moving robot to Home...")
        print("Moving robot to home-position")
        success = move_to_home(robot)
        if not success:
            print("Could not reach home position! Canceling.")
            return False        

        # Step 2: Capture image
        print("\n[2/5] Capturing image...")
        frame = capture_single_frame()
        if frame is None:
            print("Error: No picture could be taken")
            return False

        # Step 3: Run AI inference
        print("\n[3/5] Running detection...")        
        result = run_inference(model, frame)
        processed_image, centroids = process_predictions(frame, result)
        print(f"  Found {len(centroids)} object(s)")
        if not centroids:
            print("No objects detected! Canceling.")
            return False

        if image_callback is not None:
            image_callback(processed_image)
        
        # Step 4: Compute pick targets 
        print("\n[4/5] Computing pick targets...")          
        targets = compute_pick_targets(centroids, marker_corners)
        if not targets:
            print("Could not calculate targets! Canceling.")
            return False

        # Step 5: Robot Picks targets
        best = targets[0]
        tx, ty, tz = best['robot_target']
        tz_adj = tz + get_float("Pick", "Z_OFFSET", 0)

        rx = get_float("Robot Position", "HOME_RX", 180.0)
        ry = get_float("Robot Position", "HOME_RY", 0.0)
        rz = get_float("Robot Position", "HOME_RZ", 90.0)

        print(f"\n[5/5] Picking {best['class']} at ({tx:.1f}, {ty:.1f}, {tz_adj:.1f})...")

        pick_object(robot, tx, ty, tz_adj, rx=rx, ry=ry, rz=rz, 
                    drop_offset_x=drop_offset_x, drop_offset_y=drop_offset_y,
                    drop_offset_z=drop_offset_z)
        print("Pick successful!")

        if not move_to_home(robot):
            print("WARNING: Could not return to home position after pick.")
            return False
        print("Done.")
        return True
    
    except Exception as e:
        print(f"ERROR during pick sequence: {e}")
        return False

    

def run_pick_all(robot, model, marker_corners, image_callback=None):
    """Counts the objects in first picture and runs run_pick() that many times"""
    if robot is None:
        print("ERROR: No robot connected")
        return False
    if model is None:
        print("ERROR: No Roboflow-model is loaded")
        return False
    if marker_corners is None:
        print("ERROR: System not calibrated yet.")
        return False

    try:
        if not move_to_home(robot):
            return False
        frame = capture_single_frame()
        if frame is None:
            print("ERROR: Could not capture image for Pick All.")
            return False
        result = run_inference(model, frame)
        count = len(result.get("predictions", []))
    except Exception as e:
        print(f"ERROR during Pick All initialization: {e}")
        return False

    if count == 0:
        print("No objects detected.")
        return False

    print(f"\n[Pick All] Found {count} object(s) to pick.")
    all_succeeded = True
    for i in range(count):
        print(f"\n Pick All: {i + 1}/{count}")
        success = run_pick(robot, model, marker_corners,
                           image_callback=image_callback)
        if not success:
            all_succeeded = False
            break
    return all_succeeded

