#!/usr/bin/env python3
"""
aruco_camera_node -- USB webcam + ArUco tag detection in ONE ROS 2 node.

Needs only rclpy, OpenCV (cv2, with the aruco module), numpy and PyYAML.
No usb_cam / v4l2_camera / aruco packages, so nothing has to be apt-installed.

What it does
  1. Opens the webcam with OpenCV (V4L2 backend, MJPG by default).
  2. Detects ArUco tags in every frame.
  3. Estimates each tag's pose with solvePnP and publishes it as a
     geometry_msgs/PoseStamped on  <topic_prefix>/id_<N>  (default aruco/id_0).

Pose convention: the pose is the TAG in the camera OPTICAL frame
(x right, y down, z forward, metres).  pose.position.z is the distance along
the optical axis; sqrt(x^2+y^2+z^2) is the range.

Works with OpenCV 4.5.x (Ubuntu 22.04 / Humble apt version) and with >= 4.7.

Two ways to get images (pick one -- only one process can open a webcam):
  A) Standalone: this node opens the camera itself (default).
         python3 aruco_camera_node.py --ros-args \
             -p video_device:=/dev/video0 -p marker_size:=0.10
  B) With usb_cam (or any driver): set image_topic and this node only
     subscribes. Intrinsics come from the driver's camera_info topic, and the
     image's own timestamp / frame_id are used.
         python3 aruco_camera_node.py --ros-args \
             -p image_topic:=/image_raw -p marker_size:=0.10
"""
import math

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


# --------------------------------------------------------------------------
# Pure helpers (no ROS) -- easy to test on saved images
# --------------------------------------------------------------------------
def make_detector(dict_name):
    """Return detect(gray) -> (corners, ids) for either OpenCV ArUco API."""
    aruco = cv2.aruco
    if not hasattr(aruco, dict_name):
        raise ValueError(f"unknown ArUco dictionary '{dict_name}'")
    dict_id = getattr(aruco, dict_name)

    if hasattr(aruco, "ArucoDetector"):  # OpenCV >= 4.7
        params = aruco.DetectorParameters()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(dict_id), params)

        def detect(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids
    else:  # OpenCV 4.5.x (Ubuntu 22.04 python3-opencv)
        dictionary = aruco.Dictionary_get(dict_id)
        params = aruco.DetectorParameters_create()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

        def detect(gray):
            corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
            return corners, ids

    return detect


def load_calibration(path, width, height):
    """Read a ROS camera_calibration YAML (the file the calibrator saves).

    Returns (K, dist, rescaled). If the file's image size differs from the
    live size, K is rescaled -- only exact if the aspect ratio is unchanged,
    so recalibrate at the resolution you actually use.
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    K = np.array(data["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    dist = np.array(data["distortion_coefficients"]["data"], dtype=np.float64).reshape(-1)
    w0 = data.get("image_width", width)
    h0 = data.get("image_height", height)
    rescaled = (w0, h0) != (width, height)
    if rescaled:
        K[0, :] *= width / w0
        K[1, :] *= height / h0
    return K, dist, rescaled


def approximate_intrinsics(width, height, hfov_deg):
    """Pinhole guess from the horizontal field of view (no distortion)."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    K = np.array([[fx, 0.0, width / 2.0],
                  [0.0, fx, height / 2.0],
                  [0.0, 0.0, 1.0]])
    return K, np.zeros(5)


def estimate_pose(corners, marker_size, K, dist):
    """solvePnP for one square tag. corners: 4 points TL, TR, BR, BL (detector order).

    Returns (rvec, tvec, mean_reprojection_error_px) or None.
    """
    h = marker_size / 2.0
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
                   dtype=np.float32)
    img = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img, axis=1)))
    return rvec, tvec, err


def image_msg_to_bgr(msg):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> BGR numpy array.

    Returns None for encodings it does not handle (e.g. compressed / raw MJPEG).
    """
    enc = msg.encoding
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if channels is None:
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    rows = buf.reshape(msg.height, msg.step)[:, : msg.width * channels]
    img = rows.reshape(msg.height, msg.width, channels)
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)  # bgr8


def rot_to_quat(R):
    """3x3 rotation matrix -> (x, y, z, w)."""
    t = np.trace(R)
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s,
                (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s,
                (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s,
            (R[1, 0] - R[0, 1]) / s)


# --------------------------------------------------------------------------
# Node
# --------------------------------------------------------------------------
class ArucoCameraNode(Node):
    def __init__(self):
        super().__init__("aruco_camera")

        # image source: "" = open the camera here; else subscribe to this topic
        self.declare_parameter("image_topic", "")
        self.declare_parameter("camera_info_topic", "")   # "" = <image_topic dir>/camera_info
        # camera (standalone mode only)
        self.declare_parameter("video_device", "/dev/video0")
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 720)
        self.declare_parameter("fps", 30)
        self.declare_parameter("fourcc", "MJPG")          # "" = leave driver default
        self.declare_parameter("lock_focus", False)       # turn autofocus off
        self.declare_parameter("focus", -1)               # >=0: set focus_absolute
        self.declare_parameter("exposure", -1)            # >0: manual exposure (driver units)
        # detection
        self.declare_parameter("dictionary", "DICT_4X4_50")
        self.declare_parameter("marker_size", 0.10)       # black square side, metres
        self.declare_parameter("calibration_file", "")    # ROS camera_calibration YAML
        self.declare_parameter("hfov_deg", 70.0)          # used only without a calibration
        self.declare_parameter("max_reproj_px", 5.0)      # reject poses that fit badly
        # output
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("topic_prefix", "aruco")
        self.declare_parameter("publish_debug", False)    # annotated image topic

        p = self.get_parameter
        self.image_topic = p("image_topic").value
        self.info_topic = p("camera_info_topic").value
        if self.image_topic and not self.info_topic:
            base = self.image_topic.rpartition("/")[0]
            if self.image_topic.startswith("/") and not base:
                self.info_topic = "/camera_info"
            else:
                self.info_topic = f"{base}/camera_info" if base else "camera_info"
        self.device = p("video_device").value
        self.req_w = int(p("width").value)
        self.req_h = int(p("height").value)
        self.fps = int(p("fps").value)
        self.fourcc = p("fourcc").value
        self.lock_focus = bool(p("lock_focus").value)
        self.focus = int(p("focus").value)
        self.exposure = int(p("exposure").value)
        self.marker_size = float(p("marker_size").value)
        self.calib_file = p("calibration_file").value
        self.hfov = float(p("hfov_deg").value)
        self.max_reproj = float(p("max_reproj_px").value)
        self.frame_id = p("camera_frame").value
        self.prefix = p("topic_prefix").value.strip("/")
        self.publish_debug = bool(p("publish_debug").value)

        self.detect = make_detector(p("dictionary").value)
        self.K = None
        self.dist = None
        self.pubs = {}
        self.debug_pub = (self.create_publisher(Image, f"{self.prefix}/debug_image", 1)
                          if self.publish_debug else None)

        self.K_approx = False
        self._frames_wo_info = 0
        self.cap = None
        self.fail_count = 0
        if self.image_topic:
            # Subscriber mode: best-effort QoS is compatible with both
            # best-effort and reliable publishers.
            self.create_subscription(Image, self.image_topic, self._on_image,
                                     qos_profile_sensor_data)
            self.create_subscription(CameraInfo, self.info_topic, self._on_info,
                                     qos_profile_sensor_data)
            self.get_logger().info(
                f"subscriber mode: images '{self.image_topic}', "
                f"intrinsics '{self.info_topic}'")
        else:
            self._open_camera()
            self.create_timer(1.0 / max(self.fps, 1), self._tick)

    # ---- camera ----------------------------------------------------------
    def _open_camera(self):
        dev = self.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.get_logger().error(
                f"cannot open {self.device} (wrong device? in use? permissions? "
                f"try: ls -l /dev/video*)", throttle_duration_sec=5.0)
            cap.release()
            return
        # FOURCC must be set before width/height or the driver may pick YUYV.
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame, low latency

        if self.lock_focus:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            if self.focus >= 0:
                cap.set(cv2.CAP_PROP_FOCUS, self.focus)
        if self.exposure > 0:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = manual in the V4L2 backend
            cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)

        self.get_logger().info(
            "camera opened: %dx%d @ %.0f fps | autofocus=%s focus=%s | "
            "auto_exposure=%s exposure=%s  (read back from the driver; if these "
            "don't match what you set, use v4l2-ctl instead)" % (
                cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_AUTOFOCUS),
                cap.get(cv2.CAP_PROP_FOCUS), cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                cap.get(cv2.CAP_PROP_EXPOSURE)))
        self.cap = cap
        self.fail_count = 0

    def _setup_intrinsics(self, width, height):
        if self.calib_file:
            try:
                self.K, self.dist, rescaled = load_calibration(self.calib_file, width, height)
                self.get_logger().info(f"loaded calibration {self.calib_file}")
                if rescaled:
                    self.get_logger().warn(
                        "calibration image size differs from the live size; K was "
                        "rescaled. Recalibrate at this resolution for best accuracy.")
                return
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"could not read calibration_file: {e}")
        self.K, self.dist = approximate_intrinsics(width, height, self.hfov)
        self.K_approx = True
        self.get_logger().warn(
            f"NO CALIBRATION: using a {self.hfov:.0f} deg field-of-view guess. "
            "Ranges can be off by ~10%. Calibrate (camera_info_url for usb_cam, "
            "or calibration_file here).")

    def _ensure_intrinsics(self, width, height):
        """True once K is available. In subscriber mode, wait ~30 frames for camera_info."""
        if self.K is not None:
            return True
        if self.image_topic and not self.calib_file:
            self._frames_wo_info += 1
            if self._frames_wo_info <= 30:
                return False
        self._setup_intrinsics(width, height)
        return True

    def _on_info(self, msg):
        """Take intrinsics from the driver's camera_info (ignored if a file was given)."""
        if self.calib_file:
            return
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if K[0, 0] <= 0.0:  # driver has no calibration loaded (all-zero K)
            return
        if self.K is not None and not self.K_approx:
            return  # already have real intrinsics
        self.K = K
        self.dist = (np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5))
        self.K_approx = False
        self.get_logger().info(
            f"using calibration from {self.info_topic}: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} "
            f"cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")

    def _on_image(self, msg):
        try:
            frame = image_msg_to_bgr(msg)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"bad image message: {e}", throttle_duration_sec=5.0)
            return
        if frame is None:
            self.get_logger().error(
                f"unsupported image encoding '{msg.encoding}'. Use rgb8/bgr8/mono8 "
                "(for usb_cam set pixel_format to yuyv or mjpeg2rgb, not raw_mjpeg).",
                throttle_duration_sec=5.0)
            return
        self.process_frame(frame, msg.header.stamp, msg.header.frame_id or None)

    # ---- main loop -------------------------------------------------------
    def _tick(self):
        if self.cap is None or not self.cap.isOpened():
            self._open_camera()
            return
        ok, frame = self.cap.read()
        stamp = self.get_clock().now().to_msg()  # ~ capture time (+ driver latency)
        if not ok or frame is None:
            self.fail_count += 1
            if self.fail_count >= 30:
                self.get_logger().warn("camera stopped delivering frames; reopening")
                self.cap.release()
                self.cap = None
            return
        self.fail_count = 0
        self.process_frame(frame, stamp)

    def process_frame(self, frame, stamp, frame_id=None):
        """Detect tags in a BGR frame, publish poses. Returns the detections."""
        if not self._ensure_intrinsics(frame.shape[1], frame.shape[0]):
            return []
        frame_id = frame_id or self.frame_id

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids = self.detect(gray)

        detections = []
        if ids is not None:
            for c, tag_id in zip(corners, ids.flatten()):
                res = estimate_pose(c, self.marker_size, self.K, self.dist)
                if res is None:
                    continue
                rvec, tvec, err = res
                if err > self.max_reproj:
                    self.get_logger().warn(
                        f"id {int(tag_id)}: pose rejected, reprojection error "
                        f"{err:.1f}px > {self.max_reproj}", throttle_duration_sec=2.0)
                    continue
                self._publish_pose(int(tag_id), rvec, tvec, stamp, frame_id)
                detections.append((int(tag_id), rvec, tvec, err))

        if detections:
            text = "  ".join(
                "id %d: x=%+.3f y=%+.3f z=%.3f (range %.3f m)" % (
                    i, t[0, 0], t[1, 0], t[2, 0], float(np.linalg.norm(t)))
                for i, _, t, _ in detections)
            self.get_logger().info(text, throttle_duration_sec=1.0)

        if self.debug_pub is not None:
            self._publish_debug(frame, corners, ids, detections, stamp, frame_id)
        return detections

    # ---- publishing ------------------------------------------------------
    def _publish_pose(self, tag_id, rvec, tvec, stamp, frame_id):
        pub = self.pubs.get(tag_id)
        if pub is None:
            pub = self.create_publisher(PoseStamped, f"{self.prefix}/id_{tag_id}", 10)
            self.pubs[tag_id] = pub
        R, _ = cv2.Rodrigues(rvec)
        qx, qy, qz, qw = rot_to_quat(R)
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(tvec[0, 0])
        msg.pose.position.y = float(tvec[1, 0])
        msg.pose.position.z = float(tvec[2, 0])
        msg.pose.orientation.x = float(qx)
        msg.pose.orientation.y = float(qy)
        msg.pose.orientation.z = float(qz)
        msg.pose.orientation.w = float(qw)
        pub.publish(msg)

    def _publish_debug(self, frame, corners, ids, detections, stamp, frame_id):
        img = frame.copy()
        if ids is not None and len(ids):
            cv2.aruco.drawDetectedMarkers(img, corners, ids)
        for _, rvec, tvec, _ in detections:
            cv2.drawFrameAxes(img, self.K, self.dist, rvec, tvec, self.marker_size * 0.5)
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = img.shape[1] * 3
        msg.data = img.tobytes()
        self.debug_pub.publish(msg)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()