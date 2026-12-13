#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*****************************************************************************************
'''

import rclpy
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
import tf2_geometry_msgs


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'

# HSV Threshold Ranges
# Azurite (Blue), Malachite (Green), Vanadinite (Orange)
HSV_RANGES = {
    # Bright Cyan/Green Malachite
    'malachite_ore': (np.array([35, 120, 120]), np.array([85, 255, 255])),
    
    # Deep Blue Azurite
    'azurite_ore': (np.array([100, 150, 120]), np.array([130, 255, 255])),
    
    # Bright Orange Vanadinite
    'vanadinite_ore': (np.array([5, 160, 160]), np.array([25, 255, 255]))
}


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Detect ores by finding outer black block contours containing 
    the inner colored face. Returns centers, types, and validated color contours.
    '''
    center_ore_list = []
    ore_type_list = []
    contour_list = []

    if image is None:
        return center_ore_list, ore_type_list, contour_list

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 1. Isolate Black Cube Boundaries (Low Value / Brightness)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60]) # strict threshold for black block
    black_mask = cv2.inRange(hsv, lower_black, upper_black)

    kernel = np.ones((3, 3), np.uint8)
    black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)

    black_contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for o_type in ore_types:
        lower_color, upper_color = HSV_RANGES[o_type]
        color_mask = cv2.inRange(hsv, lower_color, upper_color)

        color_contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c_cnt in color_contours:
            area = cv2.contourArea(c_cnt)
            # Ore face area check
            if 100 < area < 10000:
                M = cv2.moments(c_cnt)
                if M['m00'] == 0:
                    continue
                
                cX = int(M['m10'] / M['m00'])
                cY = int(M['m01'] / M['m00'])

                # Verify center pixel is inside a valid black block contour
                is_inside_block = False
                for b_cnt in black_contours:
                    if cv2.contourArea(b_cnt) > area: # Outer block must be larger than inner face
                        if cv2.pointPolygonTest(b_cnt, (float(cX), float(cY)), False) >= 0:
                            is_inside_block = True
                            break

                # Accept detection if contained inside block or near block boundary
                if is_inside_block:
                    center_ore_list.append((cX, cY))
                    ore_type_list.append(o_type)
                    contour_list.append(c_cnt)

    return center_ore_list, ore_type_list, contour_list


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    def __init__(self):
        super().__init__('ore_tf_publisher')

        ############ Topic SUBSCRIPTIONS ############
        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############
        image_processing_rate = 0.2
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)
        self.timer = self.create_timer(image_processing_rate, self.process_image)

        self.cv_image = None
        self.depth_image = None
        self.cam_info = None

    def depthimagecb(self, data):
        try:
            depth_raw = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
            # Convert 16UC1 (millimeters) to meters if necessary
            if depth_raw.dtype == np.uint16:
                self.depth_image = depth_raw.astype(np.float32) / 1000.0
            else:
                self.depth_image = depth_raw.astype(np.float32)
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge Depth Error: {e}')

    def colorimagecb(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge Color Error: {e}')

    def caminfocb(self, data):
        self.cam_info = data

    def process_image(self):
        # Ensure all required inputs have arrived
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        # Extract intrinsics
        fx = self.cam_info.k[0]
        fy = self.cam_info.k[4]
        cx = self.cam_info.k[2]
        cy = self.cam_info.k[5]
        camera_frame_id = self.cam_info.header.frame_id

        # Detect centers, types, and contours
        center_ore_list, ore_type_list, contour_list = detect_ores(self.cv_image)

        # Lookup transform from camera optical frame to base_link
        try:
            tf_cam_to_base = self.tf_buffer.lookup_transform(
                base_frame,
                camera_frame_id,
                rclpy.time.Time()
            )
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().warning(f'TF2 Lookup failed: {e}')
            return

        display_image = self.cv_image.copy()
        current_frame_ores = {o_type: [] for o_type in ore_types}

        for (u, v), o_type, cnt in zip(center_ore_list, ore_type_list, contour_list):
            # Extract depth patch and compute median depth
            patch = self.depth_image[max(0, v-4):v+5, max(0, u-4):u+5]
            valid_depths = patch[np.isfinite(patch) & (patch > 0.0)]

            if len(valid_depths) == 0:
                continue

            z = float(np.median(valid_depths))

            # Deproject pixel to 3D point in camera optical frame
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy

            point_in_cam = PointStamped()
            point_in_cam.header.frame_id = camera_frame_id
            point_in_cam.header.stamp = self.get_clock().now().to_msg()
            point_in_cam.point.x = float(x)
            point_in_cam.point.y = float(y)
            point_in_cam.point.z = float(z)

            # Transform point to base_link
            point_in_base = tf2_geometry_msgs.do_transform_point(point_in_cam, tf_cam_to_base)
            current_frame_ores[o_type].append((u, v, point_in_base.point, cnt))

        # Assign persistent IDs (_1, _2) and broadcast TF
        for o_type, detections in current_frame_ores.items():
            if not detections:
                continue

            # Sort by x coordinate in image space to assign consistent IDs
            detections.sort(key=lambda d: d[0])

            for idx, (u, v, pt, cnt) in enumerate(detections, start=1):
                child_frame = f"{o_type}_{idx}"

                # Publish TF
                t = TransformStamped()
                t.header.stamp = self.get_clock().now().to_msg()
                t.header.frame_id = base_frame
                t.child_frame_id = child_frame

                t.transform.translation.x = float(pt.x)
                t.transform.translation.y = float(pt.y)
                t.transform.translation.z = float(pt.z)

                t.transform.rotation.x = 0.0
                t.transform.rotation.y = 0.0
                t.transform.rotation.z = 0.0
                t.transform.rotation.w = 1.0

                self.br.sendTransform(t)

                # --- DRAW DETECTIONS ON OpenCV WINDOW ---
                # 1. Draw validated color face contour outline (White)
                cv2.drawContours(display_image, [cnt], -1, (255, 255, 255), 2)

                # 2. Draw center pixel dot (Red)
                cv2.circle(display_image, (u, v), 4, (0, 0, 255), -1)

                # 3. Text label for transform name
                cv2.putText(display_image, child_frame, (u - 30, v - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        # Show OpenCV display window
        cv2.imshow("Ore Detection", display_image)
        cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main():
    rclpy.init(args=sys.argv)
    ore_tf_class = ore_tf()
    
    try:
        rclpy.spin(ore_tf_class)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        ore_tf_class.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()