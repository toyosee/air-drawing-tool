"""
Shape detection and auto-perfection module
"""
import cv2
import numpy as np
from collections import deque

class ShapeDetector:
    def __init__(self):
        self.stroke_buffer = []
        self.buffer_size = 30  # Points to collect for shape detection
        self.is_drawing_shape = False
        self.current_shape_points = []
        self.shape_threshold = 20  # Minimum points for shape detection
    
    def add_point(self, x, y):
        """Add a point to the current stroke buffer"""
        self.stroke_buffer.append((x, y))
        if len(self.stroke_buffer) > self.buffer_size:
            self.stroke_buffer.pop(0)
    
    def clear_buffer(self):
        """Clear the stroke buffer"""
        self.stroke_buffer = []
        self.current_shape_points = []
    
    def detect_shape(self, points):
        """Detect what shape the user is trying to draw"""
        if len(points) < 10:
            return None, None
        
        # Convert to numpy array
        pts = np.array(points, dtype=np.int32)
        
        # Calculate bounding box
        x_min, y_min = np.min(pts[:, 0]), np.min(pts[:, 1])
        x_max, y_max = np.max(pts[:, 0]), np.max(pts[:, 1])
        width = x_max - x_min
        height = y_max - y_min
        
        # Calculate area and perimeter
        area = cv2.contourArea(pts)
        perimeter = cv2.arcLength(pts, True)
        
        if perimeter == 0:
            return None, None
        
        # Circularity score (4π * area / perimeter^2)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # Check if shape is closed (endpoint near startpoint)
        start_point = points[0]
        end_point = points[-1]
        distance = np.sqrt((end_point[0] - start_point[0])**2 + (end_point[1] - start_point[1])**2)
        is_closed = distance < 30  # Threshold for closed shape
        
        # Rectangle detection (aspect ratio and corner count)
        aspect_ratio = width / height if height > 0 else 0
        hull = cv2.convexHull(pts)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Shape classification
        if is_closed and circularity > 0.7:
            # Circle detection
            center_x = int((x_min + x_max) / 2)
            center_y = int((y_min + y_max) / 2)
            radius = int(min(width, height) / 2)
            return "CIRCLE", (center_x, center_y, radius)
        
        elif is_closed and 0.5 < aspect_ratio < 2 and solidity > 0.8:
            # Square/Rectangle detection
            return "RECTANGLE", (x_min, y_min, x_max, y_max)
        
        elif is_closed and len(self._get_corners(pts)) == 3:
            # Triangle detection
            corners = self._get_corners(pts)
            if len(corners) >= 3:
                return "TRIANGLE", corners[:3]
        
        return None, None
    
    def _get_corners(self, pts, epsilon=0.02):
        """Get corners of a contour using Douglas-Peucker algorithm"""
        peri = cv2.arcLength(pts, True)
        approx = cv2.approxPolyDP(pts, epsilon * peri, True)
        return [tuple(point[0]) for point in approx]
    
    def perfect_shape(self, shape_type, params, color, thickness, canvas):
        """Draw a perfectly adjusted shape"""
        if shape_type == "CIRCLE":
            center_x, center_y, radius = params
            cv2.circle(canvas, (center_x, center_y), radius, color, thickness)
            return (center_x - radius, center_y - radius, 
                   center_x + radius, center_y + radius)
        
        elif shape_type == "RECTANGLE":
            x1, y1, x2, y2 = params
            # Make it a perfect square if aspect ratio is close
            width = x2 - x1
            height = y2 - y1
            if 0.8 < width/height < 1.2:
                # Make it a perfect square
                side = max(width, height)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                x1, y1 = center_x - side//2, center_y - side//2
                x2, y2 = center_x + side//2, center_y + side//2
            
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            return (x1, y1, x2, y2)
        
        elif shape_type == "TRIANGLE":
            pts = np.array(params, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], True, color, thickness)
            return params
        
        return None
    
    def should_perfect_shape(self, points):
        """Determine if the drawn points should be auto-corrected"""
        if len(points) < 15:
            return False
        
        # Check if user paused or made a deliberate movement
        # For now, return True if we have enough points
        return len(points) >= self.shape_threshold