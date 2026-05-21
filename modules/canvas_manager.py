"""
Canvas management and drawing operations
"""
import cv2
import numpy as np
from datetime import datetime

class CanvasManager:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.undo_stack = []
        self.redo_stack = []
        self.shape_detector = None  # Will be set from main
    
    def set_shape_detector(self, shape_detector):
        self.shape_detector = shape_detector
    
    def draw_line(self, x1, y1, x2, y2, color, thickness):
        """Draw a line on the canvas"""
        if x1 is not None and x2 is not None:
            cv2.line(self.canvas, (x1, y1), (x2, y2), color, thickness)
            
            # Add to shape detector if in drawing mode
            if self.shape_detector:
                self.shape_detector.add_point(x2, y2)
    
    def erase(self, x, y, radius=30):
        """Erase at position"""
        cv2.circle(self.canvas, (x, y), radius, (0, 0, 0), -1)
    
    def clear(self):
        """Clear entire canvas"""
        self.save_state()
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if self.shape_detector:
            self.shape_detector.clear_buffer()
    
    def save_state(self):
        """Save current canvas state for undo"""
        self.undo_stack.append(self.canvas.copy())
        self.redo_stack.clear()
        # Limit stack size
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
    
    def undo(self):
        """Undo last action"""
        if self.undo_stack:
            self.redo_stack.append(self.canvas.copy())
            self.canvas = self.undo_stack.pop()
            return True
        return False
    
    def redo(self):
        """Redo last undone action"""
        if self.redo_stack:
            self.undo_stack.append(self.canvas.copy())
            self.canvas = self.redo_stack.pop()
            return True
        return False
    
    def perfect_drawn_shape(self):
        """Detect and perfect any shape in the current stroke"""
        if not self.shape_detector or len(self.shape_detector.stroke_buffer) < 10:
            return False
        
        points = self.shape_detector.stroke_buffer.copy()
        shape_type, params = self.shape_detector.detect_shape(points)
        
        if shape_type and params:
            # Save state before perfecting
            self.save_state()
            
            # Remove the raw drawing by clearing recent strokes
            # This is simplified - in practice, you'd track which pixels were drawn
            self.clear()
            
            # Draw perfect shape (using current color and thickness from UI)
            # Note: color and thickness need to be passed from main
            return shape_type, params
        
        return False, None
    
    def resize(self, new_width, new_height):
        """Resize canvas"""
        if self.width != new_width or self.height != new_height:
            old_canvas = self.canvas
            self.canvas = cv2.resize(old_canvas, (new_width, new_height))
            self.width = new_width
            self.height = new_height
    
    def get_canvas(self):
        """Get current canvas"""
        return self.canvas
    
    def save_drawing(self, filename=None):
        """Save drawing to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"toyo_drawing_{timestamp}.png"
        cv2.imwrite(filename, self.canvas)
        return filename
    
    def blend_with_frame(self, frame):
        """Blend canvas with camera feed"""
        if np.any(self.canvas):
            mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY) > 0
            frame[mask] = self.canvas[mask]
        return frame