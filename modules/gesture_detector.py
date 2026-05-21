"""
Gesture detection module for hand tracking and gesture recognition
"""
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

class GestureDetector:
    def __init__(self, model_path='hand_landmarker.task'):
        self.model_path = model_path
        self.detector = None
        self.prev_x = None
        self.prev_y = None
        self.prev_time = time.time()
        self.fps = 0
        self.last_gesture_time = 0
        self.gesture_cooldown = 0.5
        
        self._initialize_detector()
    
    def _initialize_detector(self):
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
    
    def fingers_up(self, hand_landmarks_list):
        """Detect which fingers are up"""
        fingers = []
        tip_ids = [4, 8, 12, 16, 20]
        
        # Thumb detection
        thumb_tip_x = hand_landmarks_list[tip_ids[0]].x
        thumb_ip_x = hand_landmarks_list[tip_ids[0] - 1].x
        fingers.append(1 if abs(thumb_tip_x - thumb_ip_x) > 0.03 else 0)
        
        # Other fingers
        for id in tip_ids[1:]:
            fingers.append(1 if hand_landmarks_list[id].y < hand_landmarks_list[id - 2].y - 0.02 else 0)
        
        return fingers
    
    def get_gesture(self, fingers):
        """Convert finger pattern to gesture action"""
        gestures = {
            tuple([0, 1, 0, 0, 0]): ("DRAW", "✏️ Drawing"),
            tuple([1, 1, 0, 0, 0]): ("ERASE", "🧽 Erasing"),
            tuple([0, 0, 0, 0, 0]): ("STANDBY", "💤 Standby"),
            tuple([1, 1, 1, 1, 1]): ("RESET", "🔄 Reset canvas"),
            tuple([1, 1, 0, 0, 1]): ("COLOR_CYCLE", "🎨 Cycle color"),
            tuple([0, 1, 0, 0, 1]): ("SIZE_DOWN", "📏 Decrease size"),
            tuple([0, 1, 1, 0, 0]): ("SIZE_UP", "📏 Increase size"),
            tuple([1, 0, 0, 0, 0]): ("COLOR_NEXT", "🌈 Next color"),
            tuple([0, 0, 0, 0, 1]): ("COLOR_PREV", "🌈 Previous color"),
        }
        return gestures.get(tuple(fingers), ("UNKNOWN", "🤔 Unknown"))
    
    def draw_hand_landmarks(self, frame, hand_landmarks, fingers, w, h, brush_color=None):
        """Draw all hand landmarks and finger tips on the frame"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        
        # Draw all landmark points (white/gray connection points)
        for i, landmark in enumerate(hand_landmarks):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            # Draw small circles for all joints
            cv2.circle(frame, (x, y), 3, (150, 150, 150), -1)
        
        # Draw connections between landmarks (skeleton)
        connections = [
            # Thumb
            (1, 2), (2, 3), (3, 4),
            # Index finger
            (5, 6), (6, 7), (7, 8),
            # Middle finger
            (9, 10), (10, 11), (11, 12),
            # Ring finger
            (13, 14), (14, 15), (15, 16),
            # Pinky
            (17, 18), (18, 19), (19, 20),
            # Palm connections
            (0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)
        ]
        
        for connection in connections:
            if connection[0] < len(hand_landmarks) and connection[1] < len(hand_landmarks):
                x1 = int(hand_landmarks[connection[0]].x * w)
                y1 = int(hand_landmarks[connection[0]].y * h)
                x2 = int(hand_landmarks[connection[1]].x * w)
                y2 = int(hand_landmarks[connection[1]].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
        
        # Draw finger tips with GREEN dots (what you wanted!)
        for i, tip_id in enumerate(tip_ids):
            if tip_id < len(hand_landmarks):
                fx = int(hand_landmarks[tip_id].x * w)
                fy = int(hand_landmarks[tip_id].y * h)
                
                # Highlight finger tips that are UP with bright green
                if fingers[i] == 1:
                    cv2.circle(frame, (fx, fy), 8, (0, 255, 0), -1)  # Solid green
                    cv2.circle(frame, (fx, fy), 10, (0, 255, 0), 2)   # Green ring
                    # Add label
                    cv2.putText(frame, f"{finger_names[i]} UP", (fx + 10, fy - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                else:
                    cv2.circle(frame, (fx, fy), 6, (100, 100, 100), -1)  # Gray for down fingers
        
        return frame
    
    def process_frame(self, frame):
        """Process a single frame and return hand tracking data with visualizations"""
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        results = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        # Update FPS
        current_time = time.time()
        self.fps = 1 / (current_time - self.prev_time) if (current_time - self.prev_time) > 0 else 0
        self.prev_time = current_time
        
        hand_data = {
            'detected': False,
            'landmarks': None,
            'x': None,
            'y': None,
            'fingers': None,
            'gesture': None,
            'action_desc': None,
            'fps': self.fps,
            'hand_landmarks': None
        }
        
        if results.hand_landmarks:
            hand_data['detected'] = True
            hand_lms = results.hand_landmarks[0]
            index_tip = hand_lms[8]
            hand_data['x'] = int(index_tip.x * w)
            hand_data['y'] = int(index_tip.y * h)
            hand_data['landmarks'] = hand_lms
            hand_data['fingers'] = self.fingers_up(hand_lms)
            hand_data['gesture'], hand_data['action_desc'] = self.get_gesture(hand_data['fingers'])
            hand_data['hand_landmarks'] = hand_lms
        
        return hand_data
    
    def get_drawing_coordinates(self, hand_data):
        """Get drawing coordinates with smoothing"""
        if not hand_data['detected']:
            self.prev_x, self.prev_y = None, None
            return None, None, (None, None)
        
        current_x, current_y = hand_data['x'], hand_data['y']
        
        # Simple smoothing to reduce jitter
        if self.prev_x is not None and self.prev_y is not None:
            current_x = int(0.7 * current_x + 0.3 * self.prev_x)
            current_y = int(0.7 * current_y + 0.3 * self.prev_y)
        
        prev = (self.prev_x, self.prev_y)
        self.prev_x, self.prev_y = current_x, current_y
        
        return current_x, current_y, prev
    
    def reset_drawing(self):
        """Reset drawing state"""
        self.prev_x, self.prev_y = None, None
        self.last_gesture_time = time.time()
    
    def can_trigger_gesture(self):
        """Check if gesture cooldown has passed"""
        current_time = time.time()
        if current_time - self.last_gesture_time > self.gesture_cooldown:
            self.last_gesture_time = current_time
            return True
        return False
    
    def __del__(self):
        if self.detector:
            self.detector.close()