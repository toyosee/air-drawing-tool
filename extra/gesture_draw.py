"""
T.O.Y.O. AIR CANVAS - Gesture Drawing Interface
Developer: Elijah Abolaji
A streamlined webcam-based drawing application using hand tracking.
"""

import cv2
import numpy as np
import mediapipe as mp
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
from datetime import datetime

# Set page config - minimal
st.set_page_config(
    layout="wide", 
    page_title="T.O.Y.O. Air Canvas",
    page_icon="✍️",
    initial_sidebar_state="expanded"
)

# Minimal CSS - only essential styling
st.markdown("""
<style>
    /* Remove all backgrounds, keep clean */
    .stApp {
        background: #0a0a0a;
    }
    
    /* Sidebar - clean dark background */
    [data-testid="stSidebar"] {
        background: #0a0a0a;
        border-right: 1px solid #333;
    }
    
    /* Minimal button style */
    .stButton > button {
        background: #1a1a1a;
        color: #fff;
        border: 1px solid #333;
        border-radius: 0px;
        font-size: 14px;
    }
    
    .stButton > button:hover {
        background: #2a2a2a;
        border-color: #555;
    }
    
    /* Minimal slider */
    div[data-baseweb="slider"] {
        background: transparent;
    }
    
    /* Simple selectbox */
    div[data-baseweb="select"] > div {
        background: #1a1a1a;
        border: 1px solid #333;
        border-radius: 0px;
    }
    
    /* Reduce title size and add margin */
    h1 {
        font-size: 1.8rem !important;
        color: #fff;
        text-align: center;
        margin-top: 0.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* Clean metrics */
    [data-testid="stMetricValue"] {
        font-size: 1rem;
        color: #fff;
    }
    
    /* Remove default element backgrounds */
    div.block-container {
        padding: 1rem;
        padding-top: 0.5rem;
    }
    
    /* Main content area spacing */
    .main > div {
        gap: 0rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# SIDEBAR - Minimal Clean Layout
# ----------------------------------------------------
with st.sidebar:
    st.markdown("**T.O.Y.O. Air Canvas**")
    st.markdown("---")
    
    # Brush Controls - simple
    st.markdown("**Brush**")
    COLOR_OPTIONS = {
        "Plasma Blue": (255, 100, 0),
        "Toxic Green": (0, 255, 0),
        "Lava Red": (0, 0, 255),
        "Solar Yellow": (0, 255, 255),
        "Quantum Purple": (255, 0, 255),
        "Arctic Cyan": (255, 255, 0),
        "Laser White": (255, 255, 255)
    }
    
    selected_color_name = st.selectbox("Color", list(COLOR_OPTIONS.keys()))
    brush_color_bgr = COLOR_OPTIONS[selected_color_name]
    brush_size = st.slider("Size", 1, 30, 5)
    
    st.markdown("---")
    
    # Camera Settings
    st.markdown("**Camera**")
    camera_width = st.slider("Width", 320, 1280, 640, 50)
    camera_height = st.slider("Height", 240, 720, 480, 30)
    
    st.markdown("---")
    
    # Gesture guide - complete with all gestures
    st.markdown("**Gesture Guide**")
    st.markdown("""
    | Gesture | Action |
    |---------|--------|
    | ☝️ Index only | **Draw** |
    | ✌️ Index + Middle | **Erase** |
    | ✊ Fist | **Standby** |
    | 🖐️ All fingers | **Reset Canvas** |
    | 👆 Thumb + Index | **Cycle Color** |
    | 🤘 Pinky + Index | **Change Size** |
    """)
    
    st.markdown("---")
    
    # Simple buttons
    col1, col2 = st.columns(2)
    with col1:
        clear_btn = st.button("Reset Canvas", use_container_width=True)
    with col2:
        save_btn = st.button("Save Drawing", use_container_width=True)
    
    stop_btn = st.button("Exit", use_container_width=True)

# ----------------------------------------------------
# MAIN CONTENT AREA - Simplified
# ----------------------------------------------------

# Title with margin fix
st.markdown("# T.O.Y.O. Air Canvas")
st.markdown("")

# Main display column
main_col = st.columns([1, 2, 1])[1]
with main_col:
    frame_placeholder = st.empty()
    
    # Action indicator - prominently displayed
    action_indicator = st.empty()
    
    # Simple status row
    status_row = st.columns(3)
    status_mode = status_row[0].empty()
    status_fps = status_row[1].empty()
    status_color = status_row[2].empty()

# Initialize Canvas and state
if "canvas" not in st.session_state:
    st.session_state.canvas = np.zeros((camera_height, camera_width, 3), dtype=np.uint8)
    st.session_state.current_mode = "STANDBY"
    st.session_state.color_index = 0
    st.session_state.color_list = list(COLOR_OPTIONS.values())
    st.session_state.color_names = list(COLOR_OPTIONS.keys())

# Resize canvas if needed
if st.session_state.canvas.shape[0] != camera_height or st.session_state.canvas.shape[1] != camera_width:
    st.session_state.canvas = cv2.resize(st.session_state.canvas, (camera_width, camera_height))

if clear_btn:
    st.session_state.canvas = np.zeros((camera_height, camera_width, 3), dtype=np.uint8)
    st.session_state.current_mode = "RESET"
    action_indicator.info("🔄 Canvas Reset! 🔄")

# ----------------------------------------------------
# INITIALIZE MEDIAPIPE HAND LANDMARKER
# ----------------------------------------------------
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)

def fingers_up(hand_landmarks_list):
    """Detect which fingers are up - returns list of 5 finger states (thumb to pinky)"""
    fingers = []
    tip_ids = [4, 8, 12, 16, 20]
    
    # Thumb detection (special case - horizontal movement)
    thumb_tip_x = hand_landmarks_list[tip_ids[0]].x
    thumb_ip_x = hand_landmarks_list[tip_ids[0] - 1].x
    if abs(thumb_tip_x - thumb_ip_x) > 0.03:
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Index, Middle, Ring, Pinky fingers
    for id in tip_ids[1:]:
        if hand_landmarks_list[id].y < hand_landmarks_list[id - 2].y - 0.02:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def get_gesture_name(fingers):
    """Convert finger pattern to human-readable gesture name"""
    if fingers == [0, 1, 0, 0, 0]:
        return "DRAW", "✏️ Drawing on canvas..."
    elif fingers == [1, 1, 0, 0, 0]:
        return "ERASE", "🧽 Erasing from canvas..."
    elif fingers == [0, 0, 0, 0, 0]:
        return "STANDBY", "💤 Standby mode - not drawing"
    elif fingers == [1, 1, 1, 1, 1]:
        return "RESET", "🔄 Resetting canvas..."
    elif fingers == [1, 1, 0, 0, 1]:
        return "COLOR_CYCLE", "🎨 Cycling colors..."
    elif fingers == [0, 1, 0, 0, 1]:
        return "SIZE_DOWN", "📏 Decreasing brush size..."
    elif fingers == [0, 1, 1, 0, 0]:
        return "SIZE_UP", "📏 Increasing brush size..."
    elif fingers == [1, 0, 0, 0, 0]:
        return "COLOR_NEXT", "🌈 Next color..."
    elif fingers == [0, 0, 0, 0, 1]:
        return "COLOR_PREV", "🌈 Previous color..."
    else:
        return "UNKNOWN", "🤔 Unknown gesture"

# ----------------------------------------------------
# MAIN LOOP
# ----------------------------------------------------
prev_x, prev_y = None, None
prev_time = time.time()
fps = 0
last_gesture_time = 0
gesture_cooldown = 0.5  # Cooldown for color/size changes to prevent rapid cycling

with vision.HandLandmarker.create_from_options(options) as detector:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
    
    try:
        while not stop_btn:
            success, frame = cap.read()
            if not success:
                st.error("Camera not available")
                break
            
            # Calculate FPS
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time
            
            # Mirror and resize frame
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (camera_width, camera_height))
            h, w, _ = frame.shape
            
            # Convert to RGB for processing
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            results = detector.detect_for_video(mp_image, timestamp_ms)
            
            # Start with clean frame
            display_frame = frame.copy()
            
            # Process hand landmarks
            if results.hand_landmarks:
                for handLms in results.hand_landmarks:
                    index_tip = handLms[8]
                    x = int(index_tip.x * w)
                    y = int(index_tip.y * h)
                    fingers = fingers_up(handLms)
                    
                    # Get gesture name and action description
                    gesture_name, action_desc = get_gesture_name(fingers)
                    
                    # Draw cursor with different colors based on mode
                    if gesture_name == "DRAW":
                        cursor_color = brush_color_bgr
                        cv2.circle(display_frame, (x, y), brush_size + 2, cursor_color, -1)
                        cv2.circle(display_frame, (x, y), brush_size + 2, (255, 255, 255), 1)
                    elif gesture_name == "ERASE":
                        cv2.circle(display_frame, (x, y), 30, (0, 0, 255), 2)
                        cv2.circle(display_frame, (x, y), 30, (255, 255, 255), 1)
                    else:
                        cv2.circle(display_frame, (x, y), 8, (100, 100, 100), -1)
                        cv2.circle(display_frame, (x, y), 8, (200, 200, 200), 1)
                    
                    # Draw connecting lines to fingertips for visual feedback
                    tip_ids = [4, 8, 12, 16, 20]
                    for tip_id in tip_ids:
                        if tip_id < len(handLms):
                            fx = int(handLms[tip_id].x * w)
                            fy = int(handLms[tip_id].y * h)
                            if fingers[tip_ids.index(tip_id)] == 1:
                                cv2.circle(display_frame, (fx, fy), 5, (0, 255, 0), -1)
                    
                    # Handle gestures with action
                    current_time_gesture = time.time()
                    
                    if gesture_name == "DRAW":
                        if prev_x is not None and prev_y is not None:
                            cv2.line(st.session_state.canvas, (prev_x, prev_y), (x, y), brush_color_bgr, brush_size)
                        prev_x, prev_y = x, y
                        st.session_state.current_mode = gesture_name
                        # Update on-screen indicator
                        action_indicator.info(f"🎨 {action_desc} | Color: {selected_color_name} | Size: {brush_size}px")
                        
                    elif gesture_name == "ERASE":
                        cv2.circle(st.session_state.canvas, (x, y), 30, (0, 0, 0), -1)
                        prev_x, prev_y = None, None
                        st.session_state.current_mode = gesture_name
                        action_indicator.warning(f"🧽 {action_desc}")
                        
                    elif gesture_name == "STANDBY":
                        prev_x, prev_y = None, None
                        st.session_state.current_mode = gesture_name
                        action_indicator.info(f"💤 {action_desc}")
                        
                    elif gesture_name == "RESET":
                        if current_time_gesture - last_gesture_time > gesture_cooldown:
                            st.session_state.canvas = np.zeros((camera_height, camera_width, 3), dtype=np.uint8)
                            prev_x, prev_y = None, None
                            st.session_state.current_mode = gesture_name
                            action_indicator.error(f"🔄 {action_desc}")
                            last_gesture_time = current_time_gesture
                    
                    elif gesture_name == "COLOR_CYCLE" or gesture_name == "COLOR_NEXT":
                        if current_time_gesture - last_gesture_time > gesture_cooldown:
                            st.session_state.color_index = (st.session_state.color_index + 1) % len(st.session_state.color_list)
                            brush_color_bgr = st.session_state.color_list[st.session_state.color_index]
                            selected_color_name = st.session_state.color_names[st.session_state.color_index]
                            action_indicator.success(f"🎨 Color changed to: {selected_color_name}")
                            last_gesture_time = current_time_gesture
                    
                    elif gesture_name == "COLOR_PREV":
                        if current_time_gesture - last_gesture_time > gesture_cooldown:
                            st.session_state.color_index = (st.session_state.color_index - 1) % len(st.session_state.color_list)
                            brush_color_bgr = st.session_state.color_list[st.session_state.color_index]
                            selected_color_name = st.session_state.color_names[st.session_state.color_index]
                            action_indicator.success(f"🎨 Color changed to: {selected_color_name}")
                            last_gesture_time = current_time_gesture
                    
                    elif gesture_name == "SIZE_UP":
                        if current_time_gesture - last_gesture_time > gesture_cooldown:
                            brush_size = min(brush_size + 2, 30)
                            action_indicator.info(f"📏 Brush size increased to: {brush_size}px")
                            last_gesture_time = current_time_gesture
                    
                    elif gesture_name == "SIZE_DOWN":
                        if current_time_gesture - last_gesture_time > gesture_cooldown:
                            brush_size = max(brush_size - 2, 1)
                            action_indicator.info(f"📏 Brush size decreased to: {brush_size}px")
                            last_gesture_time = current_time_gesture
            else:
                # No hand detected
                prev_x, prev_y = None, None
                st.session_state.current_mode = "NO SIGNAL"
                action_indicator.warning("📡 No hand detected - show your hand to the camera")
            
            # Update status displays
            status_mode.markdown(f"**Mode:** {st.session_state.current_mode}")
            status_fps.markdown(f"**FPS:** {int(fps)}")
            status_color.markdown(f"**Color:** {selected_color_name} | **Size:** {brush_size}px")
            
            # Combine canvas with camera feed
            if np.any(st.session_state.canvas):
                # Create mask for non-black pixels
                mask = cv2.cvtColor(st.session_state.canvas, cv2.COLOR_BGR2GRAY) > 0
                display_frame[mask] = st.session_state.canvas[mask]
            
            # Add simple HUD text on frame
            cv2.putText(display_frame, f"Mode: {st.session_state.current_mode}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Color: {selected_color_name}", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(display_frame, f"Size: {brush_size}px", (10, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Convert to RGB for display
            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_rgb, channels="RGB", use_container_width=True)
            
            # Save file if requested
            if save_btn:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"toyo_drawing_{timestamp}.png"
                cv2.imwrite(filename, st.session_state.canvas)
                st.sidebar.success(f"Saved: {filename}")
                action_indicator.success(f"💾 Drawing saved as {filename}")
                save_btn = False
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        st.info("System shutdown complete")