"""
T.O.Y.O. AIR CANVAS - Main Application
Developer: Elijah Abolaji
"""
import cv2
import streamlit as st
import time
from modules.gesture_detector import GestureDetector
from modules.shape_detector import ShapeDetector
from modules.canvas_manager import CanvasManager
from modules.ui_components import UIComponents

# Page config
st.set_page_config(
    layout="wide", 
    page_title="T.O.Y.O. Air Canvas",
    page_icon="✍️",
    initial_sidebar_state="expanded"
)

# CSS (keep minimal)
st.markdown("""
<style>
    .stApp { background: #0a0a0a; }
    [data-testid="stSidebar"] { background: #0a0a0a; border-right: 1px solid #333; }
    .stButton > button { background: #1a1a1a; color: #fff; border: 1px solid #333; border-radius: 0px; }
    h1 { font-size: 1.8rem !important; color: #fff; text-align: center; margin-top: 0.5rem !important; }
    div.block-container { padding: 1rem; padding-top: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'gesture_detector' not in st.session_state:
        st.session_state.gesture_detector = GestureDetector()
        st.session_state.shape_detector = ShapeDetector()
        st.session_state.canvas_manager = CanvasManager()
        st.session_state.canvas_manager.set_shape_detector(st.session_state.shape_detector)
        st.session_state.current_mode = "STANDBY"
        st.session_state.last_action_time = time.time()

# Main function
def main():
    init_session_state()
    
    # Render UI
    sidebar_controls = UIComponents.render_sidebar()
    display_components = UIComponents.render_main_display()
    
    # Get controls
    brush_color = sidebar_controls['color']
    brush_color_name = sidebar_controls['color_name']
    brush_size = sidebar_controls['size']
    camera_width = sidebar_controls['camera_width']
    camera_height = sidebar_controls['camera_height']
    auto_perfect = sidebar_controls['auto_perfect']
    
    # Resize canvas if needed
    st.session_state.canvas_manager.resize(camera_width, camera_height)
    
    # Handle button actions
    if sidebar_controls['clear']:
        st.session_state.canvas_manager.clear()
        display_components['action_indicator'].info("🔄 Canvas Reset!")
    
    if sidebar_controls['undo']:
        if st.session_state.canvas_manager.undo():
            display_components['action_indicator'].success("↩️ Undo successful")
        else:
            display_components['action_indicator'].warning("Nothing to undo")
    
    # Main camera loop
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
    
    try:
        while not sidebar_controls['stop']:
            success, frame = cap.read()
            if not success:
                st.error("Camera not available")
                break
            
            # Process frame
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (camera_width, camera_height))
            h, w, _ = frame.shape
            
            # Detect hand gestures
            hand_data = st.session_state.gesture_detector.process_frame(frame)
            
            # Prepare display frame
            display_frame = frame.copy()
            
            if hand_data['detected']:
                x, y = hand_data['x'], hand_data['y']
                gesture = hand_data['gesture']
                action = hand_data['action_desc']
                fingers = hand_data['fingers']
                hand_landmarks = hand_data['hand_landmarks']
                
                # Draw ALL hand landmarks and green dots on fingers!
                display_frame = st.session_state.gesture_detector.draw_hand_landmarks(
                    display_frame, hand_landmarks, fingers, w, h, brush_color
                )
                
                # Draw extra cursor effects based on gesture
                if gesture == "DRAW":
                    # Draw energy ring around index finger
                    cv2.circle(display_frame, (x, y), brush_size + 5, brush_color, 2)
                    cv2.circle(display_frame, (x, y), brush_size + 8, (255, 255, 255), 1)
                    
                    # Draw line on canvas
                    current_x, current_y, prev = st.session_state.gesture_detector.get_drawing_coordinates(hand_data)
                    if prev[0] is not None and prev[1] is not None:
                        st.session_state.canvas_manager.draw_line(
                            prev[0], prev[1], current_x, current_y, brush_color, brush_size
                        )
                    
                    st.session_state.current_mode = "DRAW"
                    display_components['action_indicator'].info(f"🎨 {action} | {brush_color_name} | {brush_size}px")
                    
                elif gesture == "ERASE":
                    # Draw eraser effect
                    cv2.circle(display_frame, (x, y), 35, (0, 0, 255), 3)
                    cv2.circle(display_frame, (x, y), 30, (0, 0, 255), 1)
                    st.session_state.canvas_manager.erase(x, y, 30)
                    st.session_state.gesture_detector.reset_drawing()
                    st.session_state.current_mode = "ERASE"
                    display_components['action_indicator'].warning(f"🧽 {action}")
                    
                elif gesture == "RESET":
                    if st.session_state.gesture_detector.can_trigger_gesture():
                        st.session_state.canvas_manager.clear()
                        display_components['action_indicator'].error(f"🔄 {action}")
                    st.session_state.current_mode = "RESET"
                    
                elif gesture in ["COLOR_CYCLE", "COLOR_NEXT", "COLOR_PREV"]:
                    if st.session_state.gesture_detector.can_trigger_gesture():
                        display_components['action_indicator'].success(f"🎨 {action}")
                        
                elif gesture in ["SIZE_UP", "SIZE_DOWN"]:
                    if st.session_state.gesture_detector.can_trigger_gesture():
                        display_components['action_indicator'].info(f"📏 {action}")
                        
                elif gesture == "STANDBY":
                    st.session_state.gesture_detector.reset_drawing()
                    st.session_state.current_mode = "STANDBY"
                    display_components['action_indicator'].info(f"💤 {action}")
                    
                else:
                    # Unknown gesture - just show landmarks
                    cv2.circle(display_frame, (x, y), 8, (100, 100, 100), -1)
                    st.session_state.gesture_detector.reset_drawing()
                    
                # Add gesture name on screen
                cv2.putText(display_frame, f"Gesture: {gesture}", (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Show finger status
                finger_status = "✊"
                if gesture == "DRAW":
                    finger_status = "☝️ DRAWING"
                elif gesture == "ERASE":
                    finger_status = "✌️ ERASING"
                elif gesture == "STANDBY":
                    finger_status = "✊ STANDBY"
                elif gesture == "RESET":
                    finger_status = "🖐️ RESET"
                    
                cv2.putText(display_frame, finger_status, (10, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
            else:
                st.session_state.current_mode = "NO SIGNAL"
                display_components['action_indicator'].warning("📡 No hand detected - show your hand to the camera")
                cv2.putText(display_frame, "No Hand Detected", (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Auto-perfect shape detection
            if auto_perfect and st.session_state.shape_detector.should_perfect_shape(
                st.session_state.shape_detector.stroke_buffer
            ):
                shape_type, params = st.session_state.shape_detector.detect_shape(
                    st.session_state.shape_detector.stroke_buffer
                )
                if shape_type:
                    st.session_state.canvas_manager.save_state()
                    st.session_state.shape_detector.clear_buffer()
                    st.session_state.canvas_manager.perfect_drawn_shape()
                    display_components['action_indicator'].success(f"✨ Auto-corrected to {shape_type}!")
            
            # Update status displays
            display_components['status_mode'].markdown(f"**Mode:** {st.session_state.current_mode}")
            display_components['status_fps'].markdown(f"**FPS:** {int(hand_data['fps'])}")
            display_components['status_info'].markdown(f"**Color:** {brush_color_name} | **Size:** {brush_size}px")
            
            # Blend canvas with frame
            display_frame = st.session_state.canvas_manager.blend_with_frame(display_frame)
            
            # Add HUD text
            cv2.putText(display_frame, f"Mode: {st.session_state.current_mode}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Color: {brush_color_name}", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(display_frame, f"Size: {brush_size}px", (10, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Save drawing
            if sidebar_controls['save']:
                filename = st.session_state.canvas_manager.save_drawing()
                display_components['action_indicator'].success(f"💾 Saved as {filename}")
                sidebar_controls['save'] = False  # Reset
            
            # Display frame
            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            display_components['frame_placeholder'].image(display_rgb, channels="RGB", use_container_width=True)
            
            # Small delay to prevent excessive CPU usage
            time.sleep(0.01)
            
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()