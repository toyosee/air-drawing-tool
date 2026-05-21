"""
UI components for Streamlit interface
"""
import streamlit as st

class UIComponents:
    @staticmethod
    def render_sidebar():
        """Render the sidebar with all controls"""
        with st.sidebar:
            st.markdown("**T.O.Y.O. Air Canvas**")
            st.markdown("---")
            
            # Brush Controls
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
            
            selected_color = st.selectbox("Color", list(COLOR_OPTIONS.keys()))
            brush_color = COLOR_OPTIONS[selected_color]
            brush_size = st.slider("Size", 1, 30, 5)
            
            st.markdown("---")
            
            # Shape Detection Settings
            st.markdown("**Shape Detection**")
            auto_perfect = st.checkbox("Auto-perfect Shapes", value=True)
            shape_sensitivity = st.slider("Shape Sensitivity", 1, 10, 5)
            
            st.markdown("---")
            
            # Camera Settings
            st.markdown("**Camera**")
            camera_width = st.slider("Width", 320, 1280, 640, 50)
            camera_height = st.slider("Height", 240, 720, 480, 30)
            
            st.markdown("---")
            
            # Gesture Guide
            st.markdown("**Gesture Guide**")
            st.markdown("""
            | Gesture | Action |
            |---------|--------|
            | ☝️ Index | **Draw** |
            | ✌️ Peace | **Erase** |
            | ✊ Fist | **Standby** |
            | 🖐️ Open | **Reset** |
            | 🤘 Horns | **Undo** |
            | 👍 Thumb | **Perfect Shape** |
            """)
            
            st.markdown("---")
            
            # Control Buttons
            col1, col2 = st.columns(2)
            with col1:
                clear_btn = st.button("Reset Canvas", use_container_width=True)
            with col2:
                save_btn = st.button("Save Drawing", use_container_width=True)
            
            undo_btn = st.button("↩️ Undo", use_container_width=True)
            stop_btn = st.button("Exit", use_container_width=True)
            
            return {
                'color': brush_color,
                'color_name': selected_color,
                'size': brush_size,
                'camera_width': camera_width,
                'camera_height': camera_height,
                'clear': clear_btn,
                'save': save_btn,
                'undo': undo_btn,
                'stop': stop_btn,
                'auto_perfect': auto_perfect,
                'shape_sensitivity': shape_sensitivity
            }
    
    @staticmethod
    def render_main_display():
        """Render the main display area"""
        st.markdown("# T.O.Y.O. Air Canvas")
        st.markdown("")
        
        main_col = st.columns([1, 2, 1])[1]
        with main_col:
            frame_placeholder = st.empty()
            action_indicator = st.empty()
            
            status_row = st.columns(3)
            status_mode = status_row[0].empty()
            status_fps = status_row[1].empty()
            status_info = status_row[2].empty()
            
        return {
            'frame_placeholder': frame_placeholder,
            'action_indicator': action_indicator,
            'status_mode': status_mode,
            'status_fps': status_fps,
            'status_info': status_info
        }