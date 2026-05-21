import os
import urllib.request

def download_mediapipe_model():
    # URL to the official MediaPipe Hand Landmarker model
    model_url = "https://googleapis.com"
    filename = "hand_landmarker.task"

    print(f"Checking for {filename}...")
    
    if os.path.exists(filename):
        print(f"🎉 Model already exists in this folder! You are ready to run your app.")
        return

    try:
        print("📥 Downloading model asset file (approx. 5.6 MB)...")
        
        # Custom headers to prevent blocking by firewalls
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(model_url, headers=headers)
        
        with urllib.request.urlopen(req) as response, open(filename, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
            
        print(f"✅ Success! Saved to: {os.path.abspath(filename)}")
        print("🚀 You can now run your Streamlit app.")
        
    except Exception as e:
        print(f"❌ Error downloading the model: {e}")
        print("Please check your internet connection or download it manually from:")
        print(model_url)

if __name__ == "__main__":
    download_mediapipe_model()
