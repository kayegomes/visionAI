# ✋ VisionAI: Advanced Hand Gesture Recognition System

![Project Preview](https://raw.githubusercontent.com/google/mediapipe/master/docs/images/hand_landmarks.png) 
*Visualizing Hand Landmarks using MediaPipe Intelligence.*

VisionAI is a high-performance, real-time computer vision application designed to recognize complex hand gestures. Built with a modern tech stack (FastHTML, MediaPipe, Scikit-Learn), it offers a premium user experience featuring glassmorphism design, real-time WebSocket communication, and dual-hand gesture synchronization.

---

## 🌟 Key Features

- **🚀 Real-time Processing**: Sub-millisecond hand landmark detection via MediaPipe.
- **🧠 Custom ML Architecture**: Integrated Scikit-Learn Random Forest classifier for custom gesture recognition.
- **✋ Dual-Hand Synchronization**: Exclusive "Gesture Match" logic—detects when both hands perform the same gesture and triggers specific visual responses.
- **🖥️ Dual Interface Support**: 
  - **FastHTML WebApp**: Ultra-lightweight architecture using WebSockets for raw video streaming.
  - **Streamlit Dashboard**: Rich data-focused interface with interactive controls.
- **🎨 Premium UI/UX**: Dark mode, glassmorphism effects, dynamic FPS counter, and responsive layouts.
- **⚙️ Dynamic Controls**: Real-time adjustment of image quality and toggleable AI landmarks.

---

## 🛠️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Core Intelligence** | [MediaPipe](https://mediapipe.dev/) (Hand Landmarker Task) |
| **Machine Learning** | [Scikit-Learn](https://scikit-learn.org/) (Custom Models) |
| **Web Infrastructure** | [FastHTML](https://fasthtml.io/) & [Streamlit](https://streamlit.io/) |
| **Communication** | [WebSockets](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API) (Low Latency) |
| **Package Management** | [UV](https://github.com/astral-sh/uv) (Blazing fast Python workflow) |
| **Imaging** | [OpenCV](https://opencv.org/) & [Numpy](https://numpy.org/) |

---

## 📂 Project Structure

```text
├── assets/                 # Frontend assets
│   ├── images/gestures/    # Match indicator images
│   ├── fasthtml_style.css  # Premium UI styles
│   ├── style.css           # Streamlit styles
│   └── webcam.js           # Client-side video/socket logic
├── core/                   # Application Core Logic
│   ├── gesture_recognizer.py # AI/ML processing class
│   └── webcam_mediapipe.py # Local OpenCV test script
├── models/                 # AI Models (Auto-downloaded)
│   ├── hand_gesture_model.pkl # Scikit-Learn custom weights
│   └── hand_landmarker.task   # MediaPipe hand landmarks
└── fasthtml_app.py         # Main Web Application entry
```

---

## 🚀 Getting Started

This project uses `uv` for ultra-fast dependency management and environment isolation.

### 1. Prerequisites
Ensure you have [uv](https://github.com/astral-sh/uv) installed.

### 2. Setup & Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/visionai-gesture-recognition
cd visionai-gesture-recognition

# Install dependencies and sync environment
uv sync
```

### 3. Running the Application

#### **A. Premium Web Application (Recommended)**
```powershell
uv run fasthtml_app.py
```
Open `http://localhost:5001` in your browser.

#### **B. Streamlit Dashboard**
```powershell
uv run streamlit run app.py
```

---

## 💡 How it Works

1. **Extraction**: The client (browser) captures the frame via `getUserMedia` and sends it as a compressed JPEG through a **WebSocket**.
2. **Recognition**: The backend decodes the frame and uses **MediaPipe** to extract 63 coordinate points (x, y, z) for 21 hand landmarks.
3. **Classification**: These landmarks are fed into a **Random Forest Classifier** which predicts the specific gesture (e.g., Peace, Rock, Hangloose).
4. **Synchronization**: The system verifies if both hands are present and performing the same gesture.
5. **Feedback**: Results are returned as a JSON object containing the processed image + metadata, which the frontend uses to update the UI and UI-based "Matches" without lag.

---

## 🤝 Contact & Portfolio

Developed with ❤️ by **[Lincoln Kaye Gomes]**.  
*Looking for impact-driven AI/Computer Vision roles.*

- **LinkedIn**: [https://www.linkedin.com/in/lincoln-kaye-gomes-b89a44184]
- **Portfolio**: [https://github.com/kayegomes]
- **Email**: [lincolnkaye@hotmail.com]
