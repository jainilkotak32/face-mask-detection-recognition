import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path so we can import backend
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend import FaceEncodingManager, FaceRecognizer, FaceExtractor
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.applications.xception import preprocess_input as preprocess_input_xception
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_input_mobilenet
# from tf_keras.models import load_model
from tensorflow.keras.models import load_model
import face_recognition
import imutils
import os
from datetime import datetime
import threading
from collections import deque

# Load models
@st.cache_resource
def load_face_detector():
    prototxtPath = "models/face_detection/deploy.prototxt"
    weightsPath = "models/face_detection/res10_300x300_ssd_iter_140000.caffemodel"
    return cv2.dnn.readNet(prototxtPath, weightsPath)

@st.cache_resource
def load_mask_model_mobilenet():
    return load_model("models/mask_detection/mobilenetv2_fold05_best.h5") # mask_detector(2).h5

@st.cache_resource
def get_recognizer():
    return FaceRecognizer()

@st.cache_resource
def get_face_extractor():
    return FaceExtractor()

net = load_face_detector()
mask_model_mobilenet = load_mask_model_mobilenet()
recognizer = get_recognizer()
face_extractor = get_face_extractor()

# Helper functions for image processing

def process_mask_image(image: np.ndarray):
    # Downscale for faster processing
    img_small = cv2.resize(image, (0, 0), fx=0.75, fy=0.75)
    
    results = face_extractor.extract_faces_from_image(img_small, top_half_only=False)

    for face_data in results:
        face = face_data['face_image']
        face = cv2.resize(face, (192, 192))
        face = preprocess_input_mobilenet(face)
        face = np.expand_dims(face, axis=0)
        pred = mask_model_mobilenet.predict(face, verbose=0)[0]
        (mask, withoutMask) = pred
        top, right, bottom, left = face_data['box']
        label = "Masked" if mask > 0.8 else "No Mask"
        color = (0, 255, 0) if label == "Masked" else (0, 0, 255)
        conf = round(max(mask, withoutMask) * 100, 2)
        label = label + f": {conf}%"
        cv2.putText(img_small, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.rectangle(img_small, (left, top), (right, bottom), color, 2)

    return img_small

def process_face_recog(image: np.ndarray):
    # Downscale for faster processing
    img_small = cv2.resize(image, (0, 0), fx=0.75, fy=0.75)
    
    # Face recognition
    results = recognizer.recognize_faces_in_frame(img_small)

    # Mask detection and Drawing Results
    for face_data in results:
        face = face_data['face_image']
        face = cv2.resize(face, (192, 192))
        face = preprocess_input_mobilenet(face)
        face = np.expand_dims(face, axis=0)
        pred = mask_model_mobilenet.predict(face, verbose=0)[0]
        top, right, bottom, left = face_data['box']
        (mask, withoutMask) = pred
        name = face_data['name']
        color = (0, 255, 0) if (name != "Unknown" or (mask > 0.8)) else (0, 0, 255)
        mask_label = "Masked" if mask > 0.8 else "Not Masked"
        label = f"Hi {name},\nYou are {mask_label}"
        cv2.rectangle(img_small, (left, top), (right, bottom), color, 2)
        splitted_label = label.split('\n')
        splitted_label.reverse()
        text_dy = 12
        for i, line in enumerate(splitted_label):
            y = top - 10 - (i*text_dy)
            cv2.putText(img_small, line, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img_small


# UI
st.set_page_config(page_title="Face Mask Detection System", layout="wide")
st.title("🛡️ Face Mask Detection and Recognition System")
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
option = st.sidebar.selectbox(
    "Choose Functionality",
    ["Home", "Live Face Recognition", "Image Face Recognition", "Live Mask Detection", "Image Mask Detection", "Manage Known Faces"]
)

if option == "Home":
    st.header("Welcome to the Face Mask Detection System")
    st.write("""
    This application provides real-time and image-based detection of face masks and face recognition.
    
    **Features:**
    - **Live Face Recognition:** Real-time webcam feed with face detection and recognition.
    - **Image Face Recognition:** Upload an image for face detection and recognition.
    - **Live Mask Detection:** Real-time webcam feed for mask detection.
    - **Image Mask Detection:** Upload an image for mask detection.
    - **Manage Known Faces:** Add, view, and remove known faces for recognition.
    
    Select an option from the sidebar to get started.
    """)
    st.image("https://via.placeholder.com/800x400?text=Face+Mask+Detection+System", use_container_width=True)


elif option == "Manage Known Faces":
    st.header("👥 Manage Known Faces")
    st.write("Add new faces or manage existing ones for recognition.")
    
    mgmt_tab1, mgmt_tab2, mgmt_tab3 = st.tabs(["Add New Face", "View Known Faces", "Delete Face"])
    
    with mgmt_tab1:
        st.subheader("Add New Face")
        person_name = st.text_input("Person Name:")
        uploaded_img = st.file_uploader("Upload face image", type=["jpg", "jpeg", "png"], key="add_face")
        
        if uploaded_img and person_name:
            image = Image.open(uploaded_img)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Image")
            
            with col2:
                if st.button("Add Face"):
                    try:
                        faces = face_extractor.extract_faces_from_image(image)
                        if faces:
                            face_enc = faces[0]['encoding']
                            FaceEncodingManager().add_face(person_name, face_enc)
                            st.cache_resource.clear()
                            st.success(f"✅ Added face for {person_name}!")
                            st.rerun()
                        else:
                            st.error("❌ No face detected in image. Please use a clear face image.")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    
    with mgmt_tab2:
        st.subheader("Known Faces")
        mgr = FaceEncodingManager()
        known_people = mgr.list_known_people()
        
        if known_people:
            for person in known_people:
                count = mgr.count_faces(person)
                st.info(f"**{person}** - {count} encoding(s) stored")
        else:
            st.warning("No known faces stored yet. Add one to get started!")
    
    with mgmt_tab3:
        st.subheader("Delete Face")
        mgr = FaceEncodingManager()
        known_people = mgr.list_known_people()
        
        if known_people:
            person_to_delete = st.selectbox("Select person to delete:", known_people)
            if st.button("Delete All Faces for This Person", key="delete_person"):
                mgr.delete_person(person_to_delete)
                st.success(f"✅ Deleted all faces for {person_to_delete}!")
                st.rerun()
        else:
            st.warning("No known faces to delete.")


elif option == "Live Face Recognition":
    st.header("📹 Live Face Recognition")
    st.write("Real-time face recognition and mask detection from your webcam.")
    
    # Create two columns for layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Live Feed")

        def FaceRecogCallback(frame):
            image = frame.to_ndarray(format="bgr24")
            image = process_face_recog(image)
            return av.VideoFrame.from_ndarray(image, format="bgr24")
        
        webrtc_streamer(
            key="face-recognition-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration(iceServers=[{"urls": ["stun:stun.l.google.com:19302"]}]),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
            video_frame_callback=FaceRecogCallback,
        )
    
    with col2:
        st.subheader("Stats")
        st.info("""
        **Live Face Recognition**
        - Real-time processing
        - Multi-face detection
        - Recognition with distance
        - Mask detection overlay
        """)


elif option == "Image Face Recognition":
    st.header("🖼️ Image Face Recognition")
    st.write("Upload an image to detect and recognize faces.")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = np.array(Image.open(uploaded_file))
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Processed Image")
            if st.button("Recognize Faces"):
                with st.spinner("Processing..."):
                    processed = process_face_recog(image)
                st.image(processed, use_container_width=True)


elif option == "Live Mask Detection":
    st.header("📹 Live Mask Detection")
    st.write("Real-time mask detection from your webcam feed.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Live Feed")

        def MaskDetCallback(frame):
            image = frame.to_ndarray(format="bgr24")
            image = process_mask_image(image)
            return av.VideoFrame.from_ndarray(image, format="bgr24")
        
        webrtc_streamer(
            key="mask-detection-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration(iceServers=[{"urls": ["stun:stun.l.google.com:19302"]}]),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
            video_frame_callback=MaskDetCallback,
        )
    
    with col2:
        st.subheader("Stats")
        st.info("""
        **Live Mask Detection**
        - Real-time detection
        - 60+ FPS performance
        - Confidence scores
        - Color-coded results
        """)


elif option == "Image Mask Detection":
    st.header("🖼️ Image Mask Detection")
    st.write("Upload an image to detect face masks.")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = np.array(Image.open(uploaded_file))
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Processed Image")
            if st.button("Detect Masks"):
                with st.spinner("Processing..."):
                    processed = process_mask_image(image)
                st.image(processed, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("Face Mask Detection System")
