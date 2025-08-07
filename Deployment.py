import streamlit as st
from io import BytesIO
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import os
from Models import (
    model_Pose_Detection,
    model_multi_Object_detection,
    model_Classification,
    model_Segmentation,
)

# Initialize session state for video
if "video_processed" not in st.session_state:
    st.session_state.video_processed = False
if "video_path" not in st.session_state:
    st.session_state.video_path = None

# Title
st.title("🔍 YOLOv8 Detection App")

# Task selection
task = st.selectbox("Select Detection Type:", ["Pose Detection", "Multi-Object Detection", "Classification", "Segmentation"])
input_type = st.radio("Choose Input Type:", ["Image", "Video", "Webcam"])

# Model selection
if task == "Pose Detection":
    model = model_Pose_Detection
elif task == "Multi-Object Detection":
    model = model_multi_Object_detection
elif task == "Classification":
    model = model_Classification
elif task == "Segmentation":
    model = model_Segmentation

# IMAGE
if input_type == "Image":
    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_image is not None:
        img = Image.open(uploaded_image)
        img_np = np.array(img)
        results = model.predict(img_np)
        result_img = results[0].plot()
        st.image(result_img, caption=f"{task} Result", use_container_width=True)

        # Convert the result image (numpy array) to bytes
        result_pil = Image.fromarray(result_img)
        img_buffer = BytesIO()
        result_pil.save(img_buffer, format="PNG")
        img_bytes = img_buffer.getvalue()

        # Add download button
        st.download_button(
            label="📥 Download Processed Image",
            data=img_bytes,
            file_name="processed_output.png",
            mime="image/png",
        )


# ✅ VIDEO
elif input_type == "Video":
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if uploaded_video is not None and not st.session_state.video_processed:
        with st.spinner("⏳ Processing video..."):
            # Save to temp file
            input_temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            input_temp_file.write(uploaded_video.read())
            input_temp_file.close()

            # Read input video
            cap = cv2.VideoCapture(input_temp_file.name)
            fps = int(cap.get(cv2.CAP_PROP_FPS)) # to get frames per second
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # to get the resolution of the video ==> width
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # ==> Height
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) #Total number of frames to update the progress bar 


            # Output path
            output_path = os.path.join(os.getcwd(), "processed_output.mp4") # getcwd == get current working directory 
            fourcc = cv2.VideoWriter_fourcc(*"mp4v") # A FourCC (Four-Character Code) is a 32-bit identifier for a video codec ==> short for compressor-decompressor
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            progress_bar = st.progress(0)

            frame_count = 0
            while cap.isOpened(): # The video file was successfully opened 
                ret, frame = cap.read()
                if not ret:
                    break
                results = model.predict(frame) # returns a list with 1 item
                annotated = results[0].plot() #Because you're processing one frame per loop iteration
                # Annotated = the original frame + visualized detections drawn on top.

                out.write(annotated) # Saves the annotated frame into the output video

                frame_count += 1
                progress_bar.progress(min(frame_count / total_frames, 1.0)) # to update the progress bar

            cap.release() # It frees the resources associated with the video file (like memory, file locks, and camera hardware if you're capturing live).
            out.release() # It finalizes and closes the output video file.


            st.session_state.video_processed = True # saying that it completed processing
            st.session_state.video_path = output_path # giving it the path of the output video
            st.success("✅ Video processing complete!")

    # Only show download button if video was processed
    if st.session_state.video_processed and st.session_state.video_path:
        with open(st.session_state.video_path, "rb") as file: #rb ==> read binary And with block ensures the file is automatically closed after reading.
            video_bytes = file.read() # Read the entire video file into memory as bytes.

        st.download_button(
            label="📥 Download Processed Video",
            data=video_bytes,
            file_name="processed_output.mp4",
            mime="video/mp4", #MIME: Multipurpose Internet Mail Extensions It tells the browser or application what type of content it's dealing with


        )

# 🎥 WEBCAM MODE (OpenCV-style control with 'q' to quit)
elif input_type == "Webcam":
    run_webcam = st.button("Start Webcam")

    if run_webcam:
        cap = cv2.VideoCapture(0)  # 0 is the default webcam
        stframe = st.empty() # Creates an empty placeholder in the Streamlit UI.
        # Reserve a spot in the app to show frames from the webcam — and I’ll keep updating it as the webcam runs.

        st.info("Press 'Q' in the webcam window to stop.") 

        while cap.isOpened(): # Starts a loop as long as the webcam is running and accessible.
            ret, frame = cap.read()
            if not ret:
                st.error("❌ Failed to capture frame.")
                break

            results = model.predict(frame)
            frame = results[0].plot()

            stframe.image(frame, channels="BGR") # channels="BGR" is important because OpenCV uses BGR instead of RGB.

           # Show frame in OpenCV window and wait for key
            cv2.imshow("Webcam - Press Q to Quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): # It returns an integer, which is the key code (ASCII) of the key pressed.
               break

        cap.release() # When you're done capturing frames, you must free up system resources (like the camera).
        cv2.destroyAllWindows() # Closes all OpenCV GUI windows that were opened using cv2.imshow()
