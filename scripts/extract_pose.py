import cv2
import os
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.tasks.vision.PoseLandmarker
mp_base_options = mp.tasks.BaseOptions
mp_vision = mp.tasks.vision

model_path = "pose_landmarker.task"  # we will download this

base_options = mp_base_options(model_asset_path=model_path)
options = mp_vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False
)

pose = mp_pose.create_from_options(options)

frames_dir = "data/frames"
pose_output_dir = "data/pose_data"

os.makedirs(pose_output_dir, exist_ok=True)

for video_folder in os.listdir(frames_dir):
    video_path = os.path.join(frames_dir, video_folder)
    output_path = os.path.join(pose_output_dir, video_folder)
    os.makedirs(output_path, exist_ok=True)

    for frame_file in os.listdir(video_path):
        frame_path = os.path.join(video_path, frame_file)
        image = cv2.imread(frame_path)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = pose.detect(mp_image)

        if result.pose_landmarks:
            landmarks = []
            for landmark in result.pose_landmarks[0]:
                landmarks.append([landmark.x, landmark.y, landmark.z])

            np.save(os.path.join(output_path, frame_file.replace(".jpg", ".npy")), landmarks)

print("Pose extraction complete.")