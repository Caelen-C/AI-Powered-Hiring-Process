import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import moviepy.editor as mp
import librosa
import numpy as np
import whisper
import opensmile
import cv2
import mediapipe as mpipe
import ffmpeg
from openai import OpenAI
import os
from dotenv import load_dotenv
from pydub import AudioSegment, effects
import re
import subprocess
from open_face.output.shifty_eyes_tracking import shifty_subprocess
from open_face.output.eye_contact import track_eye_contact
from deepface import DeepFace
from collections import Counter
from spoof_mod.spoof_mod.part7_anti_spoofing import spoof_video
from part2_audio_analysis import ConfidenceAssessmentSystem
from typing import Dict, List, Tuple, Optional
import logging


load_dotenv()  # Load environment variables from the .env file

# Now you can access the variables
api_key = os.getenv('DEEPSEEK_API_KEY')

mp_face_mesh = mpipe.solutions.face_mesh
mp_pose = mpipe.solutions.pose
mp_hands = mpipe.solutions.hands
mp_drawing = mpipe.solutions.drawing_utils

def audio_analysis(audio_path: str) -> Dict:
    """Returns confidence score with analysis and transcription for the provided audio path"""
    system = ConfidenceAssessmentSystem()
    system.load_system("model_2.pkl")
    result, transcription = system.assess_confidence(audio_path)
    return result, transcription

def convert_webm_to_mp4(input_path, output_path):
    cmd = [
        'ffmpeg',
        '-i', input_path,
        '-c:v', 'mpeg4',  # fallback video codec
        '-q:v', '5',  # quality setting
        '-c:a', 'aac',  # audio codec
        '-y',
        output_path
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"Conversion successful: {output_path}")
    except subprocess.CalledProcessError as e:
        print("FFmpeg error:", e)

# # Example usage:
# video_path = "high_confidence2.0.mp4"
# audio_path = extract_audio(video_path)
# transcription = transcribe_audio(audio_path)
# features = extract_features(audio_path)
# speech_analysis_score = assess_confidence(features)
# print(f"Confidence Score for {video_path} (out of 100): {speech_analysis_score}")

# Initialize MediaPipe Face and Pose modules
# def eye_tracking_score(video_path):
#     global hand_total_frames, hand_detected_frames
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print("Error: Could not open video file")
#         return None
#
#     # Reset counters
#     eye_contact_frames = 0
#     total_frames = 0
#     hand_total_frames = 0
#     hand_detected_frames = 0
#
#     with mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh, \
#             mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
#             mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
#
#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break
#
#             total_frames += 1
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#
#             # Process all detectors
#             face_results = face_mesh.process(rgb_frame)
#             pose_results = pose.process(rgb_frame)
#             hand_results = hands.process(rgb_frame)
#
#             h, w, _ = frame.shape
#
#             # Eye contact detection
#             if face_results.multi_face_landmarks:
#                 for face_landmarks in face_results.multi_face_landmarks:
#                     left_eye = np.mean([[face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h]
#                                         for i in [33, 133]], axis=0)
#                     right_eye = np.mean([[face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h]
#                                          for i in [362, 263]], axis=0)
#                     face_center = np.mean([[face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h]
#                                            for i in range(468)], axis=0)
#
#                     eye_distance = np.linalg.norm(left_eye - face_center) + np.linalg.norm(right_eye - face_center)
#                     threshold = w * 0.17  # Adjust as needed
#
#                     eye_contact = "Eye Contact" if eye_distance < threshold else "Looking Away"
#                     color = (0, 255, 0) if eye_contact == "Eye Contact" else (0, 0, 255)
#
#                     if eye_contact == "Eye Contact":
#                         eye_contact_frames += 1
#
#                     cv2.putText(frame, eye_contact, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
#
#                     # Hand tracking
#                     analyze_hands(hand_results, frame)
#
#
#                     # Display frame
#                     cv2.imshow('Eye + Hand Tracking', frame)
#                     if cv2.waitKey(1) & 0xFF == ord('q'):
#                         break
#
#     # Calculate metrics
#     if total_frames > 0:
#         eye_contact_percentage = (eye_contact_frames / total_frames) * 100
#         hand_detection_percentage = (hand_detected_frames / hand_total_frames) * 100 if hand_total_frames > 0 else 0
#         print(f"Eye Contact: {eye_contact_percentage:.2f}% | Hand Visibility: {hand_detection_percentage:.2f}%")
#     else:
#         print("No frames processed.")
#
#     cap.release()
#     cv2.destroyAllWindows()
#     return eye_contact_percentage, hand_detection_percentage


def hand_head_tracking(video_path):
    global total_frames, tilted_head_frames
    global hand_total_frames, hand_detected_frames

    # Initialize counters
    total_frames = 0
    tilted_head_frames = 0
    hand_total_frames = 0
    hand_detected_frames = 0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
            mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            # Run pose and hand detection
            pose_results = pose.process(image)
            hand_results = hands.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Head movement analysis
            if pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks.landmark
                analyze_head_movement(landmarks, image)

            # Hand visibility analysis
            analyze_hands(hand_results, image)

            # Show annotated frame (optional)
            cv2.imshow('Video Analysis', image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Summary stats
    head_tilt_percent = tilted_head_frames / total_frames * 100 if total_frames > 0 else 0
    hand_visibility_percent = (hand_detected_frames / hand_total_frames) * 100 if hand_total_frames > 0 else 0

    print(f"Head Tilt Percentage: {head_tilt_percent:.2f}")
    print(f"Hand Visibility: {hand_visibility_percent:.2f}%")


    cap.release()
    cv2.destroyAllWindows()
    return hand_visibility_percent,head_tilt_percent


def analyze_hands(results_hands, image):
    global hand_total_frames, hand_detected_frames
    hand_total_frames += 1

    if results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        hand_detected_frames += 1
        cv2.putText(image, f'Hand(s) Visible: {len(results_hands.multi_hand_landmarks)}', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
    else:
        cv2.putText(image, f'Hands: Not Visible', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 200), 2)

def analyze_head_movement(landmarks, image):
    global total_frames, tilted_head_frames
    total_frames += 1

    ear_left = [landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].x,
                landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].y]
    ear_right = [landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value].y]

    head_tilt = abs(ear_left[1] - ear_right[1])
    is_tilted = head_tilt >= 0.03
    if is_tilted:
        tilted_head_frames += 1

    head_label = "Straight" if not is_tilted else "Tilted"
    cv2.putText(image, f'Head: {head_label}', (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


# eye_contact_percentage = eye_tracking_score(video_path)

# if eye_contact_percentage is None or speech_analysis_score is None :
#     print("No input")
# else:
#     # Weightage
#     speech_weight = 0.70  # 70% weight for speech analysis
#     eye_contact_weight = 0.30  # 30% weight for eye contact

#     # Calculate overall confidence rating
#     overall_confidence_rating:float = (speech_analysis_score * speech_weight) + (eye_contact_percentage * eye_contact_weight)

#     # Output the result
#     print(f"Jane's Overall Confidence Rating: {overall_confidence_rating:.2f}%")

#     if float(overall_confidence_rating) > 60:
#         print("round 3 !")
#     else:
#         print("Failed")

# ------ For Tracking number of times eyes blink ----
def calculate_ear(eye_landmarks):
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    ear = (A + B) / (2.0 * C)
    return ear

def count_blinks_with_rate(video_path):
    ear_threshold = 0.22
    mp_face_mesh = mpipe.solutions.face_mesh
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    blink_count = 0
    eye_closed = False

    cap = cv2.VideoCapture("video.mp4")
    if not cap.isOpened():
        print("Error: Could not open video file")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration_secs = frame_count / fps if fps > 0 else 1  # Avoid division by zero

    with mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    left_eye = np.array([[face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h] for i in LEFT_EYE])
                    right_eye = np.array([[face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h] for i in RIGHT_EYE])

                    left_ear = calculate_ear(left_eye)
                    right_ear = calculate_ear(right_eye)
                    avg_ear = (left_ear + right_ear) / 2.0

                    if avg_ear < ear_threshold:
                        if not eye_closed:
                            blink_count += 1
                            eye_closed = True
                    else:
                        eye_closed = False

    cap.release()
    cv2.destroyAllWindows()

    blink_rate_per_sec = blink_count / (video_duration_secs)

    blinking_result = {
        "total_blinks": blink_count,
        "video_duration_seconds": round(video_duration_secs, 2),
        "blink_rate_per_minute": round(blink_rate_per_sec, 2)
    }

    print(blinking_result)

    return round(blink_rate_per_sec, 2)


def get_interview_rating(video_path, question):

    spoof_result = spoof_video("video.mp4", "./resources/anti_spoof_models", 0)
    print(f"Spoofing result : {spoof_result}")

    if spoof_result == "fake":
        return 0, "The video recorded is deepfake."
    else:
        result, transcription = audio_analysis(video_path)
        audio_score = result['confidence_score']
        audio_analysis_result = result["analysis"]

        hand_detection_percentage, head_tilt_percent = hand_head_tracking(video_path)
        print(f"Hand Detection Percentage: {hand_detection_percentage:.2f}%")
        print(f"Head Tilt Percentage: {head_tilt_percent:.2f}%")

        blinking_per_second = count_blinks_with_rate(video_path)
        print(f"Blinking per minute: {blinking_per_second:.2f}")

        # shifty_eye_precentage = shifty_subprocess()
        # print(f"Shifty Eye Percentage Throughout the video: {shifty_eye_precentage:.2f}")

        eye_contact_percentage = track_eye_contact()
        print(f"Eye Contact Percentage: {eye_contact_percentage:.2f}%")

        happy_frames = happy_emotion_recognition(video_path, frame_interval=5)
        print(f"Eye Contact Percentage: {eye_contact_percentage:.2f}%")

        if eye_contact_percentage is None or transcription is None or audio_score is None:
            print("No input")
            return
        else:
            # Weightage
            # speech_weight = 0.70  # 70% weight for speech analysis
            # eye_contact_weight = 0.30  # 30% weight for eye contact

            # # Calculate overall confidence rating
            # overall_confidence_rating:float = (speech_analysis_score * speech_weight) + (eye_contact_percentage * eye_contact_weight)

            # Output the result

            return_text_format = '''
            **Rating:**50
            **Brief Overview:**Example overview
            '''
            client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "You are a hiring manager. You will be provided features extracted from a candidate's video interview and you are to review the features and determine the candidates level of confidence. Be concise in your answers and provide the answers as per requested by the user."
                                                f"Please help to return the answers in this format. {return_text_format}"
                     },
                    {"role": "user", "content": f"Can you answer this question as a hiring manager. A candidate was asked this question for his/her interview, {question}."
                                                f" I have features extracted from a candidates interview video, a transcript {transcription}, overall confidence from "
                                                f"speech analysis {audio_score}, with the following detailed analysis of "
                                                f"{audio_analysis_result}. Video analysis results of: "
                                                f"Maintaining eye contact for {eye_contact_percentage} percent of the interview time,"
                                                f"hand is seen for {hand_detection_percentage} percent of the interview time,"
                                                f"head is titled for {head_tilt_percent} percent of the interview time, "
                                                f"{happy_frames} percent of the time in the video the interviewee seems to be happy"
                                                f"and blinking per second of {blinking_per_second}. If there is no-little percent of hand visibility and head tilting, the candidate is doing good."
                                                f" Please use the results to assess the candidate's level of confidence, give me a rating out of 100 for this candidate and a brief overview of the candidate's interview performance? Only return exactly a 'rating' as a number and a 'brief overview'."},            ],
                stream=False
            )
            interview_rating = response.choices[0].message.content
            print(interview_rating)
            #score_section = interview_rating.split("**Rating:**")[1].strip()
            #score = score_section.split("**")[0].strip()
            #overview = interview_rating.split("**Brief Overview:**")[1].strip()
            rating_match = re.search(r"\*\*Rating:\*\*\s*(\d+)", interview_rating)
            score = int(rating_match.group(1)) if rating_match else None

            # Extract brief overview
            overview_match = re.search(r"\*\*Brief Overview:\*\*\s*(.+)", interview_rating, re.DOTALL)
            overview = overview_match.group(1).strip() if overview_match else None

            print("Score:", score)
            print("\nOverview:", overview)

            return score, overview

def extract_score(score_str):
    try:
        return int(score_str.split('/')[0])
    except (ValueError, AttributeError, IndexError):
        return None  # Handles invalid formats, non-strings, etc.

def happy_emotion_recognition(video_path, frame_interval=5):
    emotion_counts = Counter()
    cap = cv2.VideoCapture(video_path)
    frame_no = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_no % frame_interval == 0:
            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                dominant_emotion = result[0]['dominant_emotion']
                emotion_counts[dominant_emotion] += 1
            except Exception as e:
                print(f"Frame {frame_no} skipped due to error: {e}")
        frame_no += 1

    cap.release()

    total = sum(emotion_counts.values())
    happy_pct = round((emotion_counts['happy'] / total) * 100, 2) if total > 0 else 0.0

    print(f"Happy Emotion Percentage: {happy_pct}%")
    return happy_pct


# Example usage
#convert_webm_to_mp4("C://interview.webm", "video.mp4")

if __name__ == "__main__":
    question = 'tell me about yourself'
    # video = r'static\uploads\interview.webm'
    video = r"C:\Users\CaelenChin\Pictures\Camera Roll\soft_low_confidence.mp4"
    # hand_score, head_score = hand_head_tracking(video)
    # print("head_score is this : " + str(head_score))
    # print("hand score is this : " + str(hand_score))

    # result, transcription = audio_analysis(video)
    # print(f"Confidence Score: {result['confidence_score']}/100")
    # print("Analysis:", result['analysis'])
    # print("Transcription:", {transcription})

    # audio_path = extract_audio(video)
    # normalised_audio = normalize_audio(audio_path)
    # transcription = transcribe_audio(normalised_audio)
    # features = extract_features(normalised_audio)
    # speech_analysis_score = assess_confidence(features)
    #
    # imp_features = {
    #     "speech_duration": features['speech_duration'],
    #     "pitch_mean": features['pitch_mean'],
    #     "mfcc_var": features['mfcc_var'],
    #     "speech_rate": features['speech_rate'],
    #     "smile_features": {
    #         "loudness_sma3_amean": features['smile_features']['loudness_sma3_amean'],
    #         "jitterLocal_sma3nz_amean": features['smile_features']['jitterLocal_sma3nz_amean'],
    #         "HNRdBACF_sma3nz_amean": features['smile_features']['HNRdBACF_sma3nz_amean']
    #     }
    # }
    #
    # print('features: ', imp_features)
    # print('speech_analysis_score', speech_analysis_score)

    get_interview_rating(video, question)
    # eye_percent = eye_tracking_score(r"static\uploads\interview.webm")
    # print(eye_percent)

    # bpm = count_blinks_with_rate("C://ai_track_app//ai_interview_v2//ai-interview-v2//static//uploads//interview.webm")
    # print(bpm)
