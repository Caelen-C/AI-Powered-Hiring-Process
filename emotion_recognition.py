from deepface import DeepFace
import cv2
from collections import Counter


#    -----    Deepface with CNN Models to determine emotions, analyze frames with frames interval of 5   -------

from deepface import DeepFace
import cv2
from collections import Counter

def happy_emotion_recognition(video_path, frame_interval=5, show_clip=True):
    """
    Analyzes emotions in a video and shows frames with detected dominant emotion.
    Returns the percentage of frames classified as 'happy'.
    """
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

                # Draw label on frame
                label = f"Emotion: {dominant_emotion}"
                cv2.putText(frame, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if show_clip:
                    cv2.imshow("Analyzing Emotions", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

            except Exception as e:
                print(f"Frame {frame_no} skipped due to error: {e}")

        frame_no += 1

    cap.release()
    if show_clip:
        cv2.destroyAllWindows()

    total = sum(emotion_counts.values())
    happy_pct = round((emotion_counts['happy'] / total) * 100, 2) if total > 0 else 0.0

    print(f"Happy Emotion Percentage: {happy_pct}%")
    return happy_pct


#    -----    Deepface with CNN Models to determine emotions   -------

#    -----    Open_Face using SVM to generate AU to determine emotions   -------
def has(row, au):
    return au in row and row[au] == 1

def classify_expression(row):
    if has(row, 'AU06_c') and has(row, 'AU12_c'):
        return 'Happy'
    elif has(row, 'AU01_c') and has(row, 'AU04_c') and has(row, 'AU15_c'):
        return 'Sad'
    elif has(row, 'AU01_c') and has(row, 'AU02_c') and has(row, 'AU05_c') and has(row, 'AU26_c'):
        return 'Surprised'
    elif has(row, 'AU04_c') and has(row, 'AU07_c') and has(row, 'AU23_c'):
        return 'Angry'
    elif has(row, 'AU09_c') and (has(row, 'AU15_c') or has(row, 'AU16_c')):
        return 'Disgust'
    elif has(row, 'AU01_c') and has(row, 'AU02_c') and has(row, 'AU04_c') and has(row, 'AU20_c'):
        return 'Fear'
    elif has(row, 'AU14_c'):
        return 'Contempt'
    else:
        return 'Neutral'


def detect_smile():
    command = [
        "C:\\ai_track_app\\ai-interview-v2\\open_face\\FeatureExtraction.exe",
        # Make sure this is in your system PATH or provide full path
        "-f", "C:\\ai_track_app\\ai-interview-v2\\a_bit_sohai.mp4",
        "-out_dir", "C:\\ai_track_app\\ai-interview-v2\\open_face\\output"
    ]

    try:
        subprocess.run(command, check=True)
        print("Feature extraction completed successfully.")
        df = pd.read_csv("C:\\ai_track_app\\ai-interview-v2\\open_face\\output\\a_bit_sohai.csv")
        df.columns = df.columns.str.strip()  # Remove any whitespace around column names

        au_presence_columns = [col for col in df.columns if col.endswith('_c')]
        print("Detected AU columns in CSV:", au_presence_columns)
        # Example: detect smile
        smile_detected = (df['AU06_c'] == 1) & (df['AU12_c'] == 1)
        smile_percent = smile_detected.sum() / len(df) * 100

        print(f"Smiling detected in {smile_percent:.2f}% of frames.")
        # Apply the classifier to each row (frame)
        df['expression'] = df.apply(classify_expression, axis=1)

        # Count overall distribution of expressions
        expression_counts = df['expression'].value_counts(normalize=True) * 100

        # Print results
        print("Facial Expression Distribution:")
        for expr, percent in expression_counts.items():
            print(f"{expr}: {percent:.2f}%")

    except subprocess.CalledProcessError as e:
        print("Error during feature extraction:", e)

#    -----    Open_Face using SVM to generate AU to determine emotions   -------

video_path = "video.mp4"
happy_pct = happy_emotion_recognition(video_path, frame_interval=5, show_clip=True)
