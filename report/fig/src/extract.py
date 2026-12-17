# Runs MediaPipe pose, hands and face on a video and saves every landmark per frame.
import sys, pickle, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
video, out, models = sys.argv[1], sys.argv[2], sys.argv[3]
V = vision.RunningMode.VIDEO
pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(f'{models}/pose_landmarker_heavy.task'), running_mode=V))
hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(f'{models}/hand_landmarker.task'), running_mode=V, num_hands=2))
face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(f'{models}/face_landmarker.task'), running_mode=V, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
cap = cv2.VideoCapture(video); frames = []
for i in range(26 * 30):
    cap.set(cv2.CAP_PROP_POS_MSEC, i * 1000 / 30); ok, bgr = cap.read()
    if not ok: break
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); ms = int(i * 1000 / 30)
    p, h, f = pose.detect_for_video(image, ms), hands.detect_for_video(image, ms), face.detect_for_video(image, ms)
    frames.append(dict(
        t=i / 30,
        image=[(l.x, l.y, l.z, l.visibility) for l in p.pose_landmarks[0]] if p.pose_landmarks else None,
        world=[(l.x, l.y, l.z) for l in p.pose_world_landmarks[0]] if p.pose_world_landmarks else None,
        hands=[dict(side=hd[0].category_name, image=[(l.x, l.y, l.z) for l in lm], world=[(l.x, l.y, l.z) for l in wl])
               for hd, lm, wl in zip(h.handedness, h.hand_landmarks, h.hand_world_landmarks)],
        face=[(l.x, l.y, l.z) for l in f.face_landmarks[0]] if f.face_landmarks else None,
        shapes={c.category_name: c.score for c in f.face_blendshapes[0]} if f.face_blendshapes else None,
        head=f.facial_transformation_matrixes[0].tolist() if f.facial_transformation_matrixes else None))
    if i == 150: cv2.imwrite(out.replace('.pkl', '-150.jpg'), bgr)
pickle.dump(dict(frames=frames, size=(bgr.shape[1], bgr.shape[0])), open(out, 'wb'))
print(len(frames), 'frames', sum(f['image'] is not None for f in frames), 'pose', sum(bool(f['hands']) for f in frames), 'hands', sum(f['face'] is not None for f in frames), 'face')
