from flask import Flask, request, jsonify, Response
import cv2
import numpy as np
import os
import requests
import jwt
import datetime
from functools import wraps
import mysql.connector

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

app = Flask(__name__)

# ==========================================
# SECRET KEY FOR JWT
# ==========================================
app.config['SECRET_KEY'] = 'mysecretkey'

# ==========================================
# MYSQL CONNECTION
# ==========================================
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root",
    database="chatbot_db"
)

cursor = db.cursor()

# CREATE USERS TABLE
cursor.execute("""
CREATE TABLE IF NOT EXISTS users(
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) UNIQUE,
    password VARCHAR(100)
)
""")

db.commit()

# ==========================================
# MODEL PATHS
# ==========================================
MODEL_PATH = "emotion_model.h5"
LABEL_PATH = "labels.npy"

# ==========================================
# TRAIN MODEL IF NOT EXISTS
# ==========================================
if not os.path.exists(MODEL_PATH):

    train_gen = ImageDataGenerator(rescale=1./255)

    train_data = train_gen.flow_from_directory(
        "train",
        target_size=(48, 48),
        batch_size=32,
        class_mode="categorical"
    )

    test_data = train_gen.flow_from_directory(
        "test",
        target_size=(48, 48),
        batch_size=32,
        class_mode="categorical"
    )

    labels = train_data.class_indices
    np.save(LABEL_PATH, labels)

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(48,48,3)),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Flatten(),

        Dense(128, activation='relu'),
        Dropout(0.5),

        Dense(train_data.num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        train_data,
        validation_data=test_data,
        epochs=10
    )

    model.save(MODEL_PATH)

# ==========================================
# LOAD MODEL
# ==========================================
model = load_model(MODEL_PATH)

labels = np.load(
    LABEL_PATH,
    allow_pickle=True
).item()

labels = {
    v:k for k,v in labels.items()
}

# ==========================================
# FACE DETECTION
# ==========================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

# ==========================================
# JWT TOKEN REQUIRED DECORATOR
# ==========================================
def token_required(f):

    @wraps(f)
    def decorated(*args, **kwargs):

        token = None

        if 'Authorization' in request.headers:

            auth_header = request.headers['Authorization']

            try:
                token = auth_header.split(" ")[1]
            except:
                return jsonify({
                    "message":"Invalid token format"
                })

        if not token:
            return jsonify({
                "message":"Token missing"
            })

        try:

            data = jwt.decode(
                token,
                app.config['SECRET_KEY'],
                algorithms=["HS256"]
            )

        except:
            return jsonify({
                "message":"Invalid token"
            })

        return f(*args, **kwargs)

    return decorated

# ==========================================
# REGISTER
# ==========================================
@app.route("/register", methods=["POST"])
def register():

    data = request.get_json()

    username = data["username"]
    password = data["password"]

    try:

        cursor.execute(
            "INSERT INTO users(username,password) VALUES(%s,%s)",
            (username,password)
        )

        db.commit()

        return jsonify({
            "message":"User registered successfully"
        })

    except Exception as e:

        return jsonify({
            "error":str(e)
        })

# ==========================================
# LOGIN
# ==========================================
@app.route("/login", methods=["POST"])
def login():

    data = request.get_json()

    username = data["username"]
    password = data["password"]

    cursor.execute(
        "SELECT * FROM users WHERE username=%s AND password=%s",
        (username,password)
    )

    user = cursor.fetchone()

    if not user:

        return jsonify({
            "message":"Invalid username or password"
        })

    token = jwt.encode({

        "username":username,

        "exp": datetime.datetime.utcnow() +
               datetime.timedelta(hours=5)

    },
    app.config['SECRET_KEY'],
    algorithm="HS256")

    return jsonify({
        "token":token
    })

# ==========================================
# EMOTION DETECTION
# ==========================================
def detect_emotion(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (48,48)
        )

        face = face.astype("float32") / 255.0

        face = np.expand_dims(
            face,
            axis=0
        )

        pred = model.predict(
            face,
            verbose=0
        )

        emotion = labels[
            np.argmax(pred)
        ]

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            emotion,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    return frame

# ==========================================
# VIDEO STREAM
# ==========================================
def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = detect_emotion(frame)

        _, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

# ==========================================
# CHATBOT API
# ==========================================
@app.route("/chat", methods=["POST"])
@token_required
def chat():

    data = request.get_json()

    prompt = data["prompt"]

    try:

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model":"tinyllama",
                "prompt":prompt,
                "stream":False
            }
        )

        result = response.json()

        return jsonify({
            "response": result.get("response")
        })

    except Exception as e:

        return jsonify({
            "error":str(e)
        })

# ==========================================
# EMOTION VIDEO ROUTE
# ==========================================
@app.route("/video")
@token_required
def video():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# ==========================================
# HOME
# ==========================================
@app.route("/")
def home():

    return jsonify({
        "message":"JWT Chatbot + Emotion Detection API Running"
    })

# ==========================================
# RUN
# ==========================================
if __name__ == "__main__":
    app.run(debug=True)