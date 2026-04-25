from tkinter import *
from tkinter import ttk, scrolledtext, messagebox
from googletrans import Translator, LANGUAGES
import speech_recognition as sr
import threading
import cv2
import mediapipe as mp
import numpy as np
import datetime
import os

# Initialize MediaPipe hands model
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Translator instance
google_translator = Translator()

# Language code mapping
lang_name_to_code = {v: k for k, v in LANGUAGES.items()}

# Flags to control threads
speech_running = threading.Event()
sign_running = threading.Event()

# History log directory
log_dir = "translation_logs"
os.makedirs(log_dir, exist_ok=True)

# Save translation to history log
def save_to_history(input_text, translated_text):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = os.path.join(log_dir, f"log_{timestamp}.txt")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Input:\n{input_text}\n\nTranslated:\n{translated_text}\n")

# Show recent history
def show_recent_history():
    logs = sorted(os.listdir(log_dir), reverse=True)
    if not logs:
        messagebox.showinfo("History", "No translation history available.")
        return
    latest = logs[0]
    with open(os.path.join(log_dir, latest), "r", encoding="utf-8") as f:
        content = f.read()
    history_window = Toplevel(root)
    history_window.title("Recent Translation History")
    history_text = scrolledtext.ScrolledText(history_window, width=80, height=20, font='arial 10')
    history_text.pack(padx=10, pady=10)
    history_text.insert(END, content)
    history_text.config(state=DISABLED)

# Detect A-H sign language letters using MediaPipe landmarks
def detect_sign_language(hand_landmarks):
    lm = hand_landmarks.landmark

    def distance(p1, p2):
        return np.linalg.norm(np.array([lm[p1].x, lm[p1].y]) - np.array([lm[p2].x, lm[p2].y]))

    def is_folded(tip_id, pip_id):
        return lm[tip_id].y > lm[pip_id].y

    thumb_folded = is_folded(4, 3)
    index_folded = is_folded(8, 6)
    middle_folded = is_folded(12, 10)
    ring_folded = is_folded(16, 14)
    pinky_folded = is_folded(20, 18)

    if all([index_folded, middle_folded, ring_folded, pinky_folded]) and not thumb_folded:
        return "A"
    if all([not index_folded, not middle_folded, not ring_folded, not pinky_folded]) and thumb_folded:
        return "B"
    dist_thumb_index = distance(4, 8)
    dist_index_pinky = distance(8, 20)
    if 0.1 < dist_thumb_index < 0.3 and 0.2 < dist_index_pinky < 0.5:
        return "C"
    if not index_folded and all([middle_folded, ring_folded, pinky_folded]) and distance(4, 12) < 0.05:
        return "D"
    if all([index_folded, middle_folded, ring_folded, pinky_folded]) and thumb_folded:
        return "E"
    if distance(4, 8) < 0.05 and all([not middle_folded, not ring_folded, not pinky_folded]):
        return "F"
    if not thumb_folded and not index_folded and all([middle_folded, ring_folded, pinky_folded]):
        return "G"
    if not index_folded and not middle_folded and ring_folded and pinky_folded and thumb_folded:
        return "H"
    return "Unknown Gesture"

# Sign language recognition thread
def sign_language_recognition():
    sign_running.set()
    cap = cv2.VideoCapture(0)

    while cap.isOpened() and sign_running.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                recognized_text = detect_sign_language(hand_landmarks)
                Input_text.delete(1.0, END)
                Input_text.insert(END, recognized_text)
                Translate()
                cv2.putText(frame, f"Detected: {recognized_text}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    sign_running.clear()

# Helper to update listening label from thread safely
def set_listening_label_visible(visible):
    if visible:
        listening_label.config(text="Listening...", fg="green")
    else:
        listening_label.config(text="")

# Speech recognition thread
def real_time_speech_translation():
    def run():
        speech_running.set()
        root.after(0, set_listening_label_visible, True)
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source)
            while speech_running.is_set():
                try:
                    audio = recognizer.listen(source, timeout=5)
                    text = recognizer.recognize_google(audio)
                    Input_text.delete(1.0, END)
                    Input_text.insert(END, text)
                    Translate()
                except sr.WaitTimeoutError:
                    continue
                except Exception as e:
                    Output_text.insert(END, f"\nError: {str(e)}")
                    break
        speech_running.clear()
        root.after(0, set_listening_label_visible, False)

    threading.Thread(target=run, daemon=True).start()

# Translation function (Google Translate)
def Translate():
    input_text = Input_text.get(1.0, END).strip()
    Output_text.delete(1.0, END)

    if not input_text:
        Output_text.insert(END, "Please enter some text or speak.")
        return

    try:
        src_code = lang_name_to_code.get(src_lang.get())
        dest_code = lang_name_to_code.get(dest_lang.get())
        if not src_code or not dest_code:
            Output_text.insert(END, "Invalid language selection.")
            return

        translated = google_translator.translate(text=input_text, src=src_code, dest=dest_code)
        Output_text.insert(END, translated.text)
        save_to_history(input_text, translated.text)
    except Exception as e:
        Output_text.insert(END, f"Translation Error: {e}")

# Stop threads safely
def stop_threads():
    speech_running.clear()
    sign_running.clear()
    set_listening_label_visible(False)

# ------------------- UI SETUP ------------------- #
root = Tk()
root.geometry('1100x580')
root.title("Real-Time Language Translator with Sign Language")
root.config(bg='white')
root.resizable(0, 0)

# Headings
title = Label(root, text="REAL-TIME LANGUAGE TRANSLATOR", font="arial 20 bold", bg='white')
title.pack(pady=10)

# Input Text
Label(root, text="Input (Text / Speech / Sign)", font='arial 13 bold', bg='white').place(x=30, y=60)
Input_text = scrolledtext.ScrolledText(root, font='arial 10', height=11, width=60, wrap=WORD, padx=5, pady=5)
Input_text.place(x=30, y=90)

# Output Text
Label(root, text="Output (Translated)", font='arial 13 bold', bg='white').place(x=600, y=60)
Output_text = scrolledtext.ScrolledText(root, font='arial 10', height=11, width=60, wrap=WORD, padx=5, pady=5)
Output_text.place(x=600, y=90)

# Language Dropdowns
language = list(LANGUAGES.values())

src_lang = ttk.Combobox(root, values=language, width=25)
src_lang.place(x=30, y=300)
src_lang.set('choose input language')

dest_lang = ttk.Combobox(root, values=language, width=25)
dest_lang.place(x=30, y=340)
dest_lang.set('choose output language')

# Buttons
trans_btn = Button(root, text='Translate Text', font='arial 12 bold', bg='royal blue1', fg='white', pady=5, command=Translate)
trans_btn.place(x=30, y=390)

speech_btn = Button(root, text='Start Speech Translation', font='arial 12 bold', bg='medium sea green', fg='white', pady=5,
                    command=real_time_speech_translation)
speech_btn.place(x=230, y=390)

sign_btn = Button(root, text='Start Sign Language Translation', font='arial 12 bold', bg='teal', fg='white', pady=5,
                  command=lambda: threading.Thread(target=sign_language_recognition, daemon=True).start())
sign_btn.place(x=470, y=390)

stop_btn = Button(root, text='Stop All Translation', font='arial 12 bold', bg='red', fg='white', pady=5, command=stop_threads)
stop_btn.place(x=770, y=390)

history_btn = Button(root, text='View History', font='arial 12 bold', bg='orange', fg='black', pady=5, command=show_recent_history)
history_btn.place(x=950, y=390)

# Listening label below speech button
listening_label = Label(root, text="", font='arial 10 italic', bg='white')
listening_label.place(x=230, y=430)

root.mainloop()
