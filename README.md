# AI Gym Trainer with Diet Chatbot

A Streamlit app that counts bicep curls through your webcam and answers diet questions.

![The diet chatbot answering a question about daily calories](screenshot.png)

## What it does

- **Workout:** finds your shoulders, elbows and wrists with MediaPipe, counts reps for each arm and gives a score out of 100.
- **BMI and chatbot:** works out your BMI and answers diet questions from `diet.pdf`, using Google Gemini if you add a key.
- **Progress:** charts the sessions you save.

A rep counts when the elbow goes from more than 150° (arm down) to less than 50° (arm up).

## Run it

You need a webcam and a Python version that `mediapipe==0.10.9` supports (3.8 to 3.11).

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Put your Google API key in `.env` as `GOOGLE_API_KEY`. Without one, the chatbot answers from the PDF only.

Workouts and questions are saved in CSV files on your computer, which git ignores.

## Limits

- It only counts bicep curls, and needs good lighting.
- The diet and BMI tips are general, not medical advice.
