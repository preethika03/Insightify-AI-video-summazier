from flask import Flask, render_template, request, send_file, send_from_directory
import os
from moviepy import VideoFileClip
import whisper
from transformers import pipeline
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import yake

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
PDF_FOLDER = "pdfs"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PDF_FOLDER"] = PDF_FOLDER

for folder in [UPLOAD_FOLDER, PDF_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Models
whisper_model = whisper.load_model("base")
summarizer = pipeline("text2text-generation", model="google/flan-t5-base")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/upload', methods=['POST'])
def upload():
    video = request.files['video']

    if video:
        filename = video.filename.replace(" ", "_")
        video_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        video.save(video_path)

        audio_path = extract_audio(video_path)
        result = whisper_model.transcribe(audio_path)

        text = result["text"]
        segments = result["segments"]

        title = generate_title(text)
        takeaway = generate_takeaway(text)
        insights = generate_insights(text)
        keywords = extract_keywords(text)
        timestamps = generate_timestamps(segments)

        create_pdf(title, takeaway, insights, keywords)

        return f"""
<!DOCTYPE html>
<html>
<head>
<title>Insightify AI</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap" rel="stylesheet">

<style>
body {{
    font-family: 'Poppins', sans-serif;
    margin:0;
    background: linear-gradient(135deg,#5f2c82,#49a09d);
    color:white;
}}

.container {{
    padding:40px;
    text-align:center;
}}

h1 {{
    font-size:42px;
    margin-bottom:10px;
}}

.subtitle {{
    font-size:18px;
    opacity:0.9;
    margin-bottom:20px;
}}

video {{
    width:60%;
    border-radius:20px;
    box-shadow:0 10px 40px rgba(0,0,0,0.4);
    margin:20px 0;
}}

.grid {{
    display:flex;
    flex-direction:column;
    gap:20px;
    margin-top:30px;
}}

.card {{
    display:flex;
    gap:20px;
    align-items:flex-start;
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(12px);
    border-radius:20px;
    padding:20px;
    text-align:left;
    box-shadow:0 10px 30px rgba(0,0,0,0.2);
}}

.card h2 {{
    min-width:180px;
}}

.card div {{
    flex:1;
}}

ul {{
    padding-left:20px;
}}

li {{
    margin-bottom:8px;
}}

.btn {{
    margin-top:20px;
    padding:12px 25px;
    border:none;
    border-radius:10px;
    background:linear-gradient(135deg,#ff7e5f,#feb47b);
    color:white;
    cursor:pointer;
    font-weight:bold;
}}

.btn:hover {{
    transform:scale(1.05);
}}
</style>
</head>

<body>

<div class="container">

<h1>🚀 Insightify AI</h1>
<p class="subtitle"><b>{title}</b></p>
<p>{takeaway}</p>

<video controls>
<source src="/uploads/{filename}" type="video/mp4">
</video>

<div class="grid">

<div class="card">
<h2>📜 Transcription</h2>
<div>{text}</div>
</div>

<div class="card">
<h2>✨ Insights</h2>
<div>{insights}</div>
</div>

<div class="card">
<h2>🔑 Keywords</h2>
<div>{keywords}</div>
</div>

<div class="card">
<h2>⏱️ Moments</h2>
<div>{timestamps}</div>
</div>

</div>

<a href="/download"><button class="btn">📄 Download PDF</button></a>

<form action="/" method="get">
<button class="btn">🔄 Generate Again</button>
</form>

</div>

</body>
</html>
"""

    return "Upload failed"


@app.route('/download')
def download():
    return send_file("pdfs/summary.pdf", as_attachment=True)


# ---------- FUNCTIONS ----------

def extract_audio(video_path):
    audio_path = os.path.splitext(video_path)[0] + ".wav"
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path)
    return audio_path


def generate_title(text):
    return summarizer(f"Generate a short catchy title: {text}", max_length=20)[0]['generated_text']


def generate_takeaway(text):
    return summarizer(f"Give one main takeaway: {text}", max_length=40)[0]['generated_text']


def generate_insights(text):
    chunks = [text[i:i+800] for i in range(0, len(text), 800)]
    points = []

    for chunk in chunks:
        res = summarizer(f"Extract key ideas: {chunk}", max_length=150)[0]['generated_text']
        for line in res.split(". "):
            if len(line.strip()) > 25:
                points.append(line.strip())

    points = list(dict.fromkeys(points))[:10]

    html = "<ul>"
    for p in points:
        html += f"<li>{p}</li>"
    html += "</ul>"

    return html


def extract_keywords(text):
    kw = yake.KeywordExtractor(n=2, top=5)
    return ", ".join([k[0] for k in kw.extract_keywords(text)])


def generate_timestamps(segments):
    html = "<ul>"
    for seg in segments[:5]:
        html += f"<li>{int(seg['start'])}s → {seg['text'][:50]}...</li>"
    html += "</ul>"
    return html


def create_pdf(title, takeaway, insights, keywords):
    pdf_path = os.path.join(app.config["PDF_FOLDER"], "summary.pdf")

    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()

    content = [
        Paragraph(title, styles['Title']),
        Spacer(1, 10),
        Paragraph(f"<b>Takeaway:</b> {takeaway}", styles['BodyText']),
        Spacer(1, 10),
        Paragraph(f"<b>Keywords:</b> {keywords}", styles['BodyText']),
        Spacer(1, 10),
        Paragraph(insights, styles['BodyText'])
    ]

    doc.build(content)


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=10000)