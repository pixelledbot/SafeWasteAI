from flask import Flask, render_template, request, send_file, redirect, jsonify, url_for
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
import sqlite3
import datetime
import time
import cv2
import numpy as np

from flask_mail import Mail, Message

from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
    Image as RLImage
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


# =========================
# APP
# =========================

app = Flask(__name__)


# =========================
# EMAIL CONFIG
# =========================

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False

app.config['MAIL_USERNAME'] = 'your_mail@gmail.com'
app.config['MAIL_PASSWORD'] = 'YOUR_APP_PASSWORD'
app.config['MAIL_DEFAULT_SENDER'] = 'your_mail@gmail.com'

mail = Mail(app)


# =========================
# DATABASE
# =========================

def init_db():

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        prediction TEXT,
        confidence REAL,
        timestamp TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        prediction TEXT,
        corrected TEXT,
        confidence REAL,
        timestamp TEXT
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS iot_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)
    
    c.execute("""
    CREATE TABLE IF NOT EXISTS servo_commands (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction TEXT NOT NULL,
        angle INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        timestamp TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()


init_db()


# =========================
# STATS
# =========================

def get_stats():

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM history")
    total_scans = c.fetchone()[0]

    c.execute("SELECT AVG(confidence) FROM history")
    avg_conf = c.fetchone()[0] or 0

    conn.close()

    return {
        "total_scans": total_scans,
        "accuracy": round(avg_conf, 2)
    }


# =========================
# LOAD MODEL
# =========================

classes = torch.load("classes.pth")

model = models.resnet18(pretrained=False)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        "waste_classifier_best.pth",
        map_location="cpu"
    )
)

model.eval()


# =========================
# IMAGE TRANSFORM
# =========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =========================
# GRAD CAM
# =========================

def generate_heatmap(model, image_tensor, class_idx):

    gradients = []
    activations = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.layer4[-1]

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor)

    model.zero_grad()

    loss = output[0, class_idx]

    loss.backward()

    grads = gradients[0].detach().numpy()[0]
    acts = activations[0].detach().numpy()[0]

    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(
        acts.shape[1:],
        dtype=np.float32
    )

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)

    if cam.max() != 0:
        cam = cam / cam.max()

    cam = cv2.resize(
        cam,
        (224, 224)
    )

    h1.remove()
    h2.remove()

    return cam


# =========================
# COMMON AI PREDICTION
# =========================

def predict_image(filepath):

    img = Image.open(filepath).convert("RGB")

    img_tensor = transform(
        img
    ).unsqueeze(0)

    outputs = model(
        img_tensor
    )

    probs = torch.softmax(
        outputs,
        dim=1
    )

    conf, pred = torch.max(
        probs,
        1
    )

    prediction = classes[
        pred.item()
    ]

    confidence = round(
        conf.item() * 100,
        2
    )

    if prediction in [
        "infectious",
        "sharps"
    ]:
        risk = "High"

    elif prediction == "pharmaceutical":
        risk = "Medium"

    else:
        risk = "Low"

    instructions = {
        "general": "Dispose in BLACK bin.",
        "infectious": "Dispose in YELLOW bin.",
        "pharmaceutical": "Dispose in BLUE bin.",
        "sharps": "Dispose in WHITE bin."
    }

    instruction = instructions.get(
        prediction,
        "Dispose properly."
    )

    return (
        prediction,
        confidence,
        risk,
        instruction,
        img_tensor,
        pred.item()
    )


# =========================
# HOME
# =========================

@app.route("/")
def home():

    stats = get_stats()

    return render_template(
        "home.html",
        stats=stats
    )


# =========================
# UPLOAD
# =========================

@app.route("/upload")
def upload():

    return render_template(
        "upload.html"
    )


# =========================
# NORMAL WEB PREDICT
# =========================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    file = request.files.get(
        "image"
    )

    if file is None or file.filename == "":
        return "No file uploaded"

    os.makedirs(
        "static/uploads",
        exist_ok=True
    )

    filename = (
        str(int(time.time()))
        + "_"
        + file.filename
    )

    filepath = os.path.join(
        "static/uploads",
        filename
    )

    file.save(filepath)

    (
        prediction,
        confidence,
        risk,
        instruction,
        img_tensor,
        class_idx
    ) = predict_image(
        filepath
    )

    # =========================
    # HEATMAP
    # =========================

    cam = generate_heatmap(
        model,
        img_tensor,
        class_idx
    )

    cam = np.maximum(
        cam,
        0
    )

    if cam.max() != 0:
        cam = cam / cam.max()

    cam = cv2.GaussianBlur(
        cam,
        (51, 51),
        0
    )

    heat = np.uint8(
        255 * cam
    )

    heatmap_color = cv2.applyColorMap(
        heat,
        cv2.COLORMAP_TURBO
    )

    original = cv2.imread(
        filepath
    )

    original = cv2.resize(
        original,
        (224, 224)
    )

    overlay = cv2.addWeighted(
        original,
        0.55,
        heatmap_color,
        0.65,
        0
    )

    heatmap_filename = (
        "heatmap_" + filename
    )

    heatmap_path = os.path.join(
        "static/uploads",
        heatmap_filename
    )

    cv2.imwrite(
        heatmap_path,
        overlay
    )

    # =========================
    # DATABASE
    # =========================

    conn = sqlite3.connect(
        "database.db"
    )

    c = conn.cursor()

    c.execute("""
        INSERT INTO history
        (
            filename,
            prediction,
            confidence,
            timestamp
        )
        VALUES (?, ?, ?, ?)
    """, (
        filename,
        prediction,
        confidence,
        str(datetime.datetime.now())
    ))

    conn.commit()
    conn.close()

    # =========================
    # LOW CONFIDENCE ALERT
    # =========================

    if confidence < 50:

        try:

            alert_msg = Message(
                subject="Low Confidence Prediction Alert",
                recipients=[
                    "your_mail@gmail.com"
                ]
            )

            alert_msg.body = f"""
SafeWaste AI detected a LOW confidence prediction.

Prediction : {prediction}

Confidence : {confidence}%

Risk Level : {risk}

Timestamp : {datetime.datetime.now()}

The AI model may be uncertain about this image.
Manual verification is recommended.
"""

            with open(
                filepath,
                "rb"
            ) as fp:

                alert_msg.attach(
                    filename,
                    "image/jpeg",
                    fp.read()
                )

            mail.send(
                alert_msg
            )

        except Exception as e:

            print(
                "LOW CONFIDENCE EMAIL ERROR:",
                str(e)
            )

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=confidence,
        filename=filename,
        heatmap=heatmap_filename,
        risk=risk,
        instruction=instruction
    )


# ============================================================
# ESP32-CAM → SAFEWASTE AI
# ============================================================

@app.route(
    "/iot/predict",
    methods=["POST"]
)
def iot_predict():

    print()
    print("==============================")
    print("ESP32-CAM IMAGE RECEIVED")
    print("==============================")

    file = request.files.get(
        "image"
    )

    if file is None:

        print(
            "ERROR: No image received"
        )

        return jsonify({
            "status": "error",
            "message": "No image received"
        }), 400

    os.makedirs(
        "static/uploads",
        exist_ok=True
    )

    filename = (
        "iot_"
        + str(int(time.time()))
        + ".jpg"
    )

    filepath = os.path.join(
        "static/uploads",
        filename
    )

    file.save(filepath)

    print(
        "Image saved:",
        filepath
    )

    try:

        (
            prediction,
            confidence,
            risk,
            instruction,
            img_tensor,
            class_idx
        ) = predict_image(
            filepath
        )

        print(
            "Prediction:",
            prediction
        )

        print(
            "Confidence:",
            confidence,
            "%"
        )

        print(
            "Risk:",
            risk
        )

        # =========================
        # GRAD-CAM
        # =========================

        cam = generate_heatmap(
            model,
            img_tensor,
            class_idx
        )

        cam = np.maximum(
            cam,
            0
        )

        if cam.max() != 0:
            cam = cam / cam.max()

        cam = cv2.GaussianBlur(
            cam,
            (51, 51),
            0
        )

        heat = np.uint8(
            255 * cam
        )

        heatmap_color = cv2.applyColorMap(
            heat,
            cv2.COLORMAP_TURBO
        )

        original = cv2.imread(
            filepath
        )

        original = cv2.resize(
            original,
            (224, 224)
        )

        overlay = cv2.addWeighted(
            original,
            0.55,
            heatmap_color,
            0.65,
            0
        )

        heatmap_filename = (
            "heatmap_" + filename
        )

        heatmap_path = os.path.join(
            "static/uploads",
            heatmap_filename
        )

        cv2.imwrite(
            heatmap_path,
            overlay
        )

        # =========================
        # SAVE DATABASE
        # =========================

        conn = sqlite3.connect(
            "database.db"
        )

        c = conn.cursor()

        c.execute("""
            INSERT INTO history
            (
                filename,
                prediction,
                confidence,
                timestamp
            )
            VALUES (?, ?, ?, ?)
        """, (
            filename,
            prediction,
            confidence,
            str(datetime.datetime.now())
        ))

        conn.commit()
        conn.close()

        print(
            "Prediction saved to database."
        )

        # =========================
        # SEND RESULT TO ESP32-CAM
        # =========================

        response = {

            "status": "success",

            "prediction": prediction,

            "confidence": confidence,

            "risk": risk,

            "instruction": instruction,

            "filename": filename,

            "heatmap": heatmap_filename

        }

        print(
            "Sending response:",
            response
        )

        return jsonify(
            response
        )

    except Exception as e:

        print()
        print(
            "IOT PREDICTION ERROR:"
        )

        print(
            str(e)
        )

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# =========================
# DASHBOARD
# =========================

@app.route("/dashboard")
def dashboard():

    conn = sqlite3.connect(
        "database.db"
    )

    c = conn.cursor()

    c.execute(
        "SELECT COUNT(*) FROM history"
    )

    total = c.fetchone()[0]

    c.execute("""
        SELECT prediction, COUNT(*)
        FROM history
        GROUP BY prediction
    """)

    data = c.fetchall()

    c.execute("""
        SELECT *
        FROM history
        ORDER BY id DESC
    """)

    logs = c.fetchall()

    conn.close()

    last_updated = (
        logs[0][4]
        if logs
        else None
    )

    return render_template(
        "dashboard.html",
        total=total,
        data=data,
        last_updated=last_updated,
        logs=logs
    )


# =========================
# EXPORT PDF
# =========================

@app.route("/export-pdf")
def export_pdf():

    conn = sqlite3.connect(
        "database.db"
    )

    cursor = conn.cursor()

    cursor.execute("""
        SELECT id,
               filename,
               prediction,
               confidence,
               timestamp
        FROM history
        ORDER BY id DESC
    """)

    logs = cursor.fetchall()

    conn.close()

    total_predictions = len(logs)

    avg_conf = 0

    if total_predictions > 0:

        avg_conf = round(
            sum(
                log[3]
                for log in logs
            )
            / total_predictions,
            2
        )

    counts = {
        "general": 0,
        "infectious": 0,
        "pharmaceutical": 0,
        "sharps": 0
    }

    for log in logs:

        pred = log[2].lower()

        if pred in counts:
            counts[pred] += 1

    pdf_path = (
        "safewaste_report.pdf"
    )

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        rightMargin=20,
        leftMargin=20,
        topMargin=20,
        bottomMargin=20
    )

    styles = getSampleStyleSheet()

    elements = []

    title_style = ParagraphStyle(
        'title',
        parent=styles['Heading1'],
        fontSize=24,
        leading=30,
        textColor=colors.darkgreen,
        spaceAfter=20
    )

    title = Paragraph(
        "SafeWaste AI - Prediction Report",
        title_style
    )

    elements.append(title)

    generated = Paragraph(
        f"Generated: "
        f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles['BodyText']
    )

    elements.append(
        generated
    )

    elements.append(
        Spacer(1, 20)
    )

    summary_data = [

        ["Metric", "Value"],

        [
            "Total Predictions",
            str(total_predictions)
        ],

        [
            "Average Confidence",
            f"{avg_conf}%"
        ],

        [
            "Sharps Count",
            str(counts["sharps"])
        ],

        [
            "General Count",
            str(counts["general"])
        ],

        [
            "Pharmaceutical Count",
            str(counts["pharmaceutical"])
        ],

        [
            "Infectious Count",
            str(counts["infectious"])
        ]

    ]

    summary_table = Table(
        summary_data,
        colWidths=[220, 180]
    )

    summary_table.setStyle(
        TableStyle([

            (
                'BACKGROUND',
                (0, 0),
                (-1, 0),
                colors.darkgreen
            ),

            (
                'TEXTCOLOR',
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                'FONTNAME',
                (0, 0),
                (-1, 0),
                'Helvetica-Bold'
            ),

            (
                'GRID',
                (0, 0),
                (-1, -1),
                1,
                colors.black
            ),

            (
                'BACKGROUND',
                (0, 1),
                (-1, -1),
                colors.beige
            ),

            (
                'BOTTOMPADDING',
                (0, 0),
                (-1, 0),
                10
            )

        ])
    )

    elements.append(
        summary_table
    )

    elements.append(
        Spacer(1, 30)
    )

    history_title = Paragraph(
        "Detailed Prediction History",
        styles['Heading2']
    )

    elements.append(
        history_title
    )

    elements.append(
        Spacer(1, 12)
    )

    history_data = [[
        "Image",
        "Prediction",
        "Confidence",
        "Timestamp"
    ]]

    for log in logs:

        image_path = os.path.join(
            "static/uploads",
            log[1]
        )

        if os.path.exists(
            image_path
        ):

            try:

                img = RLImage(
                    image_path,
                    width=55,
                    height=55
                )

            except:

                img = "No Image"

        else:

            img = "Missing"

        history_data.append([

            img,

            str(
                log[2]
            ).capitalize(),

            f"{log[3]}%",

            str(
                log[4]
            )[:16]

        ])

    history_table = Table(
        history_data,
        colWidths=[
            80,
            120,
            100,
            180
        ]
    )

    history_table.setStyle(
        TableStyle([

            (
                'BACKGROUND',
                (0, 0),
                (-1, 0),
                colors.darkgreen
            ),

            (
                'TEXTCOLOR',
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                'FONTNAME',
                (0, 0),
                (-1, 0),
                'Helvetica-Bold'
            ),

            (
                'GRID',
                (0, 0),
                (-1, -1),
                1,
                colors.black
            ),

            (
                'VALIGN',
                (0, 0),
                (-1, -1),
                'MIDDLE'
            ),

            (
                'ALIGN',
                (0, 0),
                (-1, -1),
                'CENTER'
            ),

            (
                'BOTTOMPADDING',
                (0, 0),
                (-1, 0),
                12
            ),

            (
                'BACKGROUND',
                (0, 1),
                (-1, -1),
                colors.whitesmoke
            )

        ])
    )

    elements.append(
        history_table
    )

    doc.build(
        elements
    )

    return send_file(
        pdf_path,
        as_attachment=True,
        download_name="SafeWaste_Report.pdf"
    )

# =========================
# IOT DASHBOARD
# =========================

@app.route("/iot-dashboard")
def iot_dashboard():
    return render_template("iot.html")


# =========================
# SEND EMAIL
# =========================

@app.route("/send-dashboard-email")
def send_dashboard_email():

    try:

        conn = sqlite3.connect(
            "database.db"
        )

        cursor = conn.cursor()

        cursor.execute("""
            SELECT id,
                   filename,
                   prediction,
                   confidence,
                   timestamp
            FROM history
            ORDER BY id DESC
        """)

        all_logs = cursor.fetchall()

        conn.close()

        stats_logs = all_logs

        logs = all_logs[:20]

        total_predictions = len(
            stats_logs
        )

        avg_conf = 0

        if total_predictions > 0:

            avg_conf = round(
                sum(
                    log[3]
                    for log in stats_logs
                )
                / total_predictions,
                2
            )

        counts = {
            "general": 0,
            "infectious": 0,
            "pharmaceutical": 0,
            "sharps": 0
        }

        for log in stats_logs:

            pred = log[2].lower()

            if pred in counts:
                counts[pred] += 1

        pdf_path = (
            "dashboard_report.pdf"
        )

        doc = SimpleDocTemplate(
            pdf_path,
            pagesize=letter,
            rightMargin=20,
            leftMargin=20,
            topMargin=20,
            bottomMargin=20
        )

        styles = getSampleStyleSheet()

        elements = []

        title_style = ParagraphStyle(
            'title',
            parent=styles['Heading1'],
            fontSize=24,
            leading=30,
            textColor=colors.darkgreen,
            spaceAfter=20
        )

        title = Paragraph(
            "SafeWaste AI - Prediction Report",
            title_style
        )

        elements.append(title)

        generated = Paragraph(
            f"Generated: "
            f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles['BodyText']
        )

        elements.append(
            generated
        )

        elements.append(
            Spacer(1, 20)
        )

        summary_data = [

            ["Metric", "Value"],

            [
                "Total Predictions",
                str(total_predictions)
            ],

            [
                "Average Confidence",
                f"{avg_conf}%"
            ],

            [
                "Sharps Count",
                str(counts["sharps"])
            ],

            [
                "General Count",
                str(counts["general"])
            ],

            [
                "Pharmaceutical Count",
                str(counts["pharmaceutical"])
            ],

            [
                "Infectious Count",
                str(counts["infectious"])
            ]

        ]

        summary_table = Table(
            summary_data,
            colWidths=[220, 180]
        )

        summary_table.setStyle(
            TableStyle([

                (
                    'BACKGROUND',
                    (0, 0),
                    (-1, 0),
                    colors.darkgreen
                ),

                (
                    'TEXTCOLOR',
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),

                (
                    'FONTNAME',
                    (0, 0),
                    (-1, 0),
                    'Helvetica-Bold'
                ),

                (
                    'GRID',
                    (0, 0),
                    (-1, -1),
                    1,
                    colors.black
                ),

                (
                    'BACKGROUND',
                    (0, 1),
                    (-1, -1),
                    colors.beige
                ),

                (
                    'BOTTOMPADDING',
                    (0, 0),
                    (-1, 0),
                    10
                )

            ])
        )

        elements.append(
            summary_table
        )

        elements.append(
            Spacer(1, 30)
        )

        history_title = Paragraph(
            "Detailed Prediction History",
            styles['Heading2']
        )

        elements.append(
            history_title
        )

        elements.append(
            Spacer(1, 12)
        )

        history_data = [[
            "Image",
            "Prediction",
            "Confidence",
            "Timestamp"
        ]]

        for log in logs:

            image_path = os.path.join(
                "static/uploads",
                log[1]
            )

            if os.path.exists(
                image_path
            ):

                try:

                    img = RLImage(
                        image_path,
                        width=40,
                        height=40
                    )

                except:

                    img = "No Image"

            else:

                img = "Missing"

            history_data.append([

                img,

                str(
                    log[2]
                ).capitalize(),

                f"{log[3]}%",

                str(
                    log[4]
                )[:16]

            ])

        history_table = Table(
            history_data,
            colWidths=[
                70,
                120,
                90,
                180
            ]
        )

        history_table.setStyle(
            TableStyle([

                (
                    'BACKGROUND',
                    (0, 0),
                    (-1, 0),
                    colors.darkgreen
                ),

                (
                    'TEXTCOLOR',
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),

                (
                    'FONTNAME',
                    (0, 0),
                    (-1, 0),
                    'Helvetica-Bold'
                ),

                (
                    'GRID',
                    (0, 0),
                    (-1, -1),
                    1,
                    colors.black
                ),

                (
                    'VALIGN',
                    (0, 0),
                    (-1, -1),
                    'MIDDLE'
                ),

                (
                    'ALIGN',
                    (0, 0),
                    (-1, -1),
                    'CENTER'
                ),

                (
                    'BOTTOMPADDING',
                    (0, 0),
                    (-1, 0),
                    12
                ),

                (
                    'BACKGROUND',
                    (0, 1),
                    (-1, -1),
                    colors.whitesmoke
                )

            ])
        )

        elements.append(
            history_table
        )

        elements.append(
            Spacer(1, 20)
        )

        footer = Paragraph(
            "This report was generated automatically by SafeWaste AI.",
            styles['Italic']
        )

        elements.append(
            footer
        )

        doc.build(
            elements
        )

        msg = Message(
            subject="SafeWaste AI Dashboard Report",
            recipients=[
                "your_mail@gmail.com"
            ]
        )

        msg.body = """
SafeWaste AI Report Attached.

The latest dashboard analytics report has been generated successfully.

Only latest 20 predictions are included in the PDF table,
but overall stats are based on the entire database.
"""

        with open(
            pdf_path,
            "rb"
        ) as fp:

            msg.attach(
                "SafeWaste_Report.pdf",
                "application/pdf",
                fp.read()
            )

        mail.send(
            msg
        )

        if os.path.exists(
            pdf_path
        ):
            os.remove(
                pdf_path
            )

        return (
            "EMAIL SENT SUCCESSFULLY"
        )

    except Exception as e:

        print(
            "EMAIL ERROR:",
            str(e)
        )

        return str(e)


# =========================
# DELETE MULTIPLE
# =========================

@app.route(
    "/delete-multiple",
    methods=["POST"]
)
def delete_multiple():

    data = request.get_json()

    ids = data.get(
        "ids",
        []
    )

    conn = sqlite3.connect(
        "database.db"
    )

    c = conn.cursor()

    c.executemany(
        "DELETE FROM history WHERE id=?",
        [
            (i,)
            for i in ids
        ]
    )

    conn.commit()
    conn.close()

    return jsonify({
        "status": "success"
    })


# =========================
# FEEDBACK
# =========================

@app.route(
    "/feedback",
    methods=["POST"]
)
def feedback():

    image = request.form.get(
        "image"
    )

    prediction = request.form.get(
        "prediction"
    )

    confidence = request.form.get(
        "confidence"
    )

    corrected = request.form.get(
        "correct_label"
    )

    conn = sqlite3.connect(
        "database.db"
    )

    c = conn.cursor()

    c.execute("""
        INSERT INTO feedback
        (
            filename,
            prediction,
            corrected,
            confidence,
            timestamp
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        image,
        prediction,
        corrected,
        confidence,
        str(datetime.datetime.now())
    ))

    conn.commit()
    conn.close()

    return redirect(
        "/dashboard"
    )


# =========================
# INFO PAGES
# =========================

@app.route("/who")
def who():

    return render_template(
        "who.html"
    )


@app.route("/biomedical")
def biomedical():

    return render_template(
        "biomedical.html"
    )


@app.route("/privacy")
def privacy():

    return render_template(
        "privacy.html"
    )


@app.route("/terms")
def terms():

    return render_template(
        "terms.html"
    )


# =========================
# ESP32 IOT DETECTION
# =========================

@app.route("/iot/detect", methods=["POST"])
def iot_detect():
    data = request.get_json(silent=True) or {}

    if data.get("event") != "object_detected":
        return jsonify({
            "success": False,
            "message": "Invalid detection event"
        }), 400

    timestamp = datetime.datetime.now().isoformat(
        sep=" ", timespec="seconds"
    )

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
        INSERT INTO iot_events (event, timestamp)
        VALUES (?, ?)
    """, ("object_detected", timestamp))

    conn.commit()
    event_id = c.lastrowid
    conn.close()

    print(f"IoT: Object detected by ESP32 (event {event_id})")

    return jsonify({
        "success": True,
        "message": "Detection received",
        "detection_id": event_id
    }), 200

# ==========================================
# PHONE CAMERA -> SAFEWASTE AI CLASSIFICATION
# ==========================================

@app.route("/iot/phone-predict", methods=["POST"])
def iot_phone_predict():

    file = request.files.get("image")

    if file is None or file.filename == "":
        return jsonify({
            "status": "error",
            "message": "No image received."
        }), 400

    os.makedirs("static/uploads", exist_ok=True)

    # Generate a unique filename; don't trust the uploaded filename.
    filename = f"phone_{time.time_ns()}.jpg"
    filepath = os.path.join("static", "uploads", filename)

    try:
        file.save(filepath)

        # Reuse the existing trained ResNet18 model.
        (
            prediction,
            confidence,
            risk,
            instruction,
            img_tensor,
            class_idx
        ) = predict_image(filepath)

        timestamp = datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        # Save the prediction to the existing history table.
        conn = sqlite3.connect("database.db")
        c = conn.cursor()

        c.execute("""
            INSERT INTO history
                (filename, prediction, confidence, timestamp)
            VALUES (?, ?, ?, ?)
        """, (
            filename,
            prediction,
            confidence,
            timestamp
        ))

        
        # Map AI prediction to servo angle.
        servo_angles = {
            "general": 45,
            "infectious": 90,
            "pharmaceutical": 135,
            "sharps": 180
        }

        normalized_prediction = prediction.strip().lower()

        target_angle = servo_angles.get(normalized_prediction)

        # Create a separate sorting command for this item.
        if target_angle is None:
            conn.rollback()
            conn.close()

            return jsonify({
                "status": "error",
                "message": "Unknown waste category. Conveyor remains stopped.",
                "prediction": prediction
            }), 422

        c.execute("""
            INSERT INTO servo_commands
                (prediction, angle, status, timestamp)
            VALUES (?, ?, 'pending', ?)
        """, (
            prediction,
            target_angle,
            timestamp
        ))

        command_id = c.lastrowid

        conn.commit()
        conn.close()

        print("Phone camera prediction:", prediction)
        print("Servo angle:", target_angle)
        print("Sorting command ID:", command_id)

        print("Confidence:", confidence, "%")

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "confidence": confidence,
            "risk": risk,
            "instruction": instruction,
            "filename": filename,
            "image_url": url_for(
                "static",
                filename=f"uploads/{filename}"
            ),
            "timestamp": timestamp,
            "command_id": command_id,
            "servo_angle": target_angle
        })

    except Exception as e:
        print("PHONE CAMERA PREDICTION ERROR:", str(e))

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            "status": "error",
            "message": "Could not classify the image. Please try again."
        }), 500
    
# =========================
# LIVE IOT DASHBOARD DATA
# =========================

@app.route('/iot')
def iot():
    return render_template('iot.html')


# =========================
# LIVE IOT DASHBOARD DATA
# =========================

@app.route("/iot/status", methods=["GET"])
def iot_status():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    # Total IR detections
    c.execute("SELECT COUNT(*) FROM iot_events")
    detection_count = c.fetchone()[0]

    # Latest IR sensor event
    c.execute("""
        SELECT id, event, timestamp
        FROM iot_events
        ORDER BY id DESC
        LIMIT 1
    """)
    last_event = c.fetchone()

    last_detection = last_event[2] if last_event else None
    event_age_seconds = None

    if last_detection:
        try:
            event_time = datetime.datetime.fromisoformat(
                last_detection
            )
            event_age_seconds = (
                datetime.datetime.now() - event_time
            ).total_seconds()
        except (ValueError, TypeError):
            pass

    # Latest AI classification, including its image filename
    c.execute("""
        SELECT filename, prediction, confidence, timestamp
        FROM history
        ORDER BY id DESC
        LIMIT 1
    """)
    latest_scan = c.fetchone()

    if latest_scan:
        latest_filename = latest_scan[0]
        category = latest_scan[1]
        confidence = float(latest_scan[2]) / 100
        prediction_time = latest_scan[3]

        image_url = url_for(
            "static",
            filename=f"uploads/{latest_filename}"
        ) if latest_filename else None
    else:
        category = None
        confidence = None
        prediction_time = None
        image_url = None

    # Classification counts
    c.execute("""
        SELECT LOWER(prediction), COUNT(*)
        FROM history
        GROUP BY LOWER(prediction)
    """)

    category_counts = {
        "general": 0,
        "infectious": 0,
        "pharmaceutical": 0,
        "sharps": 0
    }

    for name, count in c.fetchall():
        if name in category_counts:
            category_counts[name] = count

    # Overall scan statistics
    c.execute("""
        SELECT COUNT(*), AVG(confidence)
        FROM history
    """)
    total_scans, avg_confidence = c.fetchone()

    # Recent classifications
    c.execute("""
        SELECT id, filename, prediction, confidence, timestamp
        FROM history
        ORDER BY id DESC
        LIMIT 5
    """)

    recent_scans = [
        {
            "id": row[0],
            "filename": row[1],
            "prediction": row[2],
            "confidence": row[3],
            "timestamp": row[4]
        }
        for row in c.fetchall()
    ]

    # Recent IR sensor events
    c.execute("""
        SELECT id, event, timestamp
        FROM iot_events
        ORDER BY id DESC
        LIMIT 8
    """)

    recent_events = [
        {
            "id": row[0],
            "event": row[1],
            "timestamp": row[2]
        }
        for row in c.fetchall()
    ]

    conn.close()

    # Recent activity indicators
    recent_activity = (
        event_age_seconds is not None
        and 0 <= event_age_seconds <= 30
    )

    object_detected = (
        event_age_seconds is not None
        and 0 <= event_age_seconds <= 10
    ) if event_age_seconds is not None else None

    return jsonify({
        "connected": recent_activity,
        "message": (
            "Recent IR sensor activity received."
            if recent_activity
            else "Waiting for recent IR sensor activity."
        ),
        "category": category,
        "confidence": confidence,
        "timestamp": prediction_time,
        "object_detected": object_detected,
        "image_url": image_url,

        "conveyor_state": "Not connected",
        "motor_state": "Not connected",
        "detection_id": detection_count,
        "detection_count": detection_count,
        "last_detection": last_detection,
        "total_scans": total_scans,
        "avg_confidence": round(avg_confidence or 0, 2),
        "category_counts": category_counts,
        "recent_scans": recent_scans,
        "recent_events": recent_events,
        "updated_at": datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    })

# ==========================================
# ESP32: GET NEXT SERVO COMMAND
# ==========================================

@app.route("/iot/next-command", methods=["GET"])
def iot_next_command():

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    try:
        # Lock the database while claiming one command.
        c.execute("BEGIN IMMEDIATE")

        c.execute("""
            SELECT id, prediction, angle
            FROM servo_commands
            WHERE status = 'pending'
            ORDER BY id ASC
            LIMIT 1
        """)

        command = c.fetchone()

        if command is None:
            conn.commit()
            return jsonify({
                "status": "success",
                "command_id": None,
                "prediction": None,
                "angle": None
            })

        command_id, prediction, angle = command

        # Mark it as processing so it cannot be sent again.
        c.execute("""
            UPDATE servo_commands
            SET status = 'processing'
            WHERE id = ? AND status = 'pending'
        """, (command_id,))

        conn.commit()

        return jsonify({
            "status": "success",
            "command_id": command_id,
            "prediction": prediction,
            "angle": angle
        })

    except Exception as e:
        conn.rollback()
        print("NEXT COMMAND ERROR:", str(e))

        return jsonify({
            "status": "error",
            "message": "Could not retrieve servo command"
        }), 500

    finally:
        conn.close()

# ==========================================
# ESP32: ACKNOWLEDGE COMPLETED COMMAND
# ==========================================

@app.route("/iot/ack-command", methods=["POST"])
def iot_ack_command():

    data = request.get_json(silent=True) or {}

    command_id = data.get("command_id")

    if command_id is None:
        return jsonify({
            "status": "error",
            "message": "Command ID missing"
        }), 400

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
        UPDATE servo_commands
        SET status = 'completed'
        WHERE id = ?
    """, (command_id,))

    updated = c.rowcount

    # Allow repeated acknowledgements safely.
    c.execute("""
        SELECT status
        FROM servo_commands
        WHERE id = ?
    """, (command_id,))

    result = c.fetchone()

    conn.commit()
    conn.close()

    if result is None:
        return jsonify({
            "status": "error",
            "message": "Command not found"
        }), 404

    return jsonify({
        "status": "success",
        "message": "Command acknowledged",
        "command_id": command_id,
        "completed": True
    })

# =========================
# RUN
# =========================


if __name__ == "__main__":
    app.run(
    host="0.0.0.0",
    port=5000,
    debug=True,
    ssl_context=("172.20.10.3+2.pem", "172.20.10.3+2-key.pem")
)
