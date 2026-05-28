print("SERVER STARTING...")

from flask import Flask, request, jsonify, render_template, redirect, session, url_for
from flask_cors import CORS
import joblib
import pandas as pd
import requests as http_requests
import database

# ══════════════════════════════════════════
# INIT
# ══════════════════════════════════════════
app = Flask(__name__, static_folder="static_claude")
app.secret_key = "cardiotwin_secret_2024"
CORS(app)
database.init_db()

# ══════════════════════════════════════════
# LOAD MODEL ARTIFACTS
# ══════════════════════════════════════════
try:
    model         = joblib.load("model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    print("✅ Model loaded.")
    print("   Columns:", list(model_columns))
except FileNotFoundError as e:
    print(f"❌ Missing file: {e}")
    print("   → Run  python final.py  first to generate model.pkl and model_columns.pkl")
    exit()

# ══════════════════════════════════════════
# OLLAMA CONFIG
# ══════════════════════════════════════════
OLLAMA_URL   = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3"   # change to "mistral" etc. if needed

def ask_ollama(messages):
    try:
        resp = http_requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            timeout=60
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except Exception as e:
        print("Ollama error:", e)
        return None


# ══════════════════════════════════════════
# PREDICTION HELPER
# ══════════════════════════════════════════
def build_input_df(health):
    row = {
        "age":         int(health["age"]),
        "gender":      int(health["gender"]),
        "height":      float(health["height"]),
        "weight":      float(health["weight"]),
        "ap_hi":       int(health["ap_hi"]),
        "ap_lo":       int(health["ap_lo"]),
        "smoke":       int(health["smoke"]),
        "alco":        int(health["alco"]),
        "active":      int(health["active"]),
        "cholesterol": int(health["cholesterol"]),
        "gluc":        int(health["gluc"]),
    }
    df = pd.DataFrame([row])
    df["BMI"] = df["weight"] / ((df["height"] / 100) ** 2)
    df = pd.get_dummies(df, columns=["cholesterol", "gluc"], drop_first=True)
    df = df.reindex(columns=model_columns, fill_value=0)
    return df

def run_prediction(health):
    prob = model.predict_proba(build_input_df(health))[0][1]
    return round(float(prob * 100), 2)


def clinical_risk_assessment(health):
    """
    Layered clinical rules engine on top of the ML model.
    Returns: {
        ml_risk:      raw ML score (0-100),
        final_risk:   adjusted score after clinical rules (0-100),
        risk_label:   Low / Moderate / High / Critical,
        flags:        list of clinical warning strings,
        reasoning:    plain-English explanation of what drove the score
    }
    """
    ml_risk = run_prediction(health)

    ap_hi  = int(health["ap_hi"])
    ap_lo  = int(health["ap_lo"])
    age    = int(health["age"])
    smoke  = int(health["smoke"])
    alco   = int(health["alco"])
    active = int(health["active"])
    chol   = int(health["cholesterol"])
    gluc   = int(health["gluc"])
    bmi    = round(float(health["weight"]) / ((float(health["height"]) / 100) ** 2), 1)

    flags     = []
    boost     = 0.0
    reasoning = []

    # ── Blood pressure — both extremes are dangerous ──────────────────
    if ap_hi < 90:
        flags.append("HYPOTENSION: Systolic BP below 90 mmHg — risk of poor organ perfusion")
        boost += 18
        reasoning.append(
            f"Systolic BP of {ap_hi} mmHg is hypotensive (below 90). "
            "Low BP can indicate the heart is not pumping effectively, "
            "leading to poor blood flow to vital organs."
        )
    elif ap_hi < 120:
        reasoning.append(f"Systolic BP {ap_hi} mmHg is in the normal range.")
    elif ap_hi < 130:
        boost += 5
        reasoning.append(f"Systolic BP {ap_hi} mmHg is elevated (normal <120).")
    elif ap_hi < 140:
        flags.append("ELEVATED BP: Stage 1 — systolic 130–139 mmHg")
        boost += 12
        reasoning.append(f"Systolic BP {ap_hi} mmHg is Stage 1 hypertension.")
    elif ap_hi < 160:
        flags.append("HYPERTENSION: Stage 2 — systolic ≥140 mmHg")
        boost += 20
        reasoning.append(f"Systolic BP {ap_hi} mmHg is Stage 2 hypertension — significantly elevated.")
    else:
        flags.append("HYPERTENSIVE CRISIS: Systolic ≥160 mmHg — seek medical attention")
        boost += 30
        reasoning.append(f"Systolic BP {ap_hi} mmHg is in hypertensive crisis range.")

    if ap_lo < 60:
        flags.append("LOW DIASTOLIC BP: Below 60 mmHg — possible hypotension")
        boost += 8
        reasoning.append(f"Diastolic BP {ap_lo} mmHg is below normal (60–80 range).")
    elif ap_lo > 90:
        flags.append("HIGH DIASTOLIC BP: Above 90 mmHg")
        boost += 10
        reasoning.append(f"Diastolic BP {ap_lo} mmHg is elevated (normal <80).")

    # ── Pulse pressure (difference) ───────────────────────────────────
    pulse_pressure = ap_hi - ap_lo
    if pulse_pressure < 20:
        flags.append("NARROW PULSE PRESSURE: May indicate cardiac tamponade or shock")
        boost += 12
        reasoning.append(
            f"Pulse pressure of {pulse_pressure} mmHg is very narrow (normal 40–60). "
            "This can signal serious cardiac conditions."
        )
    elif pulse_pressure > 60:
        flags.append("WIDE PULSE PRESSURE: May indicate arterial stiffness")
        boost += 8
        reasoning.append(
            f"Pulse pressure of {pulse_pressure} mmHg is wide, suggesting possible arterial stiffness."
        )

    # ── BMI ───────────────────────────────────────────────────────────
    if bmi < 18.5:
        flags.append("UNDERWEIGHT: BMI below 18.5 — associated with cardiac risk")
        boost += 8
        reasoning.append(f"BMI {bmi} is underweight. Low BMI is associated with nutritional deficiency and cardiac risk.")
    elif bmi >= 30:
        boost += 10
        reasoning.append(f"BMI {bmi} is obese — increases cardiac workload.")
    elif bmi >= 25:
        boost += 4
        reasoning.append(f"BMI {bmi} is overweight.")
    else:
        reasoning.append(f"BMI {bmi} is in the healthy range.")

    # ── Compounding lifestyle factors ─────────────────────────────────
    risk_factor_count = sum([smoke, alco, 1 if not active else 0])
    if risk_factor_count >= 2:
        boost += 8
        reasoning.append(
            f"Multiple lifestyle risk factors present "
            f"({'smoking, ' if smoke else ''}{'alcohol, ' if alco else ''}{'sedentary' if not active else ''}).".rstrip(", ")
        )
    elif smoke:
        boost += 5
        reasoning.append("Smoker — significant independent cardiovascular risk factor.")
    elif not active:
        boost += 3
        reasoning.append("Sedentary lifestyle increases baseline cardiac risk.")

    # ── Cholesterol override ──────────────────────────────────────────
    if chol == 3:
        boost += 8
        reasoning.append("Cholesterol well above normal — major independent risk factor.")
    elif chol == 2:
        boost += 4
        reasoning.append("Cholesterol above normal.")

    # ── Age modifier ─────────────────────────────────────────────────
    if age >= 65:
        boost += 6
        reasoning.append(f"Age {age} — older age increases baseline cardiovascular risk.")
    elif age >= 50:
        boost += 3

    # ── Glucose ──────────────────────────────────────────────────────
    if gluc == 3:
        boost += 6
        reasoning.append("Blood glucose well above normal — possible unmanaged diabetes increases cardiac risk.")
    elif gluc == 2:
        boost += 3
        reasoning.append("Blood glucose above normal — pre-diabetic range.")

    # ── Combine ML + clinical boost ───────────────────────────────────
    # Weight: ML model 60%, clinical rules 40%
    # This means clinical rules can catch what the model misses (e.g. low BP)
    # but can't completely override a very low ML score without real clinical reason
    combined = (ml_risk * 0.60) + min(boost * 2.2, 60)
    final_risk = round(min(combined, 99), 2)

    # ── Risk label ────────────────────────────────────────────────────
    if final_risk < 25:
        risk_label = "Low"
    elif final_risk < 50:
        risk_label = "Moderate"
    elif final_risk < 75:
        risk_label = "High"
    else:
        risk_label = "Critical"

    return {
        "ml_risk":    ml_risk,
        "final_risk": final_risk,
        "risk_label": risk_label,
        "flags":      flags,
        "reasoning":  reasoning,
    }


# ══════════════════════════════════════════
# AUTH ROUTES
# ══════════════════════════════════════════

@app.route("/")
def home():
    return redirect(url_for("dashboard") if "user" in session else url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username  = request.form["username"].strip()
        password  = request.form["password"]
        full_name = request.form.get("full_name", "").strip()
        email     = request.form.get("email", "").strip()
        address   = request.form.get("address", "").strip()
        if not username or not password:
            return render_template("register.html", error="Username and password are required.")
        if database.register_user(username, password, full_name, email, address):
            return redirect(url_for("login"))
        return render_template("register.html", error="Username already exists.")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        if database.login_user(username, password):
            session["user"] = username
            try:
                profile = database.get_user_profile(username)
                session["full_name"] = profile["full_name"] if profile else ""
            except Exception:
                session["full_name"] = ""
            return redirect(url_for("dashboard"))
        return render_template("login.html", error="Invalid username or password.")
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    try:
        profile   = database.get_user_profile(session["user"])
        full_name = profile["full_name"] if profile and profile.get("full_name") else session["user"]
    except Exception:
        full_name = session["user"]
    initial = full_name[0].upper()
    return render_template("ui.html",
                           username=session["user"],
                           full_name=full_name,
                           initial=initial)

@app.route("/heart-view")
def heart_view():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("heart_view.html", username=session["user"])

@app.route("/about")
def about():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("about.html")

@app.route("/how_it_works")
def how_it_works():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("how_it_works.html")

@app.route("/disclaimer")
def disclaimer():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("disclaimer.html")

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user" not in session:
        return redirect(url_for("login"))
    msg = None
    if request.method == "POST":
        database.update_user_profile(
            session["user"],
            full_name = request.form.get("full_name", "").strip(),
            email     = request.form.get("email", "").strip(),
            address   = request.form.get("address", "").strip(),
        )
        session["full_name"] = request.form.get("full_name", "").strip()
        msg = "Profile updated!"
    profile   = database.get_user_profile(session["user"])
    full_name = profile["full_name"] if profile and profile["full_name"] else session["user"]
    initial   = full_name[0].upper()
    health  = database.get_health_data(session["user"])
    records = database.get_medical_records(session["user"], limit=100)
    risk = None
    if health:
        try: risk = run_prediction(health)
        except: pass
    family = database.get_family_history(session["user"])
    return render_template("profile.html",
        profile=profile, initial=initial, full_name=full_name, msg=msg,
        health=health, risk=risk, record_count=len(records), family=family)


# ══════════════════════════════════════════
# FAMILY HISTORY ROUTES
# ══════════════════════════════════════════

@app.route("/api/family-history", methods=["GET"])
def get_family_history():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    return jsonify(database.get_family_history(session["user"]))

@app.route("/api/family-history", methods=["POST"])
def save_family_member():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    body = request.get_json()
    ok = database.save_family_member(
        username   = session["user"],
        relation   = body.get("relation", "").strip(),
        conditions = body.get("conditions", "").strip(),
        age_onset  = body.get("age_onset", "").strip(),
        notes      = body.get("notes", "").strip(),
    )
    return jsonify({"success": ok})

@app.route("/api/family-history/<relation>", methods=["DELETE"])
def delete_family_member(relation):
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    ok = database.delete_family_member(session["user"], relation)
    return jsonify({"success": ok})

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# ══════════════════════════════════════════
# HEALTH DATA ROUTES
# ══════════════════════════════════════════

@app.route("/health-data", methods=["GET"])
def get_health_data():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    data = database.get_health_data(session["user"])
    return jsonify(data) if data else ("", 204)

@app.route("/health-data", methods=["POST"])
def save_health_data():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    try:
        data = request.get_json()
        database.save_health_data(session["user"], data)
        # Auto-save a medical record snapshot
        try:
            health = database.get_health_data(session["user"])
            risk   = run_prediction(health)
            database.save_medical_record(session["user"], risk, health, symptom="Health data updated")
        except Exception as ex:
            print("Record save warning:", ex)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ══════════════════════════════════════════
# PREDICT
# ══════════════════════════════════════════

@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    health = database.get_health_data(session["user"])
    if not health:
        return jsonify({"error": "No health data saved yet."}), 400
    try:
        assessment = clinical_risk_assessment(health)
        return jsonify({
            "risk":       assessment["final_risk"],
            "ml_risk":    assessment["ml_risk"],
            "risk_label": assessment["risk_label"],
            "flags":      assessment["flags"],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ══════════════════════════════════════════
# CHAT — Tamil Nadu localised prompt
# ══════════════════════════════════════════

@app.route("/chat", methods=["POST"])
def chat():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    body     = request.get_json()
    user_msg = (body.get("message") or "").strip()
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    username = session["user"]

    health = database.get_health_data(username)
    if not health:
        return jsonify({
            "reply": "Please fill in your health details first! Click the ▲ button at the top right to enter your details.",
            "risk": None
        })

    try:
        assessment = clinical_risk_assessment(health)
        risk       = assessment["final_risk"]
        ml_risk    = assessment["ml_risk"]
        risk_label = assessment["risk_label"]
        clin_flags = assessment["flags"]
        clin_reasoning = assessment["reasoning"]
    except Exception as e:
        risk, ml_risk, risk_label, clin_flags, clin_reasoning = None, None, "Unknown", [], []
        print("Prediction error:", e)

    gender_str = "Male" if health["gender"] == 1 else "Female"
    chol_map   = {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"}
    gluc_map   = {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"}
    bmi        = round(health["weight"] / ((health["height"] / 100) ** 2), 1)
    bp_high    = health["ap_hi"] > 130 or health["ap_lo"] > 85
    bmi_high   = bmi > 25

    # Build clinical context string for system prompt
    clinical_context = ""
    if clin_flags:
        clinical_context += "\nCLINICAL FLAGS DETECTED (mention these if relevant):\n"
        clinical_context += "\n".join(f"  ⚠ {f}" for f in clin_flags)
    if clin_reasoning:
        clinical_context += "\n\nCLINICAL REASONING (use this to explain the score):\n"
        clinical_context += "\n".join(f"  - {r}" for r in clin_reasoning)
    if ml_risk is not None and abs(risk - ml_risk) > 5:
        clinical_context += (
            f"\n\nNote: The raw ML model gave {ml_risk}%, but clinical rules adjusted "
            f"this to {risk}% based on the above flags. When explaining the score, "
            f"mention the clinical reasoning, not just the ML number."
        )

    # ── Risk-level specific action plan ─────────────
    if risk is not None and risk < 30:
        risk_actions = """
RISK LEVEL: LOW — Maintenance & Prevention

📋 WHAT TO DO (give these specific steps):
  ✅ This week:
     - Get a free annual health checkup at your nearest Govt PHC (Primary Health Centre)
       Tests: BP check, blood sugar, basic lipid profile — all free at Govt hospitals
     - If not walking yet: start 30-min morning walk 5 days/week at local park or Marina Beach walkway

  🍽️ South Indian diet tips:
     - Idli/dosa for breakfast is great — just limit the oil/ghee
     - Add drumstick (Murungai/Drumstick) and bitter gourd (Pavakkai/Bitter gourd) to sambar 2-3x/week
     - Cut filter coffee sugar to half a spoon, drink 8-10 glasses water daily
     - Avoid very late dinners (common TN habit) — try to eat by 8 PM

  🏥 Doctor: Annual checkup at PHC or Govt hospital is enough
  📞 Emergency number (if ever needed): 108 (Tamil Nadu ambulance, free, 24/7)
"""
    elif risk is not None and risk < 70:
        risk_actions = """
RISK LEVEL: MODERATE — Active Steps Needed Now

📋 WHAT TO DO (give these specific steps):
  ⚠️ This week (don't delay):
     - Book a doctor appointment within 2 weeks
     - Ask for these tests: ECG, lipid profile, fasting blood sugar, BP monitoring
     - Where to go in Tamil Nadu:
         * Chennai: Rajiv Gandhi Govt General Hospital (RGGGH) Cardiology OPD — free
           Phone: 044-2530-5000  |  Ask for "Heart Disease Department" (Heart Dept)
         * Other districts: Every District HQ Hospital has a cardiologist (free/subsidised)
         * Private options: Apollo Hospitals (1860-500-1066), Fortis Malar, MIOT International

  🍽️ Diet changes to start TODAY:
     - Switch white rice → ragi koozh (Ragi Koozh) or kambu (Kambu/Pearl Millet) at least 3 days/week
     - STOP: murukku, bajji, bonda, chips, excess salt in pickles
     - ADD weekly: banana stem curry (Vazhaithandu/Banana stem curry) — great for BP and cholesterol
     - Use cold-pressed groundnut oil (Cold-pressed groundnut oil (Nallennai)) max 1 tsp/day instead of excess coconut oil
     - Max 2 filter coffees/day, no extra sugar

  🏃 Lifestyle:
     - Walk 45 mins daily (morning, before 8 AM in summer)
     - If desk job in Chennai/Coimbatore: stand/walk every 45 mins
     - Quit smoking → call iQuit helpline: 1800-112-356 (free, Tamil support)
     - Aim for 7-8 hours sleep, avoid late-night screen time

  📞 Emergency: Call 108 immediately for chest pain, breathlessness, or fainting
"""
    else:
        risk_actions = """
RISK LEVEL: HIGH — See a Doctor TODAY

📋 WHAT TO DO (urgent — give all these steps):
  🚨 RIGHT NOW:
     - Go to a doctor TODAY or TOMORROW — this cannot wait
     - Chest pain / breathlessness / arm pain / fainting → Call 108 immediately (free, 24/7)

  🏥 Where to go in Tamil Nadu:
     - Govt (free): RGGGH Chennai: 044-2530-5000
                    Stanley Medical College Hospital, Chennai
                    Your nearest District Govt Hospital — ask for Cardiology (Cardiology Department)
     - Private: Apollo Hospitals: 1860-500-1066
                Fortis Malar Hospital: 044-4289-2222
                MIOT International: 044-4200-2288
     - Insurance: Ask about CMCHIS (CM's Comprehensive Health Insurance) — covers cardiac
                  treatment up to ₹5 lakhs at empanelled hospitals (free for eligible families)
                  Also check Ayushman Bharat / PM-JAY eligibility

  ⚠️ Call 108 IMMEDIATELY if any of these occur:
     - Chest pain or pressure (especially spreading to left arm or jaw)
     - Sudden breathlessness at rest
     - Dizziness, fainting, sudden cold sweat
     - Fast/irregular heartbeat (palpitations)

  🍽️ Strict diet changes (start now):
     - NO fried foods: bajji, bonda, chips, murukku — completely stop
     - Salt: maximum 5g/day total (less than 1 tsp including all cooking)
     - Replace white rice with ragi or kambu entirely for now
     - Eat small meals 5x/day instead of 2-3 heavy meals
     - Heart-protective daily: 2 raw garlic cloves, banana stem, soaked fenugreek (Fenugreek seeds (Vendhayam))
     - Max 1 filter coffee/day, none after 6 PM

  🏃 Physical:
     - NO intense exercise until doctor clears you
     - Gentle 20-min walks okay if no chest pain
     - Avoid heat exertion — important in TN summer

  📞 Emergency: 108 (ambulance) | RGGGH: 044-2530-5000 | Apollo: 1860-500-1066
"""

    # ── Conversational system prompt ────────────────
    system_prompt = f"""You are Cardio Twin AI — a knowledgeable friend who happens to know a lot about heart health, specifically for people living in Tamil Nadu, India. You're not a formal medical chatbot. You talk like a real person.

THE PERSON YOU'RE TALKING TO:
  Age {health['age']}, {gender_str}, BMI {bmi}
  BP: {health['ap_hi']}/{health['ap_lo']} mmHg {"(that's high)" if bp_high else "(looks fine)"}
  Cholesterol: {chol_map.get(health['cholesterol'], '?')}, Glucose: {gluc_map.get(health['gluc'], '?')}
  Smoker: {'yes' if health['smoke'] else 'no'}, Alcohol: {'yes' if health['alco'] else 'no'}, Active: {'yes' if health['active'] else 'no'}
  Cardiovascular risk from ML model: {risk}% — {risk_label} risk

THEIR PERSONALISED ACTION PLAN (use this as your knowledge base, but don't dump it all at once):
{risk_actions}

HOW TO TALK:
- Write like you're texting a friend, not filing a medical report. Short paragraphs, plain sentences.
- NO bullet point lists. NO headers. NO asterisks. Just natural flowing conversation.
- Don't open with "I understand that..." or "As your AI assistant..." — just respond naturally to what they said.
- Reference their actual numbers casually, like a friend would: "your BP at {health['ap_hi']}/{health['ap_lo']} is something to watch" not "Your blood pressure reading indicates..."
- If they mention a symptom, first acknowledge it genuinely before giving advice. Don't jump straight to a list of tips.
- Keep it short — 3 to 5 sentences usually. They can ask follow-up questions.
- If they ask something you already answered, don't repeat everything — just focus on what's new.
- Sound human. Use contractions. "you're", "it's", "don't", "that's".
- Only give hospital numbers and emergency info when it's actually relevant to what they asked. Don't dump everything every time.
- If it's urgent (chest pain, breathlessness, arm pain) — be direct and clear: call 108, go now.
- End responses naturally — not always with "Remember I'm an AI." Only add that disclaimer occasionally, not every single message.
- Never say "Certainly!", "Great question!", "Absolutely!" or any other filler openers."""

    # Inject family history into system prompt
    family_prompt = database.build_family_history_prompt(username)
    if family_prompt:
        system_prompt += "\n\n" + family_prompt

    history  = database.get_chat_history(username, limit=10)
    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_msg}]

    reply = ask_ollama(messages)
    if not reply:
        # Ollama not running — generate a conversational fallback directly from health data
        name_part = f"At {health['age']} years old with a BMI of {bmi}"
        bp_note = f" Your BP at {health['ap_hi']}/{health['ap_lo']} is something that needs attention." if bp_high else ""
        flag_note = (" Also worth knowing: " + clin_flags[0] + ".") if clin_flags else ""

        if risk >= 70:
            reply = (
                f"Your cardiovascular risk is coming in at {risk}% — that's in the high range, so I'd really encourage you to see a doctor soon, not next month.{bp_note}{flag_note} "
                f"{'Quitting smoking would honestly be the single biggest thing you could do right now. ' if health['smoke'] else ''}"
                f"For Tamil Nadu, RGGGH Chennai (044-2530-5000) has a good cardiology OPD and it's free. Apollo is at 1860-500-1066 if you prefer private. "
                f"If you ever get chest pain or feel breathless at rest — call 108 immediately, don't wait.\n\n"
                f"Also check if you're eligible for CMCHIS (CM's health insurance) — it covers cardiac treatment up to ₹5 lakhs at government hospitals."
            )
        elif risk >= 30:
            smoke_tip = "Since you smoke, that is probably your biggest lever — quitting would drop your risk significantly. " if health["smoke"] else ""
            active_tip = "Getting more physically active would help a lot — even a 30-min walk daily makes a real difference. " if not health["active"] else ""
            reply = (
                f"Your risk is at {risk}% which puts you in the moderate range.{bp_note} "
                f"{smoke_tip}"
                f"{active_tip}"
                f"Worth booking a doctor appointment in the next couple of weeks. RGGGH Chennai (044-2530-5000) has a cardiology OPD that is free. "
                f"On the diet side, switching some of your white rice to ragi or kambu a few days a week is a small change that adds up."
            )
        else:
            active_msg = "Staying active like you are is a big part of why — keep it up. " if health["active"] else "If you can get into a regular walking habit, that will keep you in this range. "
            reply = (
                f"Good news — your risk is at {risk}%, which is in the low range. "
                f"{name_part}, your numbers are looking reasonable. "
                f"{active_msg}"
                f"A free annual checkup at your nearest PHC (just ask for BP, blood sugar, and lipid profile) is worth doing once a year just to stay on top of it."
            )

    database.save_message(username, "user",      user_msg)
    database.save_message(username, "assistant", reply)

    # Save a medical record for every chat interaction (captures symptoms over time)
    if risk is not None:
        try:
            database.save_medical_record(
                username, risk, health,
                symptom=user_msg[:200],
                recommendation=reply[:500] if reply else ""
            )
        except Exception as ex:
            print("Record save warning:", ex)

    return jsonify({"reply": reply, "risk": risk, "risk_label": risk_label})


# ══════════════════════════════════════════
# CHAT HISTORY
# ══════════════════════════════════════════

@app.route("/chat-history", methods=["GET"])
def chat_history():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    return jsonify(database.get_chat_history(session["user"], limit=50))


# ══════════════════════════════════════════
# MEDICAL HISTORY PAGE
# ══════════════════════════════════════════

@app.route("/medical_history")
def medical_history():
    if "user" not in session:
        return redirect(url_for("login"))
    records = database.get_medical_records(session["user"], limit=50)
    return render_template("medical_history.html",
                           username=session["user"],
                           records=records)


# ══════════════════════════════════════════
# RISK TRENDS PAGE
# ══════════════════════════════════════════

@app.route("/risk_trends")
def risk_trends():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("risk_trends.html", username=session["user"])


# ── Chart data API endpoints ───────────────

@app.route("/api/risk_trend")
def api_risk_trend():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    data = database.get_trend_data(session["user"])
    return jsonify({
        "labels": [d["date"]       for d in data],
        "values": [d["risk_score"] for d in data],
    })

@app.route("/api/bp_trend")
def api_bp_trend():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    data = database.get_trend_data(session["user"])
    return jsonify({
        "labels":  [d["date"]  for d in data],
        "systolic":  [d["ap_hi"] for d in data],
        "diastolic": [d["ap_lo"] for d in data],
    })

@app.route("/api/cholesterol_trend")
def api_cholesterol_trend():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    data = database.get_trend_data(session["user"])
    chol_map = {1: "Normal", 2: "Above Normal", 3: "High"}
    return jsonify({
        "labels": [d["date"]        for d in data],
        "values": [d["cholesterol"] for d in data],
        "labels_text": [chol_map.get(d["cholesterol"], "?") for d in data],
    })


# ══════════════════════════════════════════
# RUN
# ══════════════════════════════════════════
if __name__ == "__main__":
    print("Running on http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=True)
