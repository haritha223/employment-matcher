"""
Flask Application for the Employment Matcher System.
Provides a web interface and API endpoint for job match prediction.
"""

import os
import sys
from flask import Flask, request, jsonify, render_template_string

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    load_model, preprocess_input, decode_prediction,
    validate_input, get_match_description, VALID_VALUES, FEATURE_COLUMNS
)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model.pkl')

app = Flask(__name__)

# Load model at startup
model = None

def get_model():
    global model
    if model is None:
        model = load_model(MODEL_PATH)
    return model

# ─────────────────────────────────────────────────────────
# HTML TEMPLATE
# ─────────────────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Employment Matcher | Inclusive Job Matching</title>
    <meta name="description" content="AI-powered Employment Matcher System for inclusive job matching. Finds suitable job opportunities based on skills, experience, and accessibility needs.">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e1a;
            --bg-secondary: #111827;
            --bg-card: rgba(17, 24, 39, 0.8);
            --bg-input: rgba(30, 41, 59, 0.6);
            --border-color: rgba(99, 102, 241, 0.2);
            --border-focus: rgba(99, 102, 241, 0.6);
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --accent-glow: rgba(99, 102, 241, 0.3);
            --success: #10b981;
            --success-bg: rgba(16, 185, 129, 0.1);
            --warning: #f59e0b;
            --warning-bg: rgba(245, 158, 11, 0.1);
            --danger: #ef4444;
            --danger-bg: rgba(239, 68, 68, 0.1);
            --gradient-primary: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
            --gradient-bg: linear-gradient(135deg, #0a0e1a 0%, #1a1040 50%, #0a0e1a 100%);
            --shadow-glow: 0 0 40px rgba(99, 102, 241, 0.15);
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--gradient-bg);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* Animated background particles */
        .bg-particles {
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
        }
        .bg-particles .orb {
            position: absolute;
            border-radius: 50%;
            filter: blur(80px);
            opacity: 0.15;
            animation: float 20s ease-in-out infinite;
        }
        .bg-particles .orb:nth-child(1) {
            width: 400px; height: 400px;
            background: #6366f1;
            top: -100px; left: -100px;
            animation-delay: 0s;
        }
        .bg-particles .orb:nth-child(2) {
            width: 300px; height: 300px;
            background: #8b5cf6;
            top: 50%; right: -100px;
            animation-delay: -7s;
            animation-duration: 25s;
        }
        .bg-particles .orb:nth-child(3) {
            width: 350px; height: 350px;
            background: #a78bfa;
            bottom: -100px; left: 30%;
            animation-delay: -14s;
            animation-duration: 22s;
        }

        @keyframes float {
            0%, 100% { transform: translate(0, 0) scale(1); }
            25% { transform: translate(60px, -40px) scale(1.1); }
            50% { transform: translate(-30px, 60px) scale(0.95); }
            75% { transform: translate(40px, 30px) scale(1.05); }
        }

        .container {
            position: relative;
            z-index: 1;
            max-width: 900px;
            margin: 0 auto;
            padding: 30px 20px 60px;
        }

        /* ── Header ── */
        .header {
            text-align: center;
            margin-bottom: 40px;
            animation: fadeInDown 0.8s ease-out;
        }
        .header .logo-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 70px; height: 70px;
            background: var(--gradient-primary);
            border-radius: 18px;
            font-size: 32px;
            margin-bottom: 18px;
            box-shadow: var(--shadow-glow);
            animation: pulse-glow 3s ease-in-out infinite;
        }
        .header h1 {
            font-size: 2.4rem;
            font-weight: 800;
            background: var(--gradient-primary);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 8px;
            letter-spacing: -0.5px;
        }
        .header p {
            font-size: 1.05rem;
            color: var(--text-secondary);
            max-width: 550px;
            margin: 0 auto;
            line-height: 1.6;
        }

        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-30px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulse-glow {
            0%, 100% { box-shadow: 0 0 20px rgba(99,102,241,0.2); }
            50% { box-shadow: 0 0 40px rgba(99,102,241,0.4); }
        }

        /* ── Info Banner ── */
        .info-banner {
            background: rgba(99, 102, 241, 0.08);
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 14px;
            padding: 16px 22px;
            margin-bottom: 30px;
            display: flex;
            align-items: center;
            gap: 14px;
            animation: fadeIn 0.8s ease-out 0.2s both;
        }
        .info-banner i {
            font-size: 1.3rem;
            color: var(--accent-primary);
        }
        .info-banner span {
            color: var(--text-secondary);
            font-size: 0.9rem;
            line-height: 1.5;
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        /* ── Form Card ── */
        .form-card {
            background: var(--bg-card);
            backdrop-filter: blur(20px);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            padding: 36px;
            box-shadow: var(--shadow-glow);
            animation: fadeInUp 0.8s ease-out 0.3s both;
        }

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .form-card .section-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 22px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .form-card .section-title i {
            color: var(--accent-primary);
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .form-group.full-width {
            grid-column: 1 / -1;
        }
        .form-group label {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.8px;
        }
        .form-group select {
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 12px 14px;
            font-size: 0.95rem;
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            cursor: pointer;
            transition: all 0.3s ease;
            appearance: none;
            -webkit-appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='2'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 14px center;
        }
        .form-group select:focus {
            outline: none;
            border-color: var(--border-focus);
            box-shadow: 0 0 0 3px var(--accent-glow);
        }
        .form-group select:hover {
            border-color: rgba(99, 102, 241, 0.4);
        }

        /* ── Accessibility highlight ── */
        .accessibility-highlight {
            background: rgba(139, 92, 246, 0.06);
            border: 1px solid rgba(139, 92, 246, 0.15);
            border-radius: 12px;
            padding: 14px;
            margin-top: 6px;
        }
        .accessibility-highlight label {
            color: #a78bfa !important;
        }

        /* ── Submit Button ── */
        .btn-predict {
            width: 100%;
            padding: 16px;
            margin-top: 28px;
            background: var(--gradient-primary);
            border: none;
            border-radius: 12px;
            color: white;
            font-size: 1.05rem;
            font-weight: 700;
            font-family: 'Inter', sans-serif;
            cursor: pointer;
            transition: all 0.3s ease;
            letter-spacing: 0.5px;
            position: relative;
            overflow: hidden;
        }
        .btn-predict::before {
            content: '';
            position: absolute;
            top: 0; left: -100%; width: 100%; height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent);
            transition: left 0.5s ease;
        }
        .btn-predict:hover::before { left: 100%; }
        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 30px rgba(99, 102, 241, 0.4);
        }
        .btn-predict:active { transform: translateY(0); }
        .btn-predict:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .btn-predict .spinner {
            display: none;
            width: 20px; height: 20px;
            border: 2px solid rgba(255,255,255,0.3);
            border-top-color: white;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin: 0 auto;
        }
        .btn-predict.loading .btn-text { display: none; }
        .btn-predict.loading .spinner { display: inline-block; }

        @keyframes spin { to { transform: rotate(360deg); } }

        /* ── Result Card ── */
        .result-card {
            margin-top: 28px;
            border-radius: 16px;
            overflow: hidden;
            animation: fadeInUp 0.5s ease-out;
            display: none;
        }
        .result-card.show { display: block; }

        .result-header {
            padding: 22px 28px;
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .result-header .result-icon {
            width: 52px; height: 52px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
        }
        .result-header .result-info h3 {
            font-size: 1.3rem;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .result-header .result-info p {
            font-size: 0.9rem;
            opacity: 0.85;
        }

        .result-body {
            padding: 0 28px 22px;
            font-size: 0.92rem;
            line-height: 1.7;
            color: var(--text-secondary);
        }

        /* Result themes */
        .result-card.good {
            background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(16,185,129,0.04));
            border: 1px solid rgba(16,185,129,0.25);
        }
        .result-card.good .result-icon { background: var(--success-bg); color: var(--success); }
        .result-card.good .result-info h3 { color: var(--success); }

        .result-card.medium {
            background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(245,158,11,0.04));
            border: 1px solid rgba(245,158,11,0.25);
        }
        .result-card.medium .result-icon { background: var(--warning-bg); color: var(--warning); }
        .result-card.medium .result-info h3 { color: var(--warning); }

        .result-card.poor {
            background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(239,68,68,0.04));
            border: 1px solid rgba(239,68,68,0.25);
        }
        .result-card.poor .result-icon { background: var(--danger-bg); color: var(--danger); }
        .result-card.poor .result-info h3 { color: var(--danger); }

        /* ── Features Grid ── */
        .features-section {
            margin-top: 50px;
            animation: fadeIn 1s ease-out 0.6s both;
        }
        .features-section h2 {
            text-align: center;
            font-size: 1.4rem;
            font-weight: 700;
            margin-bottom: 24px;
            color: var(--text-primary);
        }
        .features-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
        }
        .feature-item {
            background: var(--bg-card);
            backdrop-filter: blur(10px);
            border: 1px solid var(--border-color);
            border-radius: 14px;
            padding: 22px;
            text-align: center;
            transition: all 0.3s ease;
        }
        .feature-item:hover {
            transform: translateY(-4px);
            border-color: var(--accent-primary);
            box-shadow: var(--shadow-glow);
        }
        .feature-item .feat-icon {
            width: 48px; height: 48px;
            border-radius: 12px;
            background: rgba(99, 102, 241, 0.1);
            color: var(--accent-primary);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            margin-bottom: 12px;
        }
        .feature-item h4 {
            font-size: 0.95rem;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .feature-item p {
            font-size: 0.82rem;
            color: var(--text-muted);
            line-height: 1.5;
        }

        /* ── Footer ── */
        .footer {
            text-align: center;
            margin-top: 50px;
            padding: 20px;
            color: var(--text-muted);
            font-size: 0.82rem;
        }
        .footer a { color: var(--accent-primary); text-decoration: none; }

        /* ── Responsive ── */
        @media (max-width: 700px) {
            .form-grid { grid-template-columns: 1fr; }
            .features-grid { grid-template-columns: 1fr; }
            .header h1 { font-size: 1.8rem; }
            .form-card { padding: 24px; }
        }

        /* ── Error toast ── */
        .error-toast {
            position: fixed;
            top: 20px;
            right: 20px;
            background: rgba(239, 68, 68, 0.95);
            color: white;
            padding: 14px 22px;
            border-radius: 10px;
            font-size: 0.9rem;
            z-index: 1000;
            display: none;
            animation: slideIn 0.3s ease-out;
            max-width: 350px;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateX(40px); }
            to { opacity: 1; transform: translateX(0); }
        }
    </style>
</head>
<body>

    <!-- Background particles -->
    <div class="bg-particles">
        <div class="orb"></div>
        <div class="orb"></div>
        <div class="orb"></div>
    </div>

    <!-- Error toast -->
    <div class="error-toast" id="errorToast"></div>

    <div class="container">
        <!-- Header -->
        <header class="header">
            <div class="logo-icon">
                <i class="fas fa-briefcase"></i>
            </div>
            <h1>Employment Matcher</h1>
            <p>AI-powered inclusive job matching system that considers accessibility needs to find the best opportunities for you.</p>
        </header>

        <!-- Info Banner -->
        <div class="info-banner">
            <i class="fas fa-universal-access"></i>
            <span>This system uses a <strong>Random Forest Algorithm</strong> to predict job compatibility based on your skills, experience, and accessibility requirements — ensuring inclusive employment opportunities for everyone.</span>
        </div>

        <!-- Form Card -->
        <div class="form-card">
            <div class="section-title">
                <i class="fas fa-user-edit"></i>
                Candidate Profile
            </div>

            <form id="matchForm" onsubmit="return handleSubmit(event)">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="skills"><i class="fas fa-cogs"></i> Skills</label>
                        <select id="skills" name="skills" required>
                            <option value="" disabled selected>Select your primary skill</option>
                            <option value="programming">Programming</option>
                            <option value="data_entry">Data Entry</option>
                            <option value="data_analysis">Data Analysis</option>
                            <option value="graphic_design">Graphic Design</option>
                            <option value="writing">Writing</option>
                            <option value="accounting">Accounting</option>
                            <option value="customer_service">Customer Service</option>
                            <option value="sales">Sales</option>
                            <option value="teaching">Teaching</option>
                            <option value="reception">Reception</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="job_type"><i class="fas fa-th-large"></i> Job Type</label>
                        <select id="job_type" name="job_type" required>
                            <option value="" disabled selected>Select job type</option>
                            <option value="technical">Technical</option>
                            <option value="creative">Creative</option>
                            <option value="clerical">Clerical</option>
                            <option value="service">Service</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="experience_level"><i class="fas fa-chart-line"></i> Experience Level</label>
                        <select id="experience_level" name="experience_level" required>
                            <option value="" disabled selected>Select experience</option>
                            <option value="entry">Entry Level</option>
                            <option value="mid">Mid Level</option>
                            <option value="senior">Senior Level</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="education_level"><i class="fas fa-graduation-cap"></i> Education Level</label>
                        <select id="education_level" name="education_level" required>
                            <option value="" disabled selected>Select education</option>
                            <option value="high_school">High School</option>
                            <option value="bachelors">Bachelor's Degree</option>
                            <option value="masters">Master's Degree</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="preferred_work_mode"><i class="fas fa-laptop-house"></i> Preferred Work Mode</label>
                        <select id="preferred_work_mode" name="preferred_work_mode" required>
                            <option value="" disabled selected>Select work mode</option>
                            <option value="remote">Remote</option>
                            <option value="onsite">On-site</option>
                            <option value="hybrid">Hybrid</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="location_flexibility"><i class="fas fa-map-marker-alt"></i> Location Flexibility</label>
                        <select id="location_flexibility" name="location_flexibility" required>
                            <option value="" disabled selected>Select flexibility</option>
                            <option value="flexible">Flexible</option>
                            <option value="fixed">Fixed Location</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="language_proficiency"><i class="fas fa-language"></i> Language Proficiency</label>
                        <select id="language_proficiency" name="language_proficiency" required>
                            <option value="" disabled selected>Select language</option>
                            <option value="english">English</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="job_category"><i class="fas fa-folder-open"></i> Job Category</label>
                        <select id="job_category" name="job_category" required>
                            <option value="" disabled selected>Select category</option>
                            <option value="software_development">Software Development</option>
                            <option value="administration">Administration</option>
                            <option value="design">Design</option>
                            <option value="finance">Finance</option>
                            <option value="retail">Retail</option>
                            <option value="content_creation">Content Creation</option>
                            <option value="education">Education</option>
                        </select>
                    </div>

                    <div class="form-group full-width">
                        <div class="accessibility-highlight">
                            <label for="accessibility_needs"><i class="fas fa-universal-access"></i> Accessibility Needs</label>
                            <select id="accessibility_needs" name="accessibility_needs" required style="margin-top:8px; width:100%; background: var(--bg-input); border: 1px solid rgba(139,92,246,0.3); border-radius: 10px; padding: 12px 14px; font-size: 0.95rem; color: var(--text-primary); font-family: 'Inter', sans-serif; cursor: pointer; appearance: none; -webkit-appearance: none; background-image: url('data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%2212%22 height=%2212%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%2294a3b8%22 stroke-width=%222%22%3E%3Cpolyline points=%226 9 12 15 18 9%22%3E%3C/polyline%3E%3C/svg%3E'); background-repeat: no-repeat; background-position: right 14px center;">
                                <option value="" disabled selected>Select accessibility requirement</option>
                                <option value="none">None</option>
                                <option value="wheelchair_accessible">Wheelchair Accessible</option>
                                <option value="screen_reader">Screen Reader Compatible</option>
                                <option value="hearing_aid">Hearing Aid Support</option>
                                <option value="visual_impairment">Visual Impairment Support</option>
                            </select>
                        </div>
                    </div>
                </div>

                <button type="submit" class="btn-predict" id="btnPredict">
                    <span class="btn-text"><i class="fas fa-search"></i>&nbsp; Predict Job Match</span>
                    <span class="spinner"></span>
                </button>
            </form>

            <!-- Result Card -->
            <div class="result-card" id="resultCard">
                <div class="result-header">
                    <div class="result-icon" id="resultIcon"></div>
                    <div class="result-info">
                        <h3 id="resultTitle"></h3>
                        <p id="resultLabel"></p>
                    </div>
                </div>
                <div class="result-body" id="resultBody"></div>
            </div>
        </div>

        <!-- Features Section -->
        <section class="features-section">
            <h2>How It Works</h2>
            <div class="features-grid">
                <div class="feature-item">
                    <div class="feat-icon"><i class="fas fa-database"></i></div>
                    <h4>Data-Driven</h4>
                    <p>Trained on diverse employment datasets including accessibility features.</p>
                </div>
                <div class="feature-item">
                    <div class="feat-icon"><i class="fas fa-tree"></i></div>
                    <h4>Random Forest</h4>
                    <p>Ensemble learning algorithm providing robust and accurate predictions.</p>
                </div>
                <div class="feature-item">
                    <div class="feat-icon"><i class="fas fa-wheelchair"></i></div>
                    <h4>Accessibility First</h4>
                    <p>Considers accessibility needs as a core matching criterion.</p>
                </div>
            </div>
        </section>

        <footer class="footer">
            <p>Employment Matcher System &copy; 2026 &mdash; Built with <i class="fas fa-heart" style="color: var(--danger);"></i> for inclusive hiring</p>
        </footer>
    </div>

    <script>
        async function handleSubmit(e) {
            e.preventDefault();
            
            const btn = document.getElementById('btnPredict');
            const resultCard = document.getElementById('resultCard');
            btn.classList.add('loading');
            btn.disabled = true;
            resultCard.classList.remove('show');

            const formData = {
                skills: document.getElementById('skills').value,
                job_type: document.getElementById('job_type').value,
                experience_level: document.getElementById('experience_level').value,
                accessibility_needs: document.getElementById('accessibility_needs').value,
                education_level: document.getElementById('education_level').value,
                preferred_work_mode: document.getElementById('preferred_work_mode').value,
                location_flexibility: document.getElementById('location_flexibility').value,
                language_proficiency: document.getElementById('language_proficiency').value,
                job_category: document.getElementById('job_category').value
            };

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Prediction failed');
                }

                showResult(data);
            } catch (err) {
                showError(err.message);
            } finally {
                btn.classList.remove('loading');
                btn.disabled = false;
            }
        }

        function showResult(data) {
            const card = document.getElementById('resultCard');
            const icon = document.getElementById('resultIcon');
            const title = document.getElementById('resultTitle');
            const label = document.getElementById('resultLabel');
            const body = document.getElementById('resultBody');

            card.className = 'result-card show ' + data.match_result.toLowerCase();

            const icons = {
                'Good': '<i class="fas fa-check-circle"></i>',
                'Medium': '<i class="fas fa-exclamation-circle"></i>',
                'Poor': '<i class="fas fa-times-circle"></i>'
            };
            const titles = {
                'Good': 'Excellent Match!',
                'Medium': 'Moderate Match',
                'Poor': 'Low Compatibility'
            };

            icon.innerHTML = icons[data.match_result] || '';
            title.textContent = titles[data.match_result] || data.match_result;
            label.textContent = 'Match Result: ' + data.match_result;
            body.textContent = data.description;

            card.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }

        function showError(msg) {
            const toast = document.getElementById('errorToast');
            toast.textContent = msg;
            toast.style.display = 'block';
            setTimeout(() => { toast.style.display = 'none'; }, 4000);
        }
    </script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main page."""
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for job match prediction.
    
    Expects JSON body with fields:
        skills, job_type, experience_level, accessibility_needs,
        education_level, preferred_work_mode, location_flexibility,
        language_proficiency, job_category
    
    Returns:
        JSON with match_result ('Good', 'Medium', 'Poor') and description.
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        # Validate input
        is_valid, error_msg = validate_input(data)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        # Preprocess input
        processed_input = preprocess_input(data)
        
        # Get prediction
        clf = get_model()
        prediction = clf.predict(processed_input)[0]
        
        # Decode prediction
        result = decode_prediction(prediction)
        description = get_match_description(result)
        
        return jsonify({
            'match_result': result,
            'description': description,
            'input_summary': data
        })
    
    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except FileNotFoundError as fe:
        return jsonify({'error': str(fe)}), 500
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


@app.route('/api/options', methods=['GET'])
def get_options():
    """Return all valid input options for the form."""
    return jsonify(VALID_VALUES)


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n🚀 Starting Employment Matcher Server...")
    print("   URL: http://127.0.0.1:5000")
    print("   Press Ctrl+C to stop\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
