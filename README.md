# 🧑‍💼 Employment Matcher System

An AI-powered **Employment Matcher System** designed to assist disabled individuals in finding suitable job opportunities based on their skills, experience, and accessibility needs.

## 🌟 Overview

This system uses the **Random Forest Algorithm**, a machine learning technique, to predict the compatibility between a candidate and a job role. The model is trained on a dataset containing features such as skills, job type, experience level, and accessibility requirements.

When a user provides input data through the web interface, it is preprocessed and passed to the trained model, which returns a match result — **Good**, **Medium**, or **Poor**.

## 📁 Project Structure

```
employment-matcher/
│
├── data/
│   └── jobs.csv              # Training dataset (150 records)
│
├── model/
│   └── model.pkl             # Trained Random Forest model
│
├── src/
│   ├── train.py              # Model training script
│   ├── app.py                # Flask web application
│   └── utils.py              # Utility functions
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 🔧 Features

| Feature | Description |
|---------|-------------|
| **Skills** | Primary skill of the candidate (e.g., programming, data entry) |
| **Job Type** | Category of job (technical, creative, clerical, service) |
| **Experience Level** | Entry, mid, or senior level |
| **Accessibility Needs** | Wheelchair accessible, screen reader, hearing aid, visual impairment, or none |
| **Education Level** | High school, bachelor's, or master's degree |
| **Work Mode** | Remote, on-site, or hybrid |
| **Location Flexibility** | Flexible or fixed location |
| **Language Proficiency** | Language capabilities |
| **Job Category** | Target job industry |

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Navigate to the project directory:**
   ```bash
   cd employment-matcher
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model:**
   ```bash
   python src/train.py
   ```

4. **Run the application:**
   ```bash
   python src/app.py
   ```

5. **Open your browser:**
   ```
   http://127.0.0.1:5000
   ```

## 📊 Model Details

- **Algorithm:** Random Forest Classifier
- **Estimators:** 100 trees
- **Features:** 9 categorical features (label-encoded)
- **Target Classes:** Good, Medium, Poor
- **Evaluation:** 5-fold cross-validation, classification report, confusion matrix

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web interface |
| `POST` | `/predict` | Job match prediction |
| `GET` | `/api/options` | Valid input options |
| `GET` | `/health` | Health check |

### Example API Request

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "skills": "programming",
    "job_type": "technical",
    "experience_level": "mid",
    "accessibility_needs": "wheelchair_accessible",
    "education_level": "bachelors",
    "preferred_work_mode": "remote",
    "location_flexibility": "flexible",
    "language_proficiency": "english",
    "job_category": "software_development"
  }'
```

### Example Response

```json
{
  "match_result": "Good",
  "description": "Excellent match! This job aligns well with your skills, experience, and accessibility needs."
}
```

## 🏗️ Technology Stack

- **Backend:** Flask (Python)
- **ML:** scikit-learn (Random Forest)
- **Data Processing:** pandas, numpy
- **Frontend:** HTML, CSS, JavaScript

## ♿ Inclusivity

This system improves inclusivity by ensuring that accessibility requirements are considered during job matching, making it more effective than traditional job portals. The accessibility needs feature accounts for:

- **Wheelchair Accessibility** — Physical workspace requirements
- **Screen Reader Compatibility** — For visually impaired users
- **Hearing Aid Support** — Audio-accessible environments
- **Visual Impairment Support** — Accommodations for low vision

---

**Built with ❤️ for inclusive hiring**
