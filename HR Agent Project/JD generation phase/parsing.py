import re
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from collections import Counter

 
import pdfplumber
from docx import Document
 
# sklearn ships a solid English stopword list — reuse it instead of
# hand-rolling one. (pip install scikit-learn if not already installed)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
 
# -----------------------------
# Common multi-word skills/phrases worth preserving as a single token
# instead of being shredded into separate words by the tokenizer.
# Extend this list freely — it's just a "protect these phrases" list,
# not a hard requirement list.
# -----------------------------
KNOWN_PHRASES = ["Python",
    "Machine Learning",
    "Deep Learning",
    "Computer Vision",
    "Natural Language Processing (NLP)",
    "PyTorch",
    "TensorFlow",
    "OpenCV",
    "Scikit-learn",
    "CNN",
    "RNN",
    "LSTM",
    "Transformers",
    "Hugging Face",
    "Image Processing",
    "Data Preprocessing",
    "Model Training and Evaluation",
    "NumPy",
    "Pandas",
    "Git"  ]
 
# Generic/noise words that survive stopword removal but carry no signal
# for ATS matching (filler verbs, vague nouns common in every JD).
EXTRA_NOISE_WORDS = {
    "ability", "strong", "experience", "years", "year", "work", "working",
    "team", "teams", "role", "responsibilities", "responsible", "skills",
    "skill", "knowledge", "good", "excellent", "including", "etc", "using",
    "use", "used", "preferred", "required", "requirements", "plus",
    "candidate", "candidates", "company", "join", "looking", "opportunity",
    "environment", "various", "related", "ensure", "ensuring", "maintain",
    "maintaining", "support", "supporting", "help", "helping", "new",
    "across", "within", "via", "etc", "also", "must", "ideal", "day", "we",
}
 
 
def _protect_phrases(text):
    """
    Replace known multi-word phrases with underscore-joined tokens
    (e.g. "machine learning" -> "machine_learning") BEFORE word-level
    tokenization, so they survive as one keyword instead of being split
    into "machine" and "learning" separately.
    """
    protected = text
    for phrase in KNOWN_PHRASES:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        replacement = phrase.replace(" ", "_")
        protected = re.sub(pattern, replacement, protected, flags=re.IGNORECASE)
    return protected
 
 
def _unprotect(token):
    """Turn 'machine_learning' back into 'machine learning' for display."""
    return token.replace("_", " ")
 
 
def extract_pdf_text(file_path):
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
                text += "\n"
    except Exception as e:
        messagebox.showerror("Error", f"Could not read PDF: {e}")
    return text.lower()
 
 
def extract_docx_text(file_path):
    text = ""
    try:
        doc = Document(file_path)
        for para in doc.paragraphs:
            text += para.text + " "
        # Tables are common in resumes (skills tables, project tables) —
        # don't skip them.
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
    except Exception as e:
        messagebox.showerror("Error", f"Could not read DOCX: {e}")
    return text.lower()
 
 
def extract_resume_text(file_path):
    if file_path.lower().endswith(".pdf"):
        return extract_pdf_text(file_path)
    elif file_path.lower().endswith(".docx"):
        return extract_docx_text(file_path)
    else:
        messagebox.showwarning("Warning", "Unsupported file type. Use PDF or DOCX.")
        return ""
 
 
def extract_keywords(text, top_n=40):
    """
    Extract candidate skill/keyword tokens from JD text.
    - Protects known multi-word phrases first.
    - Strips stopwords AND generic noise words.
    - Drops very short / purely numeric tokens.
    """
    protected_text = _protect_phrases(text.lower())
 
    # Allow underscores now (protected phrases), still word-only otherwise.
    words = re.findall(r'\b[a-zA-Z][a-zA-Z+_/.#-]{1,}\b', protected_text)
 
    keywords = [
        w for w in words
        if w not in ENGLISH_STOP_WORDS
        and w not in EXTRA_NOISE_WORDS
        and len(w) > 2
        and not w.isdigit()
    ]
 
    freq = Counter(keywords)
    top_keywords = [word for word, _ in freq.most_common(top_n)]
    return top_keywords
 
 
def keyword_in_resume(keyword, resume_text):
    """
    Whole-word / whole-phrase match instead of naive substring `in`.
    Prevents false positives like 'java' matching inside 'javascript'
    or 'css' matching inside some unrelated longer token.
    """
    if "_" in keyword:
        # Multi-word phrase: match with a flexible separator (space or _)
        phrase = keyword.replace("_", " ")
        pattern = r'\b' + re.escape(phrase) + r'\b'
        resume_for_match = resume_text.replace("_", " ")
        return re.search(pattern, resume_for_match) is not None
    else:
        pattern = r'\b' + re.escape(keyword) + r'\b'
        return re.search(pattern, resume_text) is not None
 
 
# -----------------------------
# ATS Score Calculation
# -----------------------------
def calculate_ats():
    if not resume_path.get():
        messagebox.showwarning("Warning", "Upload Resume First")
        return
 
    jd_text = jd_box.get("1.0", tk.END)
    if not jd_text.strip():
        messagebox.showwarning("Warning", "Enter Job Description")
        return
 
    resume_text = extract_resume_text(resume_path.get())
    if not resume_text.strip():
        messagebox.showwarning("Warning", "Could not extract any text from resume.")
        return
 
    jd_keywords = extract_keywords(jd_text)
    if not jd_keywords:
        messagebox.showwarning("Warning", "No usable keywords found in Job Description.")
        return
 
    matched = []
    missing = []
    for keyword in jd_keywords:
        if keyword_in_resume(keyword, resume_text):
            matched.append(_unprotect(keyword))
        else:
            missing.append(_unprotect(keyword))
 
    score = round((len(matched) / len(jd_keywords)) * 100, 2)
 
    result_box.delete("1.0", tk.END)
    result_box.insert(tk.END, f"ATS SCORE: {score}%\n\n")
    result_box.insert(tk.END, f"Matched Keywords ({len(matched)}):\n")
    result_box.insert(tk.END, ", ".join(matched) if matched else "(none)")
    result_box.insert(tk.END, "\n\n----------------------------------\n\n")
    result_box.insert(tk.END, f"Missing Keywords ({len(missing)}):\n")
    result_box.insert(tk.END, ", ".join(missing) if missing else "(none)")
 
 
# Browse Resume
def browse_resume():
    file_path = filedialog.askopenfilename(
        filetypes=[("Resume Files", "*.pdf *.docx")]
    )
    if file_path:
        resume_path.set(file_path)
 
 
# -----------------------------
# GUI
# -----------------------------
root = tk.Tk()
root.title("ATS Resume Scorer")
root.geometry("900x700")
 
resume_path = tk.StringVar()
 
title = tk.Label(
    root,
    text="ATS Resume Score Checker",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)
 
frame = tk.Frame(root)
frame.pack(pady=10)
 
tk.Button(
    frame,
    text="Upload Resume",
    command=browse_resume,
    bg="white",
    fg="blue",
    width=20
).pack(side=tk.LEFT, padx=10)
 
tk.Entry(
    frame,
    textvariable=resume_path,
    width=60
).pack(side=tk.LEFT)
 
tk.Label(
    root,
    text="Paste Job Description",
    font=("Arial", 12, "bold")
).pack()
 
jd_box = scrolledtext.ScrolledText(
    root,
    width=100,
    height=15
)
jd_box.pack(pady=10)
 
tk.Button(
    root,
    text="Calculate ATS Score",
    command=calculate_ats,
    bg="white",
    fg="black",
    font=("Arial", 12, "bold")
).pack(pady=10)
 
tk.Label(
    root,
    text="Result",
    font=("Arial", 12, "bold")
).pack()
 
result_box = scrolledtext.ScrolledText(
    root,
    width=100,
    height=15
)
result_box.pack(pady=10)
 
root.mainloop()