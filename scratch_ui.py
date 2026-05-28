import re
import os

app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')

with open(app_path, 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Update title & Emojis
code = code.replace("page_icon='🌿'", "page_icon='leaf'")
emojis = ['🌿', '🌙', '🚬', '🍺', '✅', '🟡', '🟠', '🟢']
for em in emojis:
    code = code.replace(em, '')

# Drop spaces after emoji stripping
code = code.replace("  Sleep", " Sleep").replace("  Smoking", " Smoking").replace("  Alcohol", " Alcohol").replace("  Best", "Best").replace("  Good", "Good").replace("  Possible", "Possible").replace("  Partial", "Partial")

# 2. Update AI/Cyber words to Clinical words
code = code.replace("'AyurPredict — AI Herb Recommender'", "'AyurPredict — Clinical Recommender'")
code = code.replace("Explain (XAI)", "Clinical Insights")
code = code.replace("Model Insights", "Methodology")
code = code.replace("Ancient wisdom · Modern AI", "Evidence-based Clinical Framework")
code = code.replace("explainable AI", "diagnostic framework")
code = code.replace("Explain this prediction in detail", "View Clinical Breakdown")
code = code.replace("Why did the model recommend these herbs?", "Diagnostic Breakdown")
code = code.replace("SHAP (SHapley Additive exPlanations) breaks down exactly", "Our underlying clinical engine breaks down exactly")
code = code.replace("Algorithmic Diagnostics", "Clinical Methodology")
code = code.replace("Bridging Ancient Ayurveda with Explainable AI", "Bridging Ancient Ayurveda with Modern Clinical Practice")
code = code.replace("AyurPredict AI Implementation Framework", "AyurPredict Clinical Implementation Framework")

# Stat pill exact replacement
code = code.replace("<div class='stat-pill-num'>XAI</div><div class='muted-label'>Explainable</div>", "<div class='stat-pill-num'>100%</div><div class='muted-label'>Transparent</div>")

# 3. Replace CSS Block
css_old = r'''    <style>
    @import url\('https://fonts.googleapis.com/css2\?family=Cormorant\+Garamond:wght@400;600;700&family=DM\+Sans:wght@400;500;700&display=swap'\);
    html, body, \[class\*="css"\] \{ font-family: 'DM Sans', sans-serif !important; background-color: #0a1a0f !important; color: #d9e2dc; \}
    h1, h2, h3, h4, h5, h6 \{ font-family: 'Cormorant Garamond', serif !important; color: rgba\(255, 255, 255, 0.85\) !important; \}
    \.stApp \{ background: radial-gradient\(circle at top left, rgba\(45, 158, 95, 0.05\) 0%, transparent 40%\), radial-gradient\(circle at bottom right, rgba\(45, 158, 95, 0.05\) 0%, transparent 40%\) !important; \}
    \.glass-card \{ background: rgba\(255, 255, 255, 0.03\); border: 1px solid rgba\(255, 255, 255, 0.06\); backdrop-filter: blur\(20px\); -webkit-backdrop-filter: blur\(20px\); border-radius: 16px; padding: 24px; margin-bottom: 24px; box-shadow: 0 4px 30px rgba\(0, 0, 0, 0.1\); \}
    \.result-card \{ background: rgba\(45, 158, 95, 0.05\); border: 1px solid rgba\(45, 158, 95, 0.2\); backdrop-filter: blur\(20px\); border-radius: 16px; padding: 32px; margin-bottom: 24px; text-align: center; \}
    \.muted-label \{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: rgba\(255, 255, 255, 0.4\); font-weight: 600; margin-bottom: 8px; display: block; \}
    \.stat-pill \{ background: rgba\(255, 255, 255, 0.03\); border: 1px solid rgba\(255, 255, 255, 0.08\); border-radius: 12px; padding: 16px; text-align: center; \}
    \.stat-pill-num \{ font-family: 'Cormorant Garamond', serif; font-size: 2rem; font-weight: 700; color: #4caf7d; line-height: 1; margin-bottom: 4px; \}
    \.stButton>button\[kind="primary"\] \{ background: linear-gradient\(135deg, #2d9e5f 0%, #1c6d41 100%\) !important; color: white !important; border: none !important; border-radius: 10px !important; font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important; padding: 12px 24px !important; box-shadow: 0 4px 15px rgba\(45, 158, 95, 0.3\) !important; transition: all 0.3s ease !important; \}
    \.stButton>button\[kind="primary"\]:hover \{ opacity: 0.9; transform: translateY\(-1px\); \}
    hr \{ border-color: rgba\(255, 255, 255, 0.08\) !important; \}
    \[data-testid="stSidebar"\] \{ background-color: rgba\(8, 20, 12, 0.95\) !important; border-right: 1px solid rgba\(255,255,255,0.05\); \}
    \.streamlit-expanderHeader \{ background-color: rgba\(255, 255, 255, 0.02\) !important; border-radius: 8px !important; color: rgba\(255,255,255,0.85\) !important; \}
    </style>'''

css_new = '''    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=DM+Sans:wght@400;500;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif !important; background-color: #f4fdf8 !important; color: #1f3629 !important; }
    h1, h2, h3, h4, h5, h6 { font-family: 'Cormorant Garamond', serif !important; color: #164228 !important; }
    .stApp { background: linear-gradient(135deg, #f4fdf8 0%, #e0f2e5 50%, #d1ecd9 100%) !important; }
    .glass-card { background: rgba(255, 255, 255, 0.65); border: 1px solid rgba(255, 255, 255, 0.9); backdrop-filter: blur(25px); -webkit-backdrop-filter: blur(25px); border-radius: 16px; padding: 24px; margin-bottom: 24px; box-shadow: 0 8px 32px rgba(31, 54, 41, 0.05); }
    .result-card { background: rgba(255, 255, 255, 0.85); border: 1px solid rgba(45, 158, 95, 0.3); backdrop-filter: blur(20px); border-radius: 16px; padding: 32px; margin-bottom: 24px; text-align: center; box-shadow: 0 10px 40px rgba(45, 158, 95, 0.1); }
    .muted-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: rgba(31, 54, 41, 0.6); font-weight: 600; margin-bottom: 8px; display: block; }
    .stat-pill { background: rgba(255, 255, 255, 0.8); border: 1px solid rgba(255, 255, 255, 1); border-radius: 12px; padding: 16px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.03); }
    .stat-pill-num { font-family: 'Cormorant Garamond', serif; font-size: 2rem; font-weight: 700; color: #2d9e5f; line-height: 1; margin-bottom: 4px; }
    .stButton>button[kind="primary"] { background: linear-gradient(135deg, #38c878 0%, #2d9e5f 100%) !important; color: white !important; border: none !important; border-radius: 10px !important; font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important; padding: 12px 24px !important; box-shadow: 0 4px 15px rgba(45, 158, 95, 0.2) !important; transition: all 0.3s ease !important; }
    .stButton>button[kind="primary"]:hover { opacity: 0.9; transform: translateY(-1px); box-shadow: 0 6px 20px rgba(45, 158, 95, 0.3) !important; }
    .stButton>button[kind="secondary"] { background: rgba(255,255,255,0.8) !important; color: #1f3629 !important; border: 1px solid rgba(45, 158, 95, 0.2) !important; border-radius: 10px !important; font-weight: 500 !important; }
    hr { border-color: rgba(45, 158, 95, 0.15) !important; }
    [data-testid="stSidebar"] { background-color: rgba(244, 253, 248, 0.9) !important; border-right: 1px solid rgba(45, 158, 95, 0.1); backdrop-filter: blur(20px); }
    .streamlit-expanderHeader { background-color: rgba(255, 255, 255, 0.7) !important; border-radius: 8px !important; color: #164228 !important; border: 1px solid rgba(255,255,255,0.9); }
    </style>'''

code = re.sub(css_old, css_new, code)

# Fix inline colors for light theme
code = code.replace("color: rgba(255,255,255,0.85);", "color: #164228;")
code = code.replace("color: rgba(255,255,255,0.6);", "color: rgba(31, 54, 41, 0.8);")
code = code.replace("color: rgba(255,255,255,0.7);", "color: #1f3629;")
code = code.replace("color: rgba(255,255,255,0.8);", "color: #1f3629;")
code = code.replace("color: rgba(255,255,255,0.3);", "color: rgba(31, 54, 41, 0.5);")
code = code.replace("color:rgba(255,255,255,0.85)", "color:#164228")
code = code.replace("color:rgba(255,255,255,0.8)", "color:#164228")
code = code.replace("color:rgba(255,255,255,0.5)", "color:rgba(31, 54, 41, 0.6)")
code = code.replace("color:rgba(255,255,255,0.4)", "color:rgba(31, 54, 41, 0.5)")
code = code.replace("border-bottom:1px solid rgba(255,255,255,0.05)", "border-bottom:1px solid rgba(45, 158, 95, 0.1)")
code = code.replace("background:rgba(255,255,255,0.05)", "background:rgba(45, 158, 95, 0.1)")

# PLOTLY dark layout remove
code = code.replace("font_color='rgba(255,255,255,0.8)'", "font_color='#164228'")
code = code.replace("plt.style.use(\"dark_background\")", "plt.style.use(\"default\")")
code = code.replace("facecolor='#0a1a0f'", "facecolor='none'")

# Remove particle decorations and replace background SVGs colors to be very light
bg_old = r'''    <svg class="bg-leaf leaf-tl" width="300" height="300" viewBox="0 0 100 100" fill="#2d9e5f" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>
    <svg class="bg-leaf leaf-br" width="300" height="300" viewBox="0 0 100 100" fill="#2d9e5f" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>'''
bg_new = r'''    <svg class="bg-leaf leaf-tl" width="300" height="300" viewBox="0 0 100 100" fill="#aee2c2" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>
    <svg class="bg-leaf leaf-br" width="300" height="300" viewBox="0 0 100 100" fill="#aee2c2" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>'''
code = code.replace(bg_old, bg_new)

# Force replace dark background styles from plotting code:
# shap.plots.waterfall(..., show=False) - SHAP automatically uses matplotlib default style
# we already changed plt.style.use

with open(app_path, 'w', encoding='utf-8') as f:
    f.write(code)

print("UI successfully brightened and text modernized.")
