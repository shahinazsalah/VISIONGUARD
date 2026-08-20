import streamlit as st
import json
from pathlib import Path

# إعداد الصفحة
st.set_page_config(
    page_title="VISIONGUARD - Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ VISIONGUARD: AI Security & Surveillance System")
st.markdown("---")

# مسار ملف الـ JSON
ROOT_DIR = Path(__file__).resolve().parent
JSON_PATH = ROOT_DIR / "events" / "event_history" / "parsed_events.json"

@st.cache_data
def load_events():
    if JSON_PATH.exists():
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

data = load_events()

if not data:
    st.warning("⚠️ لا توجد بيانات مسجلة حتى الآن. برجاء تشغيل الـ Pipeline أولاً!")
else:
    # 1. قسم الإحصائيات العامة (Summary Metrics)
    summary = data.get("summary", {})
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="🎬 Total Frames Processed", value=summary.get("total_frames", 0))
    with col2:
        st.metric(label="👥 Unique Persons Tracked", value=summary.get("total_unique_persons", 0))
    with col3:
        st.metric(label="⚡ FPS", value=summary.get("fps", 0))

    st.markdown("---")
    st.subheader("🚨 Security Alerts & Event Telemetry")

    # 2. عرض تفاصيل الأشخاص والأحداث
    tracked_persons = data.get("tracked_persons", {})
    
    for p_key, p_info in tracked_persons.items():
        # لو فيه سلاح، نعمل كارت تحذيري أحمر
        if p_info.get("weapon_detected"):
            st.error(f"⚠️ **تحذير أمني خطير!** تم كشف سلاح مع ({p_key}) | السلوك: **{p_info.get('detected_behavior')}** (ثقة: {p_info.get('behavior_confidence')})")
        else:
            st.info(f"ℹ️ نشاط طبيعي لـ ({p_key}) | السلوك: {p_info.get('detected_behavior')}")

        # تفاصيل إضافية في Columns
        c1, c2, c3, c4 = st.columns(4)
        c1.text(time_str := f"التوقيت: {p_info.get('start_time_sec')}s - {p_info.get('end_time_sec')}s")
        c2.text(f"المدة: {p_info.get('duration_sec')} ثانية")
        c3.text(f"عدد الإطارات: {p_info.get('total_frames')}")
        c4.text(f"الحالة: {'مسلح 🚨' if p_info.get('weapon_detected') else 'آمن ✅'}")
        
        st.markdown("---")

    # 3. عرض الفيديو المعالج (لو موجود)
    output_video_path = ROOT_DIR / "data" / "outputs" / "annotated_pipeline_out.mp4"
    if output_video_path.exists():
        st.subheader("📹 Recorded Surveillance Output Video")
        st.video(str(output_video_path))