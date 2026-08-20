# run_pipeline.py
import torch
import numpy as np
import cv2
import json

# استدعاء المكونات اللي بنيناها في المراحل السابقة
from src.models.vit_extractor import ViTFeatureExtractor
from src.models.temporal_transformer import TemporalTransformerClassifier
from src.models.sam_segmenter import SAMSegmentationEnhancer
from src.threat_viz import ThreatVisualizer
from src.event_engine import AdvancedEventEngine

def run_vision_guard_pipeline():
    print("🚀 Initializing VisionGuard Full Integration Pipeline...\n")
    
    # 1. تهيئة المكونات والنماذج
    # (نستخدم وضع الـ Mock/Wrapper الآمن للتأكد من سلاسة التشغيل المتكامل)
    segmenter = SAMSegmentationEnhancer()
    visualizer = ThreatVisualizer()
    event_engine = AdvancedEventEngine()
    
    # محاكاة إطار فيديو قادم من الكاميرا أو ملف فيديو
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_bbox = [120, 80, 280, 380]
    person_id = 7
    
    print("🔄 Processing frame through VisionGuard AI pipeline...")
    
    # 2. استخراج الـ Segmentation Mask باستخدام SAM
    mask = segmenter.segment_bbox(dummy_frame, dummy_bbox)
    
    # 3. محاكاة تحليل السلوك (Behavior & Weapon Detection)
    behavior = "Fighting"
    weapon_detected = True
    confidence = 96.4
    
    # 4. رسم وتوضيح التهديد على الفريم (Explainable Visualization)
    processed_frame = visualizer.draw_threat_overlay(
        frame=dummy_frame,
        tracking_id=person_id,
        behavior=behavior,
        confidence=confidence,
        weapon_detected=weapon_detected,
        bbox=dummy_bbox,
        mask=mask
    )
    
    # 5. توليد وتسجيل الحدث الذكي (Advanced Event Intelligence)
    event_data = event_engine.process_event(
        person_id=person_id,
        behavior=behavior,
        weapon_detected=weapon_detected,
        confidence=confidence,
        bbox=dummy_bbox,
        segmentation_info="mask_applied"
    )
    
    event_engine.export_events_json("events/pipeline_final_report.json")
    
    print("\n" + "="*50)
    print("✅ VISIONGUARD PIPELINE EXECUTION SUCCESSFUL!")
    print("="*50)
    print(json.dumps(event_data, indent=4))
    print("="*50)

if __name__ == "__main__":
    run_vision_guard_pipeline()