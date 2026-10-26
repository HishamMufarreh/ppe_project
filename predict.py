from ultralytics import YOLO

# 1. استدعاء أفضل نموذج تم تدريبه
model = YOLO('runs/detect/ppe_first_run-2/weights/best.pt')

# 2. تجربة النموذج على مجلد صور الاختبار
results = model.predict(
    source='test/images',      # مسار صور الاختبار
    save=True,                # حفظ الصور الناتجة مع المربعات
    conf=0.4,                 # نسبة الثقة الدنيا لعرض التنبؤ
    device='mps'              # استخدام معالج الرسوميات للماك
)

print("اكتمل الفحص! ستجد الصور الناتجة داخل المجلد runs/detect/predict/")