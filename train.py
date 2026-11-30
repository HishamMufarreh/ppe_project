from ultralytics import YOLO

def main():
    # تحميل الأوزان الأولية الخفيفة لنموذج YOLOv8
    model = YOLO('yolov8n.pt')

    # إطلاق التدريب بالاعتماد على معالج M4
    model.train(
        data='data.yaml',         # ملف إعدادات البيانات
        epochs=50,                # عدد الجولات
        imgsz=640,                # مقاس الصور
        batch=16,                 # حجم الدفعة
        device='mps',             # تفعيل مسرع Apple Silicon
        workers=2,                # خطوط معالجة نقل البيانات
        name='ppe_first_run'      # اسم مجلد حفظ النتائج
    )

if __name__ == '__main__':
    main()








