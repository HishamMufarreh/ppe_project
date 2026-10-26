import os

splits = ['train', 'valid', 'test']

for split in splits:
    img_dir = os.path.join(split, 'images')
    lbl_dir = os.path.join(split, 'labels')
    
    if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
        print(f"المجلد {split} ينقصه مجلد images أو labels!")
        continue
        
    images = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if not f.startswith('.')}
    labels = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if not f.startswith('.')}
    
    print(f"[{split.upper()}] عدد الصور: {len(images)} | عدد ملفات الليبل: {len(labels)}")
    
    missing_labels = images - labels
    if missing_labels:
        print(f"  - تنبيه: توجد {len(missing_labels)} صور ليس لها ملف txt مطابق.")
    else:
        print("  - سليم: جميع الصور لها ملفات txt مطابقة.")