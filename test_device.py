import torch

print(f"إصدار PyTorch: {torch.__version__}")
if torch.backends.mps.is_available():
    print("جاهز: معالج الرسوميات Apple Silicon MPS مدعوم وسيعمل في التدريب.")
else:
    print("تنبيه: MPS غير متوفر، سيتم استخدام المعالج المركزي CPU.")