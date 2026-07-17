# 🖐️ Hand Gesture Recognition — التعرف على إيماءات اليد

<p align="center">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/Google%20Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/MediaPipe-00C853?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
</p>

---

## 📌 نظرة عامة | Overview

مشروع ذكاء اصطناعي يعمل على **التعرف على إيماءات اليد** في الوقت الفعلي باستخدام **شبكات عصبية تلافيفية (CNN)**، مع دعم كامل لـ **Google Cloud (Drive + Colab)**.

> An AI project that performs **real-time hand gesture recognition** using **Convolutional Neural Networks (CNN)**, fully integrated with **Google Cloud (Colab + Drive)**.

---

## ✨ المميزات | Features

| الميزة | Feature |
|--------|---------|
| 🧠 شبكة CNN عميقة متعددة الطبقات | Deep multi-layer CNN architecture |
| 📸 التقاط مباشر من الكاميرا عبر المتصفح | Live camera capture via browser (Colab) |
| 🔁 تعزيز البيانات (Augmentation) | Data Augmentation for better generalization |
| 📊 رسم منحنيات الدقة والخسارة | Training accuracy & loss curve visualization |
| 🔄 إعادة المحاولة عند انخفاض الثقة | Auto-retry on low confidence predictions |
| 💾 حفظ النموذج على Google Drive | Model saved to Google Drive |
| 🎯 عرض النتيجة مع نسبة الثقة | Result display with confidence percentage |

---

## 🗂️ هيكل المشروع | Project Structure

```
HandGestureProject/               ← Google Drive Root
│
├── Dataset/
│   ├── train/
│   │   ├── fist/                 ← صور قبضة اليد
│   │   ├── open_palm/            ← صور الكف المفتوح
│   │   └── thumbs_up/            ← صور إبهام لأعلى
│   └── test/
│       ├── fist/
│       ├── open_palm/
│       └── thumbs_up/
│
├── model/
│   └── hand_gesture_model.keras  ← النموذج المدرّب
│
├── train_model.ipynb             ← نوت بوك التدريب
└── test_model.ipynb              ← نوت بوك الاختبار
```

---

## 🧠 معمارية النموذج | Model Architecture

```
Input (128×128×3)
      ↓
Conv2D(32) + ReLU + MaxPool
      ↓
Conv2D(64) + ReLU + MaxPool
      ↓
Conv2D(128) + ReLU + MaxPool
      ↓
Flatten
      ↓
Dense(128) + ReLU
      ↓
Dropout(0.5)
      ↓
Dense(N_classes) + Softmax
      ↓
Output: Gesture Class + Confidence
```

---

## 🚀 طريقة التشغيل | How to Run

### المتطلبات | Requirements
- حساب Google مع Google Drive ✅
- Google Colab (مجاني أو برو) ✅

---

### الخطوة 1 — تجهيز البيانات | Step 1 — Prepare Dataset

1. أنشئ مجلد `HandGestureProject` على **Google Drive**
2. ضع صور التدريب والاختبار في:
   ```
   HandGestureProject/Dataset/train/<class_name>/
   HandGestureProject/Dataset/test/<class_name>/
   ```
3. كل مجلد يمثل فئة (إيماءة) واحدة

---

### الخطوة 2 — تدريب النموذج | Step 2 — Train the Model

1. افتح `train_model.ipynb` على **Google Colab**
2. شغّل خلية ربط Google Drive عند الطلب
3. تأكد من صحة المسارات:
   ```python
   project_path = '/content/drive/MyDrive/HandGestureProject'
   ```
4. شغّل جميع الخلايا — سيتم التدريب لـ **25 epoch** وحفظ النموذج تلقائياً

---

### الخطوة 3 — اختبار النموذج | Step 3 — Test the Model

1. افتح `test_model.ipynb` على **Google Colab**
2. عدّل فئات الإيماءات حسب مشروعك:
   ```python
   gesture_classes = ['fist', 'open_palm', 'thumbs_up']
   ```
3. شغّل الخلايا — ستظهر نافذة كاميرا في المتصفح
4. اضغط **📸 Capture** لالتقاط إيماءتك
5. يعرض النموذج اسم الإيماءة مع نسبة الثقة

---

## ⚙️ المعاملات | Parameters

| المعامل | القيمة | الوصف |
|---------|--------|-------|
| `target_size` | `(128, 128)` | حجم الصورة المدخلة |
| `batch_size` | `32` | حجم الدفعة |
| `epochs` | `25` | عدد دورات التدريب |
| `learning_rate` | `0.0001` | معدل التعلم (Adam) |
| `dropout` | `0.5` | نسبة التسرب لمنع الإفراط |
| `confidence_threshold` | `0.80` | حد الثقة للقبول |
| `n_samples` | `15` | عدد التنبؤات للمتوسط |

---

## 📦 المكتبات المطلوبة | Dependencies

```txt
tensorflow>=2.10
opencv-python
numpy
matplotlib
mediapipe
```

> ملاحظة: كل هذه المكتبات متوفرة مسبقاً على Google Colab أو يتم تثبيتها تلقائياً عبر `!pip install mediapipe`

---

## 📊 آلية التنبؤ | Prediction Pipeline

```
📷 Camera Capture
       ↓
🔆 Image Enhancement (alpha=1.5, beta=40)
       ↓
🎨 BGR → RGB Conversion
       ↓
📐 Resize to 128×128
       ↓
🔢 Normalize (÷255)
       ↓
🔁 Predict 15 Times → Average
       ↓
✅ Check Confidence ≥ 80%
       ↓
🖐️ Display Gesture Name + Bar
```

---

## 📈 نتائج التدريب | Training Results

تُعرض منحنيات **الدقة والخسارة** تلقائياً بعد التدريب:

- 📈 `Training Accuracy` vs `Validation Accuracy`  
- 📉 `Training Loss` vs `Validation Loss`

---

## ☁️ الربط مع Google Cloud | Google Cloud Integration

المشروع يعمل بالكامل على **Google Colab + Google Drive**:

- يتم **تحميل** بيانات التدريب مباشرة من Drive
- يتم **حفظ** النموذج المدرّب على Drive تلقائياً
- **كاميرا المتصفح** تُستخدم عبر JavaScript لالتقاط الصور في Colab
- لا حاجة لأي بيئة محلية!

---

## 🔧 تخصيص الفئات | Customizing Classes

لإضافة إيماءات جديدة:

1. أضف مجلدات جديدة في `Dataset/train/` و `Dataset/test/`
2. عدّل القائمة في `test_model.ipynb`:
   ```python
   gesture_classes = ['fist', 'open_palm', 'thumbs_up', 'peace', 'ok']
   ```
3. أعد تدريب النموذج

---

## 👨‍💻 المطور | Developer

> تم تطوير هذا المشروع كجزء من دراسة الذكاء الاصطناعي وتعلم الآلة.

---

## 📄 الرخصة | License

هذا المشروع متاح للاستخدام الأكاديمي والتعليمي.  
This project is available for academic and educational use.
