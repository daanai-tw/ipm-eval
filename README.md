# IPM 影像偵測評測工具（IPM Image-Detection Evaluation Tool）

由大安創新科技有限公司（Da-An Innovation Technology Co., Ltd.）公開。

以**人工確認的 Ground Truth（GT）**評估有害生物影像偵測模型，並**同時列出誤報（FP）與漏報（FN）**。沒有 GT 的影像不計入任何指標。

## 使用方式
```
python evaluate.py --gt examples/gt.jsonl --pred examples/pred.jsonl --iou 0.5 --score 0.25 --errors errors.jsonl
```
輸入為 JSON Lines，每行一張影像：`{"image": "a.jpg", "boxes": [{"cls": "rodent", "xyxy": [x1, y1, x2, y2], "score": 0.9}]}`。

## 原則
- 指標只對有人工 GT 的資料計算。
- 精確率與召回率一起報告，並附每張影像的誤報與漏報清單，方便人工複核。
- 本工具不含任何模型權重、場域影像或訓練流程。

---

Evaluates pest image-detection models against human-verified Ground Truth and always reports false positives and false negatives together. Images without GT are excluded from all metrics. No model weights, site imagery or training pipeline are included.

License: MIT

## 聲明 Notice
本授權僅及於本儲存庫所含之評測程式碼，不授予大安創新科技有限公司或其專利權人任何專利、專利申請案、商標、營業秘密或其他技術之權利。範例中的門檻值為業界通用預設，非本公司產品設定。
The MIT license applies only to the evaluation code in this repository. No rights are granted under any patents, patent applications, trademarks or trade secrets of Da-An Innovation Technology Co., Ltd. or its patent holders. Thresholds shown are common defaults, not product settings.
