# Rule-Grounded-MLLM-Anomaly
### 規則引導之零樣本多模態工業異常推理框架 (A Zero-Shot Multimodal Industrial Anomaly Reasoning Framework with Orthogonal Atomic Rule Grounding)

[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/VLM-Qwen2--VL--7B--Instruct%20(4--bit%20NF4)-orange.svg)](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
[![Hardware](https://img.shields.io/badge/Hardware-Google%20Colab%20T4%20GPU%20(16GB%20VRAM)-success.svg)](https://colab.research.google.com/)
[![Quantization](https://img.shields.io/badge/Quantization-BitsAndBytes%204--bit%20NF4%20%2B%20FP16-blueviolet.svg)](https://github.com/bitsandbytes-foundation/bitsandbytes)
[![Benchmark](https://img.shields.io/badge/Dataset-MVTec--AD%20(15%20Real%20Test%20Samples)-red.svg)](https://www.mvtec.com/company/research/datasets/mvtec-ad)
[![Rule Compliance](https://img.shields.io/badge/Rule%20Compliance-82.2%25-brightgreen.svg)](configs/atomic_rules.yaml)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](LICENSE)

---

## Abstract

General-purpose vision-language models are attractive for zero-shot industrial inspection, but under generic prompts they often accept defective parts as normal. We propose Rule-Grounded Audit, which injects orthogonal atomic "normality rules" for each object category into the prompt and enforces a two-phase protocol: rule-by-rule reasoning followed by a schema-constrained JSON verdict with a per-rule audit trail. On 15 MVTec-AD test images (9 anomalous, 6 normal) with 4-bit Qwen2-VL-7B-Instruct on a T4 GPU, recall rises from 44.44% to 100% and rule compliance reaches 82.22%. However, the model labels all 15 images anomalous: precision falls to 60%, equal to the anomaly prevalence, so the gain does not yet show discrimination. We attribute this all-positive bias to the absence of a reference image and propose golden-sample comparison as future work.

---

## 1. 研究動機與問題定義 (Motivation & Problem Formulation)

### 1.1 研究動機
在工業自動化視覺質檢（Industrial Visual Inspection）領域，傳統深度學習依賴海量瑕疵樣本進行監督訓練，然而新產品冷啟動或小批量訂製場景中瑕疵極度稀缺。通用多模態大模型（MLLM / VLM）雖具備零樣本（Zero-Shot）泛化潛力，但直接落地產線時面臨兩項挑戰：

1. **瑕疵漏檢（False Negatives / 假陰性）**：通用提示詞缺乏專業準則，模型常將內部斷線、金屬變色或微小崩裂視為正常現象。在本研究的基準測試中，標準零樣本的瑕疵召回率僅 **44.44%**（9 個瑕疵樣本漏檢 5 個），金屬螺帽類別召回率為 **0.0%**。對「零漏檢（Zero Escape）」要求嚴格的精密製造而言，漏檢瑕疵品流向客戶的代價遠高於誤判。
2. **黑箱決策與不可審計性**：模型僅輸出模糊的二元標籤，無法指出違反哪一條規範或瑕疵位於何處，品質工程師無從追溯判定依據。

### 1.2 問題定義
給定待測影像 $`I`$ 與物件類別 $`c`$，在**不使用任何瑕疵訓練樣本**的零樣本設定下，輸出二元判定 $`y \in \{\text{NORMAL}, \text{ANOMALY}\}`$ 以及可追溯的逐條規則審計紀錄。本研究探討：**將領域知識顯式編碼為原子化的「正常規則」並注入提示詞，能否在不微調模型的前提下降低漏檢，並讓判定理由可被稽核？**

---

## 2. 系統架構與核心方法 (Methodology)

![System Architecture](assets/architecture.png)

### 2.1 處理流程
1. **Input & Modality Ingestion**：輸入待檢測工業影像（MVTec-AD 真實測試集）與類別名稱，完全零樣本，不需瑕疵訓練樣本。
2. **Orthogonal Atomic Rules Base**（[`configs/atomic_rules.yaml`](configs/atomic_rules.yaml)）：預先定義各物件類別在幾何輪廓、表面光潔度、內部組裝與異物清潔等正交維度的客觀正常準則。
3. **Dual Prompting Engine**（[`src/prompts/rule_prompt_builder.py`](src/prompts/rule_prompt_builder.py)）：支援 Standard Zero-Shot（基準線）與 Rule-Grounded Audit Prompt（注入原子規則清單與二階段強制協定）。
4. **Dual Execution Engine**（[`src/models/qwen_vl_runner.py`](src/models/qwen_vl_runner.py)）：支援 Colab T4 GPU 4-bit NF4 量化真實推論（顯存占用約 5.5GB）及本機離線 `--mock` 模擬測試。
5. **Robust Parser & Compliance Verifier**（[`src/parser/audit_parser.py`](src/parser/audit_parser.py)）：以正則修復輸出語法缺陷，並計算「規則遵循率（Rule Compliance Rate）」。
6. **Explainable Industrial Verdict**：產出可追溯的結構化稽核報告。

### 2.2 正交原子規則庫設計
針對 MVTec-AD 工業物件（bottle, cable, capsule, screw, metal_nut）解構出互不重疊的客觀判定條件（如瓶身對稱性、表面刮傷、電纜線芯斷股、螺帽內螺紋牙型等）。每條規則只描述一個檢查維度的「正常」狀態，使模型的判斷可以逐條對應、逐條稽核。

### 2.3 兩階段認知審計協定
- **Phase 1：`<thought>` 審計鏈**：逐條核對規則，進行特徵對照與 PASS / FAIL 推演；
- **Phase 2：嚴格結構化 JSON 輸出**：輸出各規則審計明細、瑕疵區域與總結。
- **聚合規則**：任一規則為 FAIL，總體判定一票否決為 `ANOMALY`。

### 2.4 算力適配
整合 `transformers` + `BitsAndBytesConfig`（NF4, FP16 compute），將 `Qwen/Qwen2-VL-7B-Instruct` 的顯存占用壓縮至約 5.5GB，可在免費 Colab T4 上執行。

---

## 3. 實驗設計與量化分析 (Experimental Evaluation & Analysis)

### 3.1 實驗設定
- **模型**：`Qwen/Qwen2-VL-7B-Instruct`（4-bit NF4 量化）
- **硬體**：Google Colab Tesla T4 GPU（16GB VRAM）
- **資料**：MVTec-AD 真實測試影像 15 張（bottle / cable / metal_nut 各 5 張；共 6 張良品、9 張瑕疵品），單張輸入、**不提供參考良品圖（Reference-free）**
- **對照組**：Standard Zero-Shot（無規則之通用提示詞）
- **原始輸出**：[`experiments/eval_results.json`](experiments/eval_results.json)、[`experiments/sample_audit_trails.json`](experiments/sample_audit_trails.json)

### 3.2 總體指標

![Metrics Comparison](assets/metrics_comparison.png)

| 評估維度 (Evaluation Metric) | Standard Zero-Shot (Baseline) | Rule-Grounded Audit (Ours) | 差異 (Delta) | 解讀 |
| :--- | :---: | :---: | :---: | :--- |
| **準確率 (Accuracy)** | 66.67% | **60.00%** | -6.67% | 受全陽性偏移影響 |
| **精確率 (Precision)** | 100.00% | **60.00%** | -40.00% | 等於測試集異常比例（9/15），見 3.3 |
| **召回率 (Recall)** | 44.44% | **100.00%** | **+55.56%** | 9/9 瑕疵品皆判為異常 |
| **F1-Score** | 61.54% | **75.00%** | +13.46% | 與「全部判異常」的常數分類器相同 |
| **規則遵循率 (Rule Compliance)** | N/A | **82.22%** | —— | 大部分原子規則有被逐條執行 |
| **JSON 格式有效率 (Schema Validity)**| 100.00% | **100.00%** | —— | 結構化輸出皆可解析 |
| **平均推論延遲 (Latency)** | 10.55s | 22.88s | +12.33s | 雙階段推理之計算成本 |

**混淆矩陣**（TP / FP / TN / FN）：Standard Zero-Shot 為 4 / 0 / 6 / 5；Rule-Grounded Audit 為 9 / 6 / 0 / 0。

### 3.3 All-Positive Bias（全陽性偏移）
**在 15 張無參考圖（Reference-free）的測試中，Rule-Grounded Audit 產生了 All-Positive Bias——將 15 張影像全部判為異常，導致 Recall 為 100%，但 Precision 降至 60%。** 這項結果必須如實解讀：

1. **Recall 的提升不代表具備鑑別能力**：Specificity（良品正確放行率）為 0%，6 張良品無一被正確放行。60% 的 Precision 恰好等於測試集的異常比例（9/15），75% 的 F1 也與「一律判為異常」的常數分類器完全相同。因此在這組資料上，相對基準線的 Recall / F1 增益，**尚不能**作為模型能區分良品與瑕疵品的證據。
2. **偏移在各類別一致出現**：bottle、cable、metal_nut 三類的結果皆為 TP = 3、FP = 2、TN = 0，顯示這是方法層面的系統性偏移，而非單一類別的特例。
3. **可能成因**：
   - **缺乏視覺參考錨點**：單圖輸入時，模型不知道「正常產線工件的公差與紋理」長什麼樣子，容易把正常的光影反射、鑄造紋理或背景反光解讀為刮傷或凹陷。
   - **提示詞框架與一票否決的累積效應**：規則清單要求模型逐條「找問題」，再以任一 FAIL 即判異常的方式聚合。若每條規則的誤判機率為 $`p`$，$`k`$ 條規則下良品被誤判的機率為 $`1-(1-p)^k`$，會隨規則數量快速累積。
4. **工程意涵**：在產線上，漏檢的代價通常遠高於誤判（誤判只需送人工複檢），因此高 Recall 仍有實務價值；但一個把所有工件都送複檢的系統並沒有降低人工負擔，必須先解決全陽性偏移，方法才算可用。

### 3.4 類別細部表現 (Category Breakdown)

| 工業類別 (Category) | 樣本數 (Normal / Anomaly) | Standard Zero-Shot F1 | Rule-Grounded Audit F1 | 規則遵循率 (Compliance) | 觀察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bottle (玻璃瓶)** | 2 / 3 | 100.00% | **75.00%** | 86.67% | 瑕疵全數檢出，2 張良品皆被誤判 |
| **Cable (工業電纜)** | 2 / 3 | 50.00% | **75.00%** | 60.00% | 基準線漏檢 2 個瑕疵；規則審計全數檢出，但良品皆被誤判 |
| **Metal Nut (金屬螺帽)** | 2 / 3 | 0.00% | **75.00%** | 100.00% | 基準線瑕疵全數漏檢；規則審計全數檢出，但良品皆被誤判 |

### 3.5 質性分析：Audit Trail 實例
以下實例直接擷取自 Google Colab T4 GPU 跑出之真實日誌 [`experiments/sample_audit_trails.json`](experiments/sample_audit_trails.json)：

#### 案例 1：電纜線芯缺失 (Sample: `cableanom002`, Defect: `missing_wire`)
> **對比關鍵**：標準零樣本產生了嚴重的**假陰性（False Negative / 漏檢）**，以為線纜完好無損；規則引導則判定為異常。

##### ❌ Standard Zero-Shot（標準零樣本 — 嚴重漏檢）
```json
{
  "category": "cable",
  "overall_status": "NORMAL",
  "confidence_score": 1.0,
  "thought_trace": "The image shows a cross-section of a cable with three insulated wires. The insulation appears to be intact, and the wires inside are properly insulated. There are no visible signs of damage, such as cuts, burns, or fraying. The wires are neatly arranged, and there is no indication of any internal defects or anomalies. Therefore, the cable appears to be in good condition.",
  "conclusion_summary": "The cable is in good condition with no visible defects."
}
```

##### ✅ Rule-Grounded Audit（規則引導審計 — 成功攔截瑕疵）
```json
{
  "category": "cable",
  "overall_status": "ANOMALY",
  "confidence_score": 0.9,
  "rule_compliance_rate": 100.0,
  "rule_audit_trail": [
    {
      "rule_id": "CAB-INS-01",
      "check_dimension": "外層絕緣層完整性",
      "status": "FAIL",
      "finding": "絕緣層表面有異物附著，可能為化學附著物或灼燒痕跡",
      "anomaly_region": "絕緣層表面",
      "severity": "Low"
    },
    {
      "rule_id": "CAB-STR-02",
      "check_dimension": "線材幾何形態與對齊",
      "status": "FAIL",
      "finding": "線芯內部有斷股凸起，可能導致電流分配不均",
      "anomaly_region": "線芯內部",
      "severity": "Medium"
    },
    {
      "rule_id": "CAB-CON-03",
      "check_dimension": "表面清潔度與雜質",
      "status": "PASS",
      "finding": "絕緣皮表面均勻，無明顯油漬或膠帶殘膠",
      "anomaly_region": "None",
      "severity": "None"
    }
  ],
  "conclusion_summary": "在本次工業線纜品質審核中，發現線芯內部有斷股凸起且絕緣層表面有異物附著，違反了外層絕緣層完整性與線材幾何形態與對齊規範，最終評級為異常。"
}
```

---

#### 案例 2：玻璃瓶小裂紋 (Sample: `bottleanom003`, Defect: `broken_small`)

```json
{
  "category": "bottle",
  "overall_status": "ANOMALY",
  "confidence_score": 0.9,
  "rule_compliance_rate": 100.0,
  "rule_audit_trail": [
    {
      "rule_id": "BOT-GEO-01",
      "check_dimension": "幾何與結構完整性",
      "status": "FAIL",
      "finding": "在瓶口邊緣發現裂紋，影響幾何輪廓完整性。",
      "anomaly_region": "瓶口邊緣",
      "severity": "High"
    },
    {
      "rule_id": "BOT-SUR-02",
      "check_dimension": "表面紋理與光潔度",
      "status": "PASS",
      "finding": "玻璃表面透光均勻光潔，無刮傷、細微裂紋、擦傷摩擦痕跡或表面磨損。",
      "anomaly_region": "None",
      "severity": "None"
    },
    {
      "rule_id": "BOT-CON-03",
      "check_dimension": "異物污染與純潔度",
      "status": "PASS",
      "finding": "瓶體內外表面潔淨純潔，無任何外來雜質顆粒、深色污漬、油污或不明附著物。",
      "anomaly_region": "None",
      "severity": "None"
    }
  ],
  "conclusion_summary": "在幾何與結構完整性檢查中發現裂紋，導致瓶口邊緣完整性受損，因此最終評級為異常。"
}
```

---

#### 案例 3：金屬螺帽異常變色 (Sample: `metal_nutanom002`, Defect: `color`)
> **對比關鍵**：標準零樣本將金屬綠色鏽斑誤認為「金屬自然綠色光澤（greenish patina）」，判定為 Normal（F1 = 0%）；規則審計逐項對照表面品質規範，判定為 `ANOMALY`。

```json
{
  "category": "metal_nut",
  "overall_status": "ANOMALY",
  "confidence_score": 0.8,
  "rule_compliance_rate": 100.0,
  "rule_audit_trail": [
    {
      "rule_id": "NUT-HEX-01",
      "check_dimension": "六角外觀幾何輪廓",
      "status": "FAIL",
      "finding": "頂點稜角不明晰，厚度不均勻，有缺角和崩邊",
      "anomaly_region": "頂點",
      "severity": "High"
    },
    {
      "rule_id": "NUT-THD-02",
      "check_dimension": "內螺紋完整性與清潔",
      "status": "PASS",
      "finding": "內孔壁螺紋牙紋清晰均勻旋進，無崩裂平牙、鐵屑金屬殘渣卡阻或螺紋損壞",
      "anomaly_region": "無",
      "severity": "None"
    },
    {
      "rule_id": "NUT-SUR-03",
      "check_dimension": "表面品質與耐蝕狀態",
      "status": "FAIL",
      "finding": "上支承端面有氧化鏽斑，六側面有毛刺和黑斑凹坑",
      "anomaly_region": "上支承端面和六側面",
      "severity": "Medium"
    }
  ],
  "conclusion_summary": "金屬螺帽在六角外觀幾何輪廓與表面耐蝕狀態存在異常缺陷，整體判定為異常。"
}
```


> **觀察**：判定正確不代表理由正確。案例 1 的瑕疵類型為線芯缺失，但模型同時回報「絕緣層表面有異物」；案例 3 的瑕疵類型為變色，模型卻也回報「缺角和崩邊」。這些額外的 FAIL 很可能是超審查造成的虛假理由，與 3.3 的全陽性偏移相互印證——規則審計提高了「說出瑕疵」的傾向，但不保證指出的是真正的瑕疵。

---

## 4. 錯誤邊界與未來研究方向 (Error Analysis & Future Research)

### 4.1 主要錯誤來源
- **全陽性偏移（3.3）**：無參考圖時的超審查，使所有良品皆被判為異常；
- **虛假理由（3.5）**：即使最終判定正確，逐條審計中仍可能出現與真實瑕疵無關的 FAIL；
- **規則遵循不均**：cable 類別的規則遵循率僅 60.00%，代表模型並未穩定地執行每一條規則。

### 4.2 研究限制
- **樣本規模**：僅 15 張影像、3 個類別（每類 5 張），所有百分比的信賴區間都很寬；結論需在完整 MVTec-AD 測試集上重新驗證。
- **未調整決策門檻**：目前以「任一 FAIL 即異常」聚合，尚未探索「FAIL 數量 ≥ k」或依嚴重程度加權等聚合方式。

### 4.3 未來方向：Golden Sample 雙圖視覺基準對照
為了在維持高 Recall 的同時修正全陽性偏移，下一步規劃「黃金工件雙圖對照（Golden Sample Comparison）」機制：

```
           +-----------------------------------------------+
           |   Query Sample (待測工件) + Golden Sample (標準件) |
           +-----------------------------------------------+
                                   |
                                   v
             [Dual-Image Attention / Feature Alignment]
                                   |
                                   v
             [Rule-by-Rule Differential Verification]
                 - 是光影正常公差？還是結構真實缺失？
```

- **機制原理**：在提示詞中同時輸入一張認證合格的 Golden Sample（良品標準圖）與待測圖，引導模型進行差分對照（Differential Comparison），以區分「光影自然漸層」與「真實裂紋破損」。
- **預期效果（尚未驗證）**：在不犧牲 Recall 的前提下提高 Specificity 與 Precision。此為研究假設，需以實驗確認。
- **其他方向**：以驗證集校準聚合門檻、對每條規則的 PASS / FAIL 輸出信心分數，以及擴充至 capsule、screw 等其餘類別。

---

## 附錄 A：快速執行指南 (Getting Started)

### A.1 模式 A：本機完全離線模式 (Local Offline Pipeline - 無須 GPU)

```bash
# 1. 建立並啟動 Python 虛擬環境
python3 -m venv .venv
source .venv/bin/activate

# 2. 安裝本機測試與繪圖依賴
pip install pyyaml pytest matplotlib pillow

# 3. 執行全套單元測試 (驗證規則載入、容錯解析器與 Mock 管線)
pytest tests/test_pipeline.py -v

# 4. 讀取真實評估數據繪製圖表
python experiments/plot_results.py
```

### A.2 模式 B：Google Colab 免費 T4 GPU 一鍵執行 (Real VLM Inference)

1. 打開 Google Colab 並開啟專案中的 [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb)。
2. 在頂部選單選擇 **「執行階段」->「變更執行階段類型」->「T4 GPU」**。
3. 依序執行 Notebook：
   - 檢查 GPU 驅動狀態 (`!nvidia-smi`)
   - 安裝核心依賴 (`transformers>=4.45.0`, `bitsandbytes`, `qwen-vl-utils`)
   - 下載 MVTec-AD 工業物件測試集
   - 載入 4-bit 量化之 `Qwen/Qwen2-VL-7B-Instruct`
   - 執行真實推論，即時產出繁體中文結構化 JSON 審計結果與評估圖表。

---

## 附錄 B：專案目錄結構 (Project Directory)

```
Rule-Grounded-MLLM-Anomaly/
├── .gitignore                      # 忽略快取、虛擬環境與大型圖檔
├── requirements.txt                # 完整依賴清單 (相容 Colab GPU 與本機模式)
├── README.md                       # 專案完整說明文件 (包含真實 GPU 評估數據與分析)
├── assets/
│   ├── architecture.png            # 雙模式推理與稽核系統架構圖
│   └── metrics_comparison.png      # 四維度量化對比長條圖 (動態讀取 7B 模型)
├── configs/
│   └── atomic_rules.yaml           # MVTec-AD 工業物件正交原子化正常稽核規則庫
├── src/
│   ├── __init__.py
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── rule_prompt_builder.py  # Standard 與 Rule-Grounded Prompt 動態組裝器
│   ├── models/
│   │   ├── __init__.py
│   │   └── qwen_vl_runner.py       # Qwen2-VL 4-bit 推論封裝與離線 Mock 模擬器
│   └── parser/
│       ├── __init__.py
│       └── audit_parser.py         # <thought> 與 JSON 強健容錯解析器、規則遵循率計算
├── experiments/
│   ├── __init__.py
│   ├── evaluate_mvtec.py           # MVTec-AD 零樣本評估管線 (--mock 與真實目錄雙支援)
│   ├── plot_results.py             # 圖表繪製腳本 (動態模型標題與防重疊排版)
│   ├── eval_results.json           # Colab T4 GPU 真實量化指標輸出檔 (Qwen2-VL-7B)
│   └── sample_audit_trails.json    # Colab T4 GPU 真實繁體中文 Audit Trail 實例
├── notebooks/
│   └── run_on_colab.ipynb          # Google Colab T4 GPU 一鍵執行 Jupyter Notebook
└── tests/
    ├── __init__.py
    └── test_pipeline.py            # 單元測試 (覆蓋規則載入、解析器容錯、指標計算)
```

---

## 附錄 C：自訂稽核規則指南 (Custom Rules Guide)

若需擴充新工業類別或微調審計準則，只需在 `configs/atomic_rules.yaml` 中新增類別條目：

```yaml
categories:
  your_category_name:
    display_name: "Your Product Display Name"
    rules:
      - rule_id: "CAT-DIM-01"
        category: "your_category_name"
        check_dimension: "檢測維度名稱 (如幾何平整性)"
        normal_criterion: "明確、無歧義的客觀正常判定準則描述"
        severity_if_failed: "High" # High / Medium / Low
```

框架內的 `RuleGroundedAuditPromptBuilder` 與 `AuditParser` 將自動辨識新規則，無須修改任何核心 Python 程式碼即可無縫運行！

---

## 參考文獻 (References)

- **MVTec-AD Benchmark**: Bergmann, P., et al. "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." *CVPR 2019*.
- **Qwen2-VL**: Wang, P., et al. "Qwen2-VL: To See the World More Clearly." *Alibaba Group, 2024*.
- **Chain-of-Thought Prompting**: Wei, J., et al. "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models." *NeurIPS 2022*.
- **BitsAndBytes Quantization**: Dettmers, T., et al. "QLoRA: Efficient Finetuning of Quantized LLMs." *NeurIPS 2023*.
