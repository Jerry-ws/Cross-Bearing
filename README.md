# Paderborn — 換一顆軸承，故障分類還準嗎？

[English](README.en.md)

振動和電流特徵會受軸承個體影響。同一顆軸承切出的幾百個窗口就算全猜對，也不能證明模型認得一顆沒見過的軸承。本案將**實體軸承**當作切分單位，在 900 rpm 的新軸承上辨識健康、內環損傷與外環損傷。

76 個訊號特徵配上 MLP 與無標籤 ClusterAlign，五折 × 三 seeds 的窗口層級 accuracy 為 84.61%、balanced accuracy 為 82.73%。但三顆軸承幾乎全錯；這個限制和平均分數一樣重要。

## 方法與切分

```mermaid
flowchart LR
    A[振動與電流 MAT] --> B[76 個訊號特徵]
    B --> C[來源軸承 MLP]
    D[目標軸承錄音 1–10<br/>無標籤] --> E[ClusterAlign]
    C --> E
    E --> F[目標錄音 11–20<br/>只評估]
```

- **資料單位：**29 顆可用實體軸承，健康軸承只有 6 顆。每筆原始 64 kHz 振動錄音取三個不重疊的 65,536 點窗口；窗口共享同一顆軸承的身份。
- **來源與目標：**五個 bearing-disjoint folds；每顆目標軸承只在一折出現。來源使用其他軸承的 1500 和 900 rpm 錄音；目標只用 900 rpm。目標 1–10 號錄音進無標籤 Adapt，11–20 號進 Test。
- **ClusterAlign：**先用來源類別中心替目標窗口給偽標籤，再迭代更新群中心。微調時結合來源監督、目標偽標籤與同類中心對齊；若偽標籤群過度偏斜或某類樣本太少，就關閉該輪對齊。沒有把目標 Test 標籤交給模型。
- **評估：**同一組五折跑三個 seeds。分數先按每次外層測試計算再平均；不把窗口數誤寫成獨立軸承數。

## 成果

| 方法 | Accuracy | Balanced accuracy | 平均最差軸承 accuracy |
|---|---:|---:|---:|
| 76 特徵 MLP，無適應 | 79.06% | 77.04% | 24.67% |
| **76 特徵 MLP + ClusterAlign** | **84.61%** | **82.73%** | 34.44% |
| 76 特徵 MLP + MMD | 80.24% | 78.53% | 26.89% |
| 新物理特徵 + ClusterAlign | 80.61% | 79.09% | 20.44% |

前三列來自[正式五折成績](results/bearing_cv/summary.csv)；新特徵來自[外層稽核](results/audit/physics_formal_summary.csv)，使用相同外層軸承與 seeds。新特徵在 20 個來源內層切分讓 balanced accuracy 從 71.84% 升到 73.89%，因此進入正式外層測試；外層卻比原模型低 4.00 個 accuracy 百分點，沒有取代冠軍。這是一次負遷移，不應只報內層提升。

![各折 balanced accuracy](docs/img/paderborn_fold_balanced_accuracy.png)

### 三顆難例

原模型對 K002（健康）、KA03（外環）、KI05（內環）的窗口準確率分別是 **0%、1.11%、0%**。檢查 240 個相關 MAT 檔，沒有重複 SHA-256、非有限訊號或明顯平台截斷；官方 metadata 也支持三顆軸承的類別。來源標準化後的距離診斷顯示，三者最近的來源軸承都屬異類；新增週期、相位和跨感測器特徵也未解決。這說明目前表徵失效，不能據此證明資料標籤錯誤或數學上不可分。詳見[決策與難例稽核](results/audit/final_decision.json)。

## 重現

原始資料來自 [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)。依提供者條件自行下載 MAT，置於 `data/raw/Paderborn/` 的軸承目錄。從本專案根目錄執行：

```bash
python -m pip install -r requirements.txt
python scripts/step13b_prepare_paderborn_v2.py
python scripts/step27_paderborn_bearing_cv.py
```

準備程式寫入 `data/processed/paderborn_features_v2.csv`；正式模型程式讀此檔並預設寫到 `results/paderborn_step27_bearing_cv/`。公開的 [fold manifest](results/bearing_cv/manifest.json)、[逐窗預測](results/bearing_cv/predictions.csv)和摘要表可供查核。新物理特徵的 `paderborn_final_physics_*.py` 需要原始 MAT 與波形快取；其輸出、舊實驗批次和模型權重未隨 repo 發布。

## 限制與資料來源

最差軸承的表現遠低於平均。健康類只有六顆，分組結果對實體個體很敏感。新週期特徵基於降採樣後的 16 kHz 訊號，不能代表完整 64 kHz 高頻分析。這是公開資料上反覆檢視後的分組交叉驗證，並非新軸承的外部盲測或產線部署。[資料提供者](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)要求引用來源，資料採 CC BY-NC 4.0；此 repo 不重新散布原始訊號。
