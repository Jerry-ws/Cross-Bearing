# Paderborn — 跨實體軸承故障診斷

[English](README.en.md)

振動特徵會受軸承個體影響。同一顆軸承切出的幾百個窗口就算全猜對，也不能證明模型認得一顆沒見過的軸承。本案將**實體軸承**當作切分單位，在 900 rpm 的新軸承上辨識健康、內環損傷與外環損傷。

76 個訊號特徵配上 MLP 與無標籤 ClusterAlign，五折 × 三 seeds 的窗口層級 accuracy 為 84.61%、balanced accuracy 為 82.73%。但三顆軸承幾乎全錯；這個限制和平均分數一樣重要。

## 方法與切分

```mermaid
flowchart LR
    A[64 kHz 振動 MAT] --> B[76 個振動特徵]
    B --> C[來源軸承 MLP]
    D[目標軸承訊號紀錄 1–10<br/>無標籤] --> E[ClusterAlign]
    C --> E
    E --> F[目標訊號紀錄 11–20<br/>只評估]
```

- **資料單位：**29 顆可用實體軸承，健康軸承只有 6 顆。每筆原始 64 kHz 振動訊號紀錄取三個不重疊的 65,536 點窗口；窗口共享同一顆軸承的身份。
- **來源與目標：**五個 bearing-disjoint folds；每顆目標軸承只在一折出現。來源使用其他軸承的 1500 和 900 rpm 訊號紀錄；目標只用 900 rpm。目標 1–10 號紀錄進無標籤 Adapt，11–20 號進 Test。
- **ClusterAlign：**先用來源類別中心替目標窗口給偽標籤，再迭代更新群中心。微調時結合來源監督、目標偽標籤與同類中心對齊；若偽標籤群過度偏斜或某類樣本太少，就關閉該輪對齊。沒有把目標 Test 標籤交給模型。
- **評估：**同一組五折跑三個 seeds。分數先按每次外層測試計算再平均；不把窗口數誤寫成獨立軸承數。

正式模型的 76 個特徵只取自振動通道，包括時域統計（RMS、峰值、峭度、crest factor）、包絡頻譜的 BPFO/BPFI 階次能量，以及特徵頻率附近的峰值與邊帶。例：$\mathrm{RMS}(x)=\sqrt{N^{-1}\sum_i x_i^2}$、$\mathrm{crest}(x)=\max_i|x_i|/\mathrm{RMS}(x)$。包絡階次能量把 BPFO 或 BPFI 的第 $k$ 諧波附近頻譜能量，除以所分析頻帶的總能量；頻率改以軸轉頻的倍數表示。完整欄位由 `prepare_paderborn_features.py` 產生。後續實驗另試過電流與振動的跨感測器特徵，但未通過來源軸承內層驗證門檻，因此沒有進入正式外層評估。

ClusterAlign 先以來源類別中心 $c_k$ 和目標嵌入 $h_t$ 的 cosine 相似度指定偽標籤 $\tilde y_t=\arg\max_k\langle h_t,c_k\rangle$，再更新中心，最多 10 輪。微調損失為 $L=L_{\mathrm{source\ CE}}+r(0.3L_{\mathrm{pseudo\ CE}}+0.1L_{\mathrm{center}})$，其中 $r$ 在前 40% 適應 epochs 漸增；$L_{\mathrm{center}}$ 是有足夠樣本的各類來源與目標中心平方距離平均。偽標籤有類別不足 6 筆、或單類超過 75% 時，只用來源監督項。教師模型以 0.99/0.01 的 EMA 更新。

## 成果

| 方法 | Accuracy | Balanced accuracy | 平均最差軸承 accuracy |
|---|---:|---:|---:|
| 76 特徵 MLP，無適應 | 79.06% | 77.04% | 24.67% |
| **76 特徵 MLP + ClusterAlign** | **84.61%** | **82.73%** | 34.44% |
| 76 特徵 MLP + MMD | 80.24% | 78.53% | 26.89% |
| 新物理特徵 + ClusterAlign | 80.61% | 79.09% | 20.44% |

前三列來自[正式五折成績](results/bearing_cv/summary.csv)；新特徵來自[外層稽核](results/audit/physics_formal_summary.csv)，使用相同外層軸承與 seeds。新特徵在 20 個來源內層切分讓 balanced accuracy 從 71.84% 升到 73.89%，因此進入正式外層測試；外層卻比原模型低 4.00 個 accuracy 百分點，沒有取代冠軍。新特徵未能泛化至外層測試。

「平均最差軸承 accuracy」的計法：每個 fold/seed 先對各目標軸承計算窗口準確率，取該次的最小值，再平均 5 折 × 3 seeds 的 15 個最小值。它不是把 29 顆軸承合併後只取一顆最差者。

同一份[正式五折成績](results/bearing_cv/summary.csv)也顯示來源轉速的重要性：只用 1500 rpm 訓練的 MLP 為 40.72% accuracy，加 ClusterAlign 為 45.50%；加入來源 900 rpm 後，分別為 79.06% 與 84.61%。這是來源資料條件的比較，不應把 84.61% 全歸功於 ClusterAlign。

### 以軸承為單位看決策

下表從公開的[逐窗預測](results/bearing_cv/predictions.csv)另算：每個 seed 對每顆軸承的 30 個 Test 窗口取多數類別。這是方便檢查誤報、漏報的事後彙整，**不是**原本的窗口層級成績，也不是經過產線校準的警報規則。

| Seed | 判對軸承 | 健康判成故障 | 故障判成健康 |
|---|---:|---:|---:|
| 0 | 24/29 | 1/6 | 1/23 |
| 1 | 25/29 | 1/6 | 1/23 |
| 2 | 24/29 | 1/6 | 1/23 |

三次的健康誤報都是 K002，故障漏報都是 KI05。三個 seeds 重複使用同一批 29 顆軸承，不代表新增了 87 顆獨立測試軸承；六顆健康軸承也不足以推估產線每小時誤報率。

![各折 balanced accuracy](docs/img/paderborn_fold_balanced_accuracy.png)

### 三顆難例

原模型對 K002（健康）、KA03（外環）、KI05（內環）的窗口準確率分別是 **0%、1.11%、0%**。檢查 240 個相關 MAT 檔，沒有重複 SHA-256、非有限訊號或明顯平台截斷；官方 metadata 也支持三顆軸承的類別。來源標準化後的距離診斷顯示，三者最近的來源軸承都屬異類；新增週期、相位和跨感測器特徵也未解決。這說明目前表徵失效，不能據此證明資料標籤錯誤或數學上不可分。詳見[決策與難例稽核](results/audit/final_decision.json)。

## 重現

原始資料來自 [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)。依提供者條件自行下載 MAT，置於 `data/raw/Paderborn/` 的軸承目錄。從本專案根目錄執行：

```bash
python -m pip install -r requirements.txt
python scripts/prepare_paderborn_features.py
python scripts/run_bearing_cv.py
python -m unittest discover -s tests
```

準備程式寫入 `data/processed/paderborn_features_v2.csv`；正式模型程式讀此檔，預設寫到 `results/bearing_cv_new/`，避免覆蓋公開結果。公開的 [fold manifest](results/bearing_cv/manifest.json)、[逐窗預測](results/bearing_cv/predictions.csv)和摘要表可供查核。物理特徵的重跑順序為 `prepare_waveform_cache.py` → `build_physics_features.py` → `screen_physics_features.py` → `evaluate_physics_features.py` → `compare_feature_sets.py`；需原始 MAT、波形快取，且會寫入 `results/audit/`，建議在獨立副本執行。舊實驗批次和模型權重未隨 repo 發布。保存的本機環境紀錄為 Python 3.12.9、PyTorch 2.11.0+cu128、NumPy 2.5.5、pandas 3.1.1、scikit-learn 1.9.1；`requirements.txt` 不是完整 lockfile。

## 限制與資料來源

最差軸承的表現遠低於平均。健康類只有六顆，分組結果對實體個體很敏感。ClusterAlign 在評估前先使用新軸承於 900 rpm 的 1–10 號無標籤紀錄；現場若無法先收集這批資料，不能直接套用本結果。新週期特徵基於降採樣後的 16 kHz 訊號，不能代表完整 64 kHz 高頻分析。這是公開資料上反覆檢視後的分組交叉驗證，並非新軸承的外部盲測或產線部署。

資料來自 Paderborn University 的 Bearing DataCenter。使用時應引用 Lessmeier, C.; Kimotho, J. K.; Zimmer, D.; Sextro, W., *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems Using Motor Current Signals: A Benchmark Data Set for Data-Driven Classification*, European Conference of the PHM Society, 2016，並註明 Chair of Design and Drive Technology (KAt), Paderborn University 及[資料頁](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)。資料採 CC BY-NC 4.0；商業使用須聯絡作者。本 repo 不重新散布原始訊號。

## 相關專案與授權

[Cross-Machine](https://github.com/Jerry-ws/Cross-Machine) 測試未見機台；[Cross-Lighting](https://github.com/Jerry-ws/Cross-Lighting) 測試新照明。原創程式依 [MIT License](LICENSE) 發布；Paderborn 資料仍受其 CC BY-NC 4.0 條款約束，MIT 不涵蓋原始訊號。
