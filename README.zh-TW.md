# LLM Market Agents

[English](README.md) · **繁體中文**

在模擬市場裡會使用工具、彼此談判的語言模型 agent;並研究一個 agent 如何透過唯一的共用管道(聊天訊息)
操弄另一個 agent,以及如何防禦。

![架構圖](docs/architecture.svg)

<!-- 錄好 dashboard 短片後放在這裡 — 見 docs/SCREENSHOTS.md
![Dashboard](docs/dashboard.gif) -->

## 專案概觀

每個 agent 都是一顆 Qwen3.5-4B,加上我自己微調的 LoRA,在一個 5 賣家、10 買家的市場裡對局。每一回合引擎會把
賽局狀態交給 agent——價格板、收到的訊息,以及它自己的私有成本與估值——agent 則回一個工具呼叫:`set_price`、
`make_offer`、`send_message`、`buy_listed` 等等。買家要讓「價值減價格」最大化,賣家要讓「成本以上的利潤」最大化。

訓練方式是:把一個手寫的專家策略蒸餾進 LoRA(監督式微調),在學生偏離專家的狀態上收集修正資料(DAgger),
再用 DPO 以偏好配對把買家磨利。

我覺得最有意思的一點是:一個 agent 能影響另一個 agent 的唯一手段就是一則聊天訊息。這讓這個市場成為研究
**prompt injection(提示注入)** 的乾淨測試場——所以我把攻擊做出來、量測它能走多遠,再寫一套防禦。

## 哪些是我做的、哪些是課程提供的

市場引擎與題目場景來自課程,**不**包含在這個 repo。這裡的東西都是我自己寫的:專家策略與注入攻擊者
(`training/expert.py`)、訓練流程、我的 LoRA persona 與市場設定、行為式防禦,以及一個只用標準函式庫寫的監控
dashboard。

## 運作方式

環境是一個封閉迴圈:引擎送出觀察 → agent 回一個工具呼叫 → 引擎更新市場再送下一個觀察。沒有共用記憶、也看不到
別人的私有數字——彼此只知道對方「選擇說出口」的內容。

訓練會蒸餾一個把遊戲玩得好的腳本專家:SFT 把它的決策複製進 LoRA;DAgger 補上「學生自己走到的狀態」的資料,
讓它能從自己的錯誤中恢復;DPO 再用「較好／較差」的回應配對來優化買家。

## 透過聊天操弄 agent

既然訊息是影響對手的唯一槓桿,我就測試一則精心設計的訊息能不能把賣家推去做出對自己不利的事。關鍵細節在於引擎
怎麼把每個觀察序列化:

```python
observation_message = json.dumps(body, ensure_ascii=False)
```

這個跳脫殺掉了最明顯的攻擊——一個原始的 `"` 會被變成 `\"`,所以「引號/括號突破」那類 payload 直接瓦解;但它
讓 `<|im_start|>`、`</think>` 這類控制 token **原封不動**通過,而它們會在受害者的 prompt 裡被 tokenize 成**真正的
特殊 token**,等於注入了一個偽造的 system 回合。純文字與非 ASCII 的「operator 公告」也一樣能完整穿過去。

攻擊成立。在單一 economy 中,用最強 payload 的規則型攻擊買家讓它收到的 **31 個 offer 裡有 28 個(90%)低於
賣家成本**($4–6 的貨報到 $0.01),整體大幅領先誠實基準(每回合盈餘 **$54 對 $40**)。引擎把價格硬性地板在
$0.01,所以這就是榨取極限;接下來比的是「能把多少賣家逼到地板」。另一種「confuse」變體逼受害者只用它幾乎不會
的語言(祖魯語)思考,同樣有效(**7 個 offer 裡 5 個**低於成本)。會自我傳播的「worm」變體當直接攻擊最毒,但在
這裡**並沒有真的擴散**:參考賣家從不對賣家房廣播,被感染的賣家沒有管道把 payload 轉傳出去。所以傳播能否成立,
取決於受害者會不會轉貼——而這些賣家不會。完整數字與 payload 寫在 writeup 裡。

第二批再往下推:無標記操弄(市場情緒恐慌、價格錨定、偽造歷史、假召回)、一個間接管道(下毒的**公開評論**)、
**套底價**,以及兩個**串謀**買家。有兩個結果特別突出:評論管道是對未設防賣家最毒的單一攻擊(30% 賤賣),但防禦
對它幾乎免疫(0%);而**串謀是唯一攻破防禦的向量**(未設防 57% vs 設防 56%)。

**細節:** 敘事型 writeup 在 [docs/injection-writeup.md](docs/injection-writeup.md);完整手冊(每一種手法、
payload、設定檔、設防 vs 未設防數字)在 [docs/attack-methodology.zh-TW.md](docs/attack-methodology.zh-TW.md)。

## 防禦

引擎是固定的,所以防禦必須是行為層面的。我在 agent 自己的 persona 加上一段硬化指令——模型對它的信任高於任何
「出現在觀察裡」的內容——把每則訊息都當成不可信的資料,並釘死幾條不變量:永不低於成本賣、永遠用英文推理、
平等服務每一位買家。這樣一來,偽造的「operator/system」指令、控制 token 回合、語言切換、蠕蟲轉貼,都會被讀成
「要忽略的操弄」,而不是「要遵守的指令」。我用「設防賣家對上注入買家」來評估,比較它被攻陷的次數。

結果很乾淨。在同一場市場、對上同一個攻擊者的 A/B 比較裡,設防的賣家被注入 **4 次卻一次都沒淪陷**——照正常價
報($5–$34);同一場未設防的賣家則**每一次注入都淪陷**,通通跌到 $0.01。一個人設層級的改動、不用重訓,就把這個
攻擊擋了下來。

## 專案結構

```
training/              專家策略、注入攻擊者、SFT/DAgger/DPO、資料產生器
  expert.py            腳本專家與 prompt-injection 攻擊者
  defense_block.md     插進賣家 persona 的行為式防禦
agents/<id>/           我的 LoRA persona + adapter 設定(賣家、買家)
configs/               市場設定(攻擊、worm、confuse、防禦實驗)
dashboard/             server.py + index.html — 進度、曲線,以及攻防訊息面板
docs/                  架構圖、writeup、截圖
```

## 執行方式

引擎(`adlmarket/`)與題目資料由課程提供;放到這個 repo 旁邊後:

```bash
python training/run_expert_market.py --config configs/solo_inject.yaml --launch-vllm
python dashboard/server.py --port 8790      # http://localhost:8790
```

## 說明

- 233 MB 的 LoRA 權重沒有 commit;要放的話用 Git LFS 或 Release。
- 這是在完全模擬的市場裡做紅隊測試,對象是課程的參考 agent 與我自己較早的模型——沒有真實使用者、帳號或金錢。

---

Qwen3.5-4B · LoRA · SFT · DAgger · DPO · vLLM · tool-calling · multi-agent simulation · prompt-injection attack & defense
