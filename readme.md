# 🎰 Multi-Armed Bandit (MAB) 策略模擬器

本專案是一個用於比較 6 種經典「多臂拉霸機 (Multi-Armed Bandit)」演算法的 Python 模擬程式。這是針對強化學習中「探索 (Exploration) 與利用 (Exploitation)」權衡問題的實務演練。

程式會自動模擬給定的預算（回合數），計算不同策略的表現，並將抽象的數學推導轉化為直觀的視覺化圖表與數據報表。

## 🎯 模擬情境設定 (Problem Setup)

本模擬基於以下固定環境參數進行測試：
* **總預算 (Total Budget / Rounds)**：10,000 次
* **選項數量 (Bandits)**：3 台 (A, B, C)
* **真實期望值 (True Means)**：
  * Bandit A：0.8 (最佳選項)
  * Bandit B：0.7
  * Bandit C：0.5
* **模擬次數 (Simulations)**：為了消除單次隨機誤差，程式會獨立運行 50 次模擬並取平均值。

## 🧠 包含的 6 種演算法 (Implemented Strategies)

1. **A/B Testing (A/B 測試)**：前 2,000 回合進行純探索（平均分配），之後完全利用目前看似最佳的選項。
2. **Optimistic Initial Values (樂觀初始值)**：給予極高的初始期望值以強迫演算法在前期進行探索。
3. **ε-Greedy (依普西隆-貪婪)**：保留固定機率 (ε = 0.1) 進行隨機探索，其餘時間選擇目前最佳選項。
4. **Softmax (Boltzmann)**：根據各選項目前的期望值，以機率分佈 (Temperature τ = 0.1) 平滑分配探索機會。
5. **Upper Confidence Bound (UCB)**：考量「預期報酬」與「不確定性 (選取次數)」，在數學上保證極低遺憾值的高效策略 (c = 1.0)。
6. **Thompson Sampling (湯普森抽樣)**：基於貝氏定理 (Bayesian)，透過維護 Beta 分佈並從中抽樣來動態平衡探索與利用，實務表現最佳。

## 🚀 執行指南 (How to Run)

### 1. 安裝依賴套件 (Prerequisites)
請確保你的電腦已安裝 Python 3.7 或以上版本。執行此程式需要用到 `numpy` 進行數學運算，以及 `matplotlib` 進行圖表繪製。
打開終端機 (Terminal) 或命令提示字元，輸入以下指令安裝套件：

```bash
pip install numpy matplotlib