import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 環境與參數設定
# ==========================================
TRUE_MEANS = np.array([0.8, 0.7, 0.5]) # Bandit A, B, C 真實勝率
OPTIMAL_MEAN = np.max(TRUE_MEANS)      # 最佳勝率 (0.8)
N_ROUNDS = 10000                       # 總預算
N_SIMULATIONS = 50                     # 模擬次數

# ==========================================
# 2. 定義 6 種演算法的模擬邏輯
# ==========================================
def run_simulation():
    regrets = {
        "A/B Testing": np.zeros(N_ROUNDS),
        "Optimistic Initial": np.zeros(N_ROUNDS),
        "Epsilon-Greedy": np.zeros(N_ROUNDS),
        "Softmax": np.zeros(N_ROUNDS),
        "UCB": np.zeros(N_ROUNDS),
        "Thompson Sampling": np.zeros(N_ROUNDS)
    }

    for sim in range(N_SIMULATIONS):
        state_ab = {'counts': np.zeros(3), 'values': np.zeros(3), 'cum_regret': 0}
        state_opt = {'counts': np.zeros(3), 'values': np.array([2.0, 2.0, 2.0]), 'cum_regret': 0}
        state_eps = {'counts': np.zeros(3), 'values': np.zeros(3), 'cum_regret': 0}
        state_soft = {'counts': np.zeros(3), 'values': np.zeros(3), 'cum_regret': 0}
        state_ucb = {'counts': np.zeros(3), 'values': np.zeros(3), 'cum_regret': 0}
        state_ts = {'successes': np.zeros(3), 'failures': np.zeros(3), 'cum_regret': 0}

        for t in range(1, N_ROUNDS + 1):
            # 策略選擇邏輯
            if t <= 2000:
                action_ab = (t - 1) % 3
            else:
                action_ab = np.argmax(state_ab['values'])
            
            action_opt = np.argmax(state_opt['values'])

            if np.random.rand() < 0.1:
                action_eps = np.random.randint(3)
            else:
                action_eps = np.argmax(state_eps['values'])

            exp_values = np.exp(state_soft['values'] / 0.1)
            probs = exp_values / np.sum(exp_values)
            action_soft = np.random.choice(3, p=probs)

            if t <= 3:
                action_ucb = t - 1
            else:
                ucb_values = state_ucb['values'] + 1.0 * np.sqrt(np.log(t) / state_ucb['counts'])
                action_ucb = np.argmax(ucb_values)

            samples = np.random.beta(state_ts['successes'] + 1, state_ts['failures'] + 1)
            action_ts = np.argmax(samples)

            # 執行動作與更新狀態
            actions = {
                "A/B Testing": (action_ab, state_ab),
                "Optimistic Initial": (action_opt, state_opt),
                "Epsilon-Greedy": (action_eps, state_eps),
                "Softmax": (action_soft, state_soft),
                "UCB": (action_ucb, state_ucb),
                "Thompson Sampling": (action_ts, state_ts)
            }

            for name, (action, state) in actions.items():
                reward = np.random.binomial(1, TRUE_MEANS[action])
                regret = OPTIMAL_MEAN - TRUE_MEANS[action]
                state['cum_regret'] += regret
                regrets[name][t - 1] += state['cum_regret']

                if name == "Thompson Sampling":
                    if reward == 1:
                        state['successes'][action] += 1
                    else:
                        state['failures'][action] += 1
                else:
                    state['counts'][action] += 1
                    state['values'][action] += (reward - state['values'][action]) / state['counts'][action]

    for name in regrets:
        regrets[name] /= N_SIMULATIONS
    
    return regrets

# ==========================================
# 3. 執行模擬
# ==========================================
print("開始模擬 (共 50 次平均)，請稍候...")
results = run_simulation()

# ==========================================
# 4. 繪製圖表 1：累積遺憾曲線
# ==========================================
plt.figure(figsize=(10, 6))
for name, regret_curve in results.items():
    plt.plot(regret_curve, label=name, linewidth=2)

plt.title('Cumulative Expected Regret (Budget: 10,000)', fontsize=14, fontweight='bold')
plt.xlabel('Round Index (Budget Spent)', fontsize=12)
plt.ylabel('Cumulative Expected Regret (Log Scale)', fontsize=12)
plt.yscale('log')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()

# ==========================================
# 5. 繪製圖表 2：自動化生成比較表格
# ==========================================
# 定義靜態的補充文字
static_info = {
    "A/B Testing": ["Static", "Simple but wasteful, no adaptation"],
    "Optimistic Initial": ["Implicit", "Front-loaded exploration"],
    "Epsilon-Greedy": ["Random", "Easy baseline, consistent exploration"],
    "Softmax": ["Probabilistic", "Smooth control, struggles with close means"],
    "UCB": ["Confidence", "Highly efficient, theoretical optimal"],
    "Thompson Sampling": ["Bayesian", "Best practical balance"]
}

# 提取最終模擬數據
table_data = []
for name, regret_curve in results.items():
    final_regret = regret_curve[-1]
    total_reward = (N_ROUNDS * OPTIMAL_MEAN) - final_regret # 總報酬 = 完美報酬 - 遺憾值
    style, notes = static_info[name]
    
    table_data.append([
        name, 
        style, 
        f"${total_reward:,.0f}", 
        f"${final_regret:,.0f}", 
        notes
    ])

# 建立表格圖形
fig, ax = plt.subplots(figsize=(15,8))
ax.axis('off') # 隱藏坐標軸
ax.axis('tight')

# 設定欄位名稱
columns = ["Method", "Exploration Style", "Simulated Reward", "Simulated Regret", "Notes"]

# 繪製表格
table = ax.table(cellText=table_data, colLabels=columns, loc='center', cellLoc='center')

# 美化表格樣式
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 3) # 調整列高使其不擁擠

# 將標題列加粗並上色
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4CAF50') # 綠色標題背景
    elif col == 4: # 讓 Notes 欄位靠左對齊比較好讀
        cell.set_text_props(ha='left')

plt.title('Simulation Results Summary Table', fontsize=14, fontweight='bold', pad=20)

print("模擬完成！正在顯示圖表與表格...")
plt.show()